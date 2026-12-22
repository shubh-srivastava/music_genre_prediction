"""Train and evaluate 2-level hierarchical music genre classifiers on cached features.

Loads cached song-level features created by extract_features.py:
  - MIR tabular features        : features/mir_features.parquet
  - MERT-v1-95M music embeddings: features/mert_cache/<song_id>.npz
  - Whisper vocal embeddings    : features/whisper_cache/<song_id>.npz

Runs leakage-free 5-fold song-level CV (from data_manifest.csv):
  1. Shortcut sanity baselines (duration-only and 95% spectral-rolloff-only)
  2. Feature-set x classifier benchmark across:
       feature sets : mir_only, mert_only, whisper_only, mert_whisper, mert_whisper_mir
       classifiers  : logreg, svm_rbf, mlp, lightgbm (on tabular/full fusion)
  3. Level-1 strict macro-genre evaluation (6 classes)
  4. Level-2 nested specialist evaluation inside:
       - indian_traditional -> indian_classical vs ghazal
       - hiphop             -> desi_hiphop vs punjabi_hiphop_trap
       - modern_melodic     -> acoustic_indie vs bollywood_romantic
  5. End-to-end cascaded 9-class leaf evaluation + confusion matrices + top errors
  6. Refits best Level-1 & per-parent Level-2 specialists on all data -> checkpoints/hierarchical_model.joblib
"""

from __future__ import annotations

import argparse
import csv
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_FEATURES_DIR,
    DEFAULT_MANIFEST_CSV,
    DEFAULT_REPORT_DIR,
    GENRE_HIERARCHY,
    MERT_MODEL_NAME,
    WHISPER_MODEL_NAME,
)
from modeling import ModalityBlockPreprocessor, TorchMLPClassifier
from utils import ensure_dir, set_seed, write_json

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Feature Loading
# ---------------------------------------------------------------------------

def load_all_features(
    manifest_csv: Path,
    features_dir: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    manifest = pd.read_csv(manifest_csv)
    mir_df = pd.read_parquet(features_dir / "mir_features.parquet")
    mir_meta_cols = {"song_id", "parent_genre", "sub_genre", "fold"}
    mir_feature_cols = [c for c in mir_df.columns if c not in mir_meta_cols]
    mir_by_id = mir_df.set_index("song_id")[mir_feature_cols]

    mert_dir = features_dir / "mert_cache"
    whisper_dir = features_dir / "whisper_cache"

    valid_rows: list[dict[str, Any]] = []
    mir_list: list[np.ndarray] = []
    mert_list: list[np.ndarray] = []
    whisper_list: list[np.ndarray] = []

    missing = 0
    for row in manifest.to_dict(orient="records"):
        sid = row["song_id"]
        mp = mert_dir / f"{sid}.npz"
        wp = whisper_dir / f"{sid}.npz"
        if sid not in mir_by_id.index or not mp.exists() or not wp.exists():
            missing += 1
            continue

        mir_vec = mir_by_id.loc[sid].to_numpy(dtype=np.float32)

        md = np.load(mp)
        # Combine top-4 window-pooled mean+std (1536) + middle layers 4..8 mean (768) -> 2304-d
        song_emb = md["song_emb"].astype(np.float32)
        if "all_layers_mean" in md.files and md["all_layers_mean"].shape[0] >= 8:
            mid_mean = md["all_layers_mean"][4:8].mean(axis=0).astype(np.float32)
            mert_vec = np.concatenate([song_emb, mid_mean], axis=0)
        else:
            mert_vec = song_emb

        wd = np.load(wp)
        whisper_vec = wd["song_emb"].astype(np.float32)

        valid_rows.append(row)
        mir_list.append(mir_vec)
        mert_list.append(mert_vec)
        whisper_list.append(whisper_vec)

    if missing:
        print(f"WARNING: Skipped {missing} manifest rows missing one or more cached features.")

    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    blocks = {
        "mir": np.stack(mir_list, axis=0),
        "mert": np.stack(mert_list, axis=0),
        "whisper": np.stack(whisper_list, axis=0),
    }
    print(
        f"Loaded {len(df)} complete songs | "
        f"MIR={blocks['mir'].shape[1]}d, MERT={blocks['mert'].shape[1]}d, Whisper={blocks['whisper'].shape[1]}d"
    )
    return df, blocks, mir_feature_cols


# ---------------------------------------------------------------------------
# Classifier Factory & Inner Hyperparameter Selection
# ---------------------------------------------------------------------------

def fit_classifier(clf_name: str, X_train: np.ndarray, y_train: np.ndarray, seed: int) -> Any:
    if clf_name == "logreg":
        # Quick inner 3-fold C selection on training fold only
        best_c, best_score = 1.0, -1.0
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for c in (0.25, 1.0, 4.0, 12.0):
            scores = []
            for tr, va in inner_cv.split(X_train, y_train):
                m = LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=seed)
                m.fit(X_train[tr], y_train[tr])
                scores.append(f1_score(y_train[va], m.predict(X_train[va]), average="macro"))
            mean_s = float(np.mean(scores))
            if mean_s > best_score:
                best_score, best_c = mean_s, c
        model = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced", random_state=seed)
        model.fit(X_train, y_train)
        return model

    if clf_name == "svm_rbf":
        best_c, best_score = 2.0, -1.0
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for c in (0.5, 2.0, 6.0, 15.0):
            scores = []
            for tr, va in inner_cv.split(X_train, y_train):
                m = SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed)
                m.fit(X_train[tr], y_train[tr])
                scores.append(f1_score(y_train[va], m.predict(X_train[va]), average="macro"))
            mean_s = float(np.mean(scores))
            if mean_s > best_score:
                best_score, best_c = mean_s, c
        model = SVC(C=best_c, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=seed)
        model.fit(X_train, y_train)
        return model

    if clf_name == "mlp":
        model = TorchMLPClassifier(hidden_dim=256, dropout=0.4, epochs=80, seed=seed)
        model.fit(X_train, y_train)
        return model

    if clf_name == "lightgbm":
        n_classes = len(np.unique(y_train))
        model = LGBMClassifier(
            objective="binary" if n_classes == 2 else "multiclass",
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_alpha=0.5,
            reg_lambda=2.0,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        return model

    raise ValueError(f"Unknown classifier: {clf_name}")


@dataclass
class CVResult:
    task: str
    feature_set: str
    modalities: list[str]
    clf_name: str
    classes: list[str]
    oof_probs: np.ndarray  # [N_task, C]
    oof_preds: np.ndarray  # [N_task]
    y_true: np.ndarray     # [N_task]
    fold_accs: list[float]
    fold_f1s: list[float]

    @property
    def macro_f1(self) -> float:
        return float(f1_score(self.y_true, self.oof_preds, average="macro"))

    @property
    def accuracy(self) -> float:
        return float(accuracy_score(self.y_true, self.oof_preds))

    @property
    def f1_std(self) -> float:
        return float(np.std(self.fold_f1s))

    @property
    def acc_std(self) -> float:
        return float(np.std(self.fold_accs))


def evaluate_task_cv(
    task_name: str,
    indices: np.ndarray,
    y_all: np.ndarray,
    folds_all: np.ndarray,
    blocks: dict[str, np.ndarray],
    feature_set_name: str,
    modalities: list[str],
    clf_name: str,
    seed: int,
) -> CVResult:
    y_sub = y_all[indices]
    folds_sub = folds_all[indices]
    classes = sorted(np.unique(y_sub).tolist())
    class_to_col = {c: i for i, c in enumerate(classes)}

    oof_probs = np.zeros((len(indices), len(classes)), dtype=np.float32)
    oof_preds = np.empty(len(indices), dtype=object)
    fold_accs: list[float] = []
    fold_f1s: list[float] = []

    for fold in sorted(np.unique(folds_sub)):
        val_mask = folds_sub == fold
        tr_mask = ~val_mask

        tr_global = indices[tr_mask]
        va_global = indices[val_mask]

        prep = ModalityBlockPreprocessor(modalities)
        X_tr = prep.fit_transform(blocks, tr_global)
        X_va = prep.transform(blocks, va_global)

        model = fit_classifier(clf_name, X_tr, y_sub[tr_mask], seed=seed + int(fold))
        probs_raw = model.predict_proba(X_va)
        model_classes = list(model.classes_)

        aligned = np.zeros((len(va_global), len(classes)), dtype=np.float32)
        for j, cname in enumerate(model_classes):
            aligned[:, class_to_col[cname]] = probs_raw[:, j]

        preds = np.array([classes[i] for i in np.argmax(aligned, axis=1)], dtype=object)
        oof_probs[val_mask] = aligned
        oof_preds[val_mask] = preds

        fold_accs.append(float(accuracy_score(y_sub[val_mask], preds)))
        fold_f1s.append(float(f1_score(y_sub[val_mask], preds, average="macro")))

    return CVResult(
        task=task_name,
        feature_set=feature_set_name,
        modalities=modalities,
        clf_name=clf_name,
        classes=classes,
        oof_probs=oof_probs,
        oof_preds=oof_preds,
        y_true=y_sub,
        fold_accs=fold_accs,
        fold_f1s=fold_f1s,
    )


# ---------------------------------------------------------------------------
# Shortcut Sanity Check (Duration-only & Spectral-Rolloff-only)
# ---------------------------------------------------------------------------

def run_shortcut_sanity_checks(
    df: pd.DataFrame,
    blocks: dict[str, np.ndarray],
    mir_cols: list[str],
    seed: int,
) -> dict[str, dict[str, float]]:
    y = df["sub_genre"].to_numpy()
    folds = df["fold"].to_numpy()
    results: dict[str, dict[str, float]] = {}

    dur = df["active_seconds"].astype(float).to_numpy()[:, None]
    ro_col = mir_cols.index("spec_rolloff95_mean__wmean") if "spec_rolloff95_mean__wmean" in mir_cols else None
    checks: list[tuple[str, np.ndarray]] = [("duration_only", dur)]
    if ro_col is not None:
        checks.append(("rolloff95_only", blocks["mir"][:, [ro_col]]))

    for name, X_raw in checks:
        oof = np.empty(len(y), dtype=object)
        for fold in sorted(np.unique(folds)):
            va = folds == fold
            tr = ~va
            sc = StandardScaler()
            X_tr = sc.fit_transform(np.nan_to_num(X_raw[tr]))
            X_va = sc.transform(np.nan_to_num(X_raw[va]))
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            clf.fit(X_tr, y[tr])
            oof[va] = clf.predict(X_va)
        results[name] = {
            "leaf_acc": float(accuracy_score(y, oof)),
            "leaf_macro_f1": float(f1_score(y, oof, average="macro")),
        }
    return results


# ---------------------------------------------------------------------------
# Plotting & Error Export
# ---------------------------------------------------------------------------

def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.95), max(6, len(labels) * 0.8)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

FEATURE_SETS: dict[str, list[str]] = {
    "mir_only": ["mir"],
    "mert_only": ["mert"],
    "whisper_only": ["whisper"],
    "mert_whisper": ["mert", "whisper"],
    "mert_whisper_mir": ["mert", "whisper", "mir"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST_CSV)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--skip-mlp", action="store_true", help="Skip PyTorch MLP to run even faster.")
    return parser


def main(argv: list[str] | None = None) -> None:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)
    set_seed(args.seed)

    threads = args.torch_threads or max(1, (os.cpu_count() or 4) - 2)
    torch.set_num_threads(threads)

    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.report_dir)

    df, blocks, mir_cols = load_all_features(args.manifest_csv, args.features_dir)
    folds_all = df["fold"].to_numpy(dtype=int)
    y_parent_all = df["parent_genre"].to_numpy(dtype=object)
    y_leaf_all = df["sub_genre"].to_numpy(dtype=object)
    all_idx = np.arange(len(df))

    # 1. Shortcut sanity checks
    print("\n================ 1. SHORTCUT SANITY BASELINES (9-CLASS LEAF) ================")
    sanity = run_shortcut_sanity_checks(df, blocks, mir_cols, seed=args.seed)
    for name, metrics in sanity.items():
        print(f"  {name:18s} | acc={metrics['leaf_acc']:.4f} | macro_f1={metrics['leaf_macro_f1']:.4f}")

    # 2. Benchmark Level-1 (6 strict macro-genres) + Level-2 specialists
    nested_parents = {p: children for p, children in GENRE_HIERARCHY.items() if len(children) > 1}
    tasks: list[tuple[str, np.ndarray, np.ndarray]] = [("level1_macro", all_idx, y_parent_all)]
    for parent in sorted(nested_parents.keys()):
        p_idx = np.where(y_parent_all == parent)[0]
        tasks.append((f"level2_{parent}", p_idx, y_leaf_all))

    benchmark_rows: list[dict[str, object]] = []
    best_by_task: dict[str, CVResult] = {}

    for task_name, task_idx, y_target in tasks:
        print(f"\n================ BENCHMARK: {task_name} (n={len(task_idx)}) ================")
        for fs_name, modalities in FEATURE_SETS.items():
            clf_list = ["logreg", "svm_rbf"]
            if not args.skip_mlp:
                clf_list.append("mlp")
            if fs_name in {"mir_only", "mert_whisper_mir"}:
                clf_list.append("lightgbm")

            for clf_name in clf_list:
                res = evaluate_task_cv(
                    task_name=task_name,
                    indices=task_idx,
                    y_all=y_target,
                    folds_all=folds_all,
                    blocks=blocks,
                    feature_set_name=fs_name,
                    modalities=modalities,
                    clf_name=clf_name,
                    seed=args.seed,
                )
                benchmark_rows.append(
                    {
                        "task": task_name,
                        "feature_set": fs_name,
                        "classifier": clf_name,
                        "accuracy": f"{res.accuracy:.4f}",
                        "acc_std": f"{res.acc_std:.4f}",
                        "macro_f1": f"{res.macro_f1:.4f}",
                        "f1_std": f"{res.f1_std:.4f}",
                    }
                )
                marker = ""
                if task_name not in best_by_task or res.macro_f1 > best_by_task[task_name].macro_f1:
                    best_by_task[task_name] = res
                    marker = "  <-- BEST"
                print(
                    f"  {fs_name:18s} | {clf_name:9s} | "
                    f"acc={res.accuracy:.4f} (+/-{res.acc_std:.4f}) | "
                    f"macro_f1={res.macro_f1:.4f} (+/-{res.f1_std:.4f}){marker}"
                )

    bench_csv = args.report_dir / "cv_benchmark_results.csv"
    with bench_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(benchmark_rows[0].keys()))
        writer.writeheader()
        writer.writerows(benchmark_rows)
    print(f"\nSaved full CV benchmark table: {bench_csv}")

    # 3. End-to-End Cascaded 9-Class Out-of-Fold Evaluation
    print("\n================ 3. END-TO-END CASCADED HIERARCHICAL EVALUATION ================")
    best_l1 = best_by_task["level1_macro"]
    print(
        f"Best Level-1 model: {best_l1.feature_set} + {best_l1.clf_name} "
        f"(acc={best_l1.accuracy:.4f}, macro_f1={best_l1.macro_f1:.4f})"
    )
    print(classification_report(best_l1.y_true, best_l1.oof_preds, digits=4))

    # Build end-to-end 9-class OOF probabilities using out-of-fold specialists
    # Note: for songs whose predicted Level-1 parent differs from true parent,
    # we run the out-of-fold specialist trained on the SAME fold (zero leakage!).
    leaf_classes = sorted(np.unique(y_leaf_all).tolist())
    leaf_to_col = {c: i for i, c in enumerate(leaf_classes)}
    e2e_probs = np.zeros((len(df), len(leaf_classes)), dtype=np.float32)

    # Fit per-fold winning Level-2 specialists once so any predicted parent can be scored out-of-fold
    fold_specialists: dict[tuple[int, str], tuple[ModalityBlockPreprocessor, Any, list[str]]] = {}
    for parent in sorted(nested_parents.keys()):
        best_l2 = best_by_task[f"level2_{parent}"]
        print(
            f"Best Level-2 [{parent}]: {best_l2.feature_set} + {best_l2.clf_name} "
            f"(conditional acc={best_l2.accuracy:.4f}, macro_f1={best_l2.macro_f1:.4f})"
        )
        p_idx = np.where(y_parent_all == parent)[0]
        for fold in sorted(np.unique(folds_all)):
            tr_idx = p_idx[folds_all[p_idx] != fold]
            prep = ModalityBlockPreprocessor(best_l2.modalities)
            X_tr = prep.fit_transform(blocks, tr_idx)
            clf = fit_classifier(best_l2.clf_name, X_tr, y_leaf_all[tr_idx], seed=args.seed + int(fold))
            fold_specialists[(int(fold), parent)] = (prep, clf, list(clf.classes_))

    # Compute cascaded OOF leaf probabilities: P(leaf) = P(parent) * P(leaf | parent)
    for fold in sorted(np.unique(folds_all)):
        va_idx = np.where(folds_all == fold)[0]
        for p_col, parent in enumerate(best_l1.classes):
            p_prob = best_l1.oof_probs[va_idx, p_col]
            children = GENRE_HIERARCHY[parent]
            if len(children) == 1:
                e2e_probs[va_idx, leaf_to_col[children[0]]] = p_prob
            else:
                prep, clf, sp_classes = fold_specialists[(int(fold), parent)]
                X_va = prep.transform(blocks, va_idx)
                sp_probs = clf.predict_proba(X_va)
                for j, child in enumerate(sp_classes):
                    e2e_probs[va_idx, leaf_to_col[child]] = p_prob * sp_probs[:, j]

    e2e_preds = np.array([leaf_classes[i] for i in np.argmax(e2e_probs, axis=1)], dtype=object)
    e2e_acc = float(accuracy_score(y_leaf_all, e2e_preds))
    e2e_f1 = float(f1_score(y_leaf_all, e2e_preds, average="macro"))
    print(f"\nEnd-to-End 9-Class Hierarchical OOF: acc={e2e_acc:.4f} | macro_f1={e2e_f1:.4f}")
    print(classification_report(y_leaf_all, e2e_preds, target_names=leaf_classes, digits=4))

    # Save confusion matrices
    cm_l1_path = args.report_dir / "confusion_matrix_level1.png"
    cm_leaf_path = args.report_dir / "confusion_matrix_leaf.png"
    save_confusion_matrix(
        best_l1.y_true,
        best_l1.oof_preds,
        best_l1.classes,
        f"Level-1 Macro Genres (5-Fold OOF | F1={best_l1.macro_f1:.3f}, Acc={best_l1.accuracy:.3f})",
        cm_l1_path,
    )
    save_confusion_matrix(
        y_leaf_all,
        e2e_preds,
        leaf_classes,
        f"End-to-End 9 Leaf Genres (5-Fold OOF | F1={e2e_f1:.3f}, Acc={e2e_acc:.3f})",
        cm_leaf_path,
    )

    # Save top-25 highest-confidence misclassifications for error analysis
    err_rows: list[dict[str, object]] = []
    for i in range(len(df)):
        if e2e_preds[i] != y_leaf_all[i]:
            pred_col = leaf_to_col[e2e_preds[i]]
            true_col = leaf_to_col[y_leaf_all[i]]
            err_rows.append(
                {
                    "song_id": df.loc[i, "song_id"],
                    "title": df.loc[i, "title"],
                    "artist_or_channel": df.loc[i, "artist_or_channel"],
                    "true_parent": y_parent_all[i],
                    "pred_parent": best_l1.oof_preds[i],
                    "true_leaf": y_leaf_all[i],
                    "pred_leaf": e2e_preds[i],
                    "pred_confidence": f"{e2e_probs[i, pred_col]:.4f}",
                    "true_prob": f"{e2e_probs[i, true_col]:.4f}",
                    "fold": int(folds_all[i]),
                }
            )
    err_rows.sort(key=lambda r: float(r["pred_confidence"]), reverse=True)
    err_csv = args.report_dir / "top_misclassifications.csv"
    if err_rows:
        with err_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(err_rows[0].keys()))
            writer.writeheader()
            writer.writerows(err_rows[:50])

    # 4. Refit Winning Level-1 & Level-2 Models on Full Dataset & Save Bundle
    print("\n================ 4. REFITTING FINAL PRODUCTION MODELS ON ALL 986 SONGS ================")
    l1_prep = ModalityBlockPreprocessor(best_l1.modalities)
    X_l1_full = l1_prep.fit_transform(blocks)
    l1_clf = fit_classifier(best_l1.clf_name, X_l1_full, y_parent_all, seed=args.seed)

    l2_models: dict[str, dict[str, Any]] = {}
    for parent in sorted(nested_parents.keys()):
        best_l2 = best_by_task[f"level2_{parent}"]
        p_idx = np.where(y_parent_all == parent)[0]
        p_prep = ModalityBlockPreprocessor(best_l2.modalities)
        X_p_full = p_prep.fit_transform(blocks, p_idx)
        p_clf = fit_classifier(best_l2.clf_name, X_p_full, y_leaf_all[p_idx], seed=args.seed)
        l2_models[parent] = {
            "feature_set": best_l2.feature_set,
            "modalities": best_l2.modalities,
            "classifier_name": best_l2.clf_name,
            "preprocessor": p_prep,
            "model": p_clf,
            "classes": list(p_clf.classes_),
            "cv_macro_f1": best_l2.macro_f1,
            "cv_accuracy": best_l2.accuracy,
        }

    bundle = {
        "hierarchy": GENRE_HIERARCHY,
        "mert_model_name": MERT_MODEL_NAME,
        "whisper_model_name": WHISPER_MODEL_NAME,
        "mir_feature_columns": mir_cols,
        "level1": {
            "feature_set": best_l1.feature_set,
            "modalities": best_l1.modalities,
            "classifier_name": best_l1.clf_name,
            "preprocessor": l1_prep,
            "model": l1_clf,
            "classes": list(l1_clf.classes_),
            "cv_macro_f1": best_l1.macro_f1,
            "cv_accuracy": best_l1.accuracy,
        },
        "level2": l2_models,
        "metrics": {
            "num_songs": len(df),
            "level1_oof_accuracy": best_l1.accuracy,
            "level1_oof_macro_f1": best_l1.macro_f1,
            "e2e_leaf_oof_accuracy": e2e_acc,
            "e2e_leaf_oof_macro_f1": e2e_f1,
            "shortcut_sanity": sanity,
        },
    }

    bundle_path = args.checkpoint_dir / "hierarchical_model.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    card = {
        "checkpoint": str(bundle_path),
        "num_songs": len(df),
        "mert_model": MERT_MODEL_NAME,
        "whisper_model": WHISPER_MODEL_NAME,
        "level1_winner": {
            "feature_set": best_l1.feature_set,
            "classifier": best_l1.clf_name,
            "cv_accuracy": round(best_l1.accuracy, 4),
            "cv_macro_f1": round(best_l1.macro_f1, 4),
        },
        "level2_winners": {
            p: {
                "feature_set": m["feature_set"],
                "classifier": m["classifier_name"],
                "cv_accuracy": round(m["cv_accuracy"], 4),
                "cv_macro_f1": round(m["cv_macro_f1"], 4),
            }
            for p, m in l2_models.items()
        },
        "end_to_end_9class": {
            "cv_accuracy": round(e2e_acc, 4),
            "cv_macro_f1": round(e2e_f1, 4),
        },
        "shortcut_sanity": sanity,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    card_path = args.checkpoint_dir / "model_card.json"
    write_json(card_path, card)

    print(f"\nSaved production model bundle : {bundle_path}")
    print(f"Saved model summary card      : {card_path}")
    print(f"Saved Level-1 confusion matrix: {cm_l1_path}")
    print(f"Saved Leaf confusion matrix   : {cm_leaf_path}")
    print(f"Saved top misclassifications  : {err_csv}")
    print(f"Total training + CV time      : {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

"""Streamlit frontend for 2-level hierarchical music genre prediction.

Supports switching between:
  1. Hierarchical MERT-v1-95M + Whisper Dual-Encoder (checkpoints/hierarchical_model.joblib)
  2. Audio CRNN: 2D CNN + CoordConv + BiGRU + Attention (checkpoints/crnn_best_fold0.pt)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config import AUDIO_EXTENSIONS, DEFAULT_CHECKPOINT_DIR, GENRE_HIERARCHY
from predict import DEFAULT_MODEL_BUNDLE, HierarchicalGenrePredictor
from predict_crnn import predict_crnn


def format_label(label: str) -> str:
    return label.replace("_", " ").title()


def save_upload_to_temp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fp:
        fp.write(uploaded_file.getbuffer())
        return Path(fp.name)


def prob_df(prob_dict: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Genre": format_label(k), "Probability": v} for k, v in prob_dict.items()]
    ).sort_values("Probability", ascending=False)


@st.cache_resource(show_spinner="Loading MERT-v1-95M, Whisper encoder & hierarchical classifiers...")
def load_predictor(checkpoint_path_str: str) -> HierarchicalGenrePredictor:
    predictor = HierarchicalGenrePredictor(bundle_path=Path(checkpoint_path_str))
    predictor.load_encoders()
    return predictor


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        with path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    return None


def main() -> None:
    st.set_page_config(page_title="Music Genre Prediction", page_icon="🎵", layout="centered")

    st.title("Music Genre Prediction")
    st.caption("2-level hierarchical classifier supporting **MERT-v1-95M + Whisper** and **Audio CRNN (CNN + BiGRU)**.")

    with st.sidebar:
        st.header("Model Selection")
        backend = st.radio(
            "Model backend",
            ["MERT + Whisper (Hierarchical)", "Audio CRNN (CNN + BiGRU)"],
            index=0,
        )

        if backend.startswith("MERT"):
            default_ckpt = str(DEFAULT_MODEL_BUNDLE)
            checkpoint_path = Path(st.text_input("Model bundle path", value=default_ckpt))
            card = load_json_if_exists(checkpoint_path.parent / "model_card.json")
            if card:
                st.metric("5-Fold Level-1 CV Accuracy", f"{card['level1_winner']['cv_accuracy']:.2%}")
                st.metric("5-Fold Leaf CV Accuracy", f"{card['end_to_end_9class']['cv_accuracy']:.2%}")
                st.caption(
                    f"Trained on **{card['num_songs']}** songs using "
                    f"`{card['level1_winner']['feature_set']} + {card['level1_winner']['classifier']}`."
                )
        else:
            default_ckpt = str(DEFAULT_CHECKPOINT_DIR / "crnn_best_fold0.pt")
            checkpoint_path = Path(st.text_input("CRNN checkpoint path", value=default_ckpt))
            card = load_json_if_exists(checkpoint_path.parent / "crnn_model_card.json")
            if card:
                st.metric("CRNN Level-1 Accuracy", f"{card['level1_acc']:.2%}")
                st.metric("CRNN Leaf Accuracy", f"{card['leaf_acc']:.2%}")
                st.caption(f"Evaluated on **{card['num_songs']}** songs (folds: {card['folds_evaluated']}).")

        st.divider()
        st.subheader("Genre Hierarchy")
        for parent, children in GENRE_HIERARCHY.items():
            if len(children) == 1:
                st.markdown(f"- **{format_label(parent)}**")
            else:
                nested = ", ".join(format_label(c) for c in children)
                st.markdown(f"- **{format_label(parent)}** → {nested}")

    uploaded_file = st.file_uploader(
        "Upload a song",
        type=[ext.lstrip(".") for ext in sorted(AUDIO_EXTENSIONS)],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)

    predict_clicked = st.button(
        "Predict Genre",
        type="primary",
        disabled=uploaded_file is None,
        use_container_width=True,
    )

    if not predict_clicked:
        return

    if not checkpoint_path.exists():
        hint = "python train_hierarchical.py" if backend.startswith("MERT") else "python train_crnn.py"
        st.error(f"Checkpoint not found: `{checkpoint_path}`. Run `{hint}` first.")
        return

    if uploaded_file is None:
        st.error("Please upload an audio file first.")
        return

    temp_path = save_upload_to_temp(uploaded_file)
    status = st.status(f"Running {backend}...", expanded=True)
    try:
        if backend.startswith("MERT"):
            predictor = load_predictor(str(checkpoint_path))
            result = predictor.predict(temp_path, progress_callback=lambda m: status.write(m))
        else:
            status.write("Cleaning audio, extracting 3-channel HPSS Log-Mel windows, and running Audio CRNN...")
            raw = predict_crnn(temp_path, checkpoint_path)
            children = GENRE_HIERARCHY.get(raw["parent_genre"], [raw["parent_genre"]])
            has_nested = len(children) > 1
            cond = {}
            if has_nested:
                sub_sum = sum(raw["leaf_probabilities"].get(c, 0.0) for c in children) + 1e-8
                cond = {c: raw["leaf_probabilities"].get(c, 0.0) / sub_sum for c in children}
                cond = dict(sorted(cond.items(), key=lambda kv: kv[1], reverse=True))
                pred_sub = next(iter(cond))
                pred_sub_conf = cond[pred_sub]
            else:
                pred_sub = raw["parent_genre"]
                pred_sub_conf = raw["parent_confidence"]
            result = {
                **raw,
                "has_nested_subgenres": has_nested,
                "sub_genre": pred_sub,
                "sub_confidence": pred_sub_conf,
                "level2_conditional_probabilities": cond,
                "mert_windows": raw["windows"],
                "whisper_windows": 0,
                "warning": "",
            }
        status.update(label="Prediction complete", state="complete", expanded=False)
    except Exception as exc:
        status.update(label="Prediction failed", state="error", expanded=True)
        st.error(f"Prediction failed: {exc}")
        return
    finally:
        if temp_path.exists():
            temp_path.unlink()

    if result["warning"]:
        st.warning(result["warning"])

    st.subheader("Predicted Genre")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Level 1 · Macro-Genre",
            format_label(result["parent_genre"]),
            f"{result['parent_confidence']:.1%} confidence",
        )
    with col2:
        if result["has_nested_subgenres"]:
            st.metric(
                "Level 2 · Nested Sub-Genre",
                format_label(result["sub_genre"]),
                f"{result['sub_confidence']:.1%} within {format_label(result['parent_genre'])}",
            )
        else:
            st.metric(
                "Final Leaf Genre",
                format_label(result["leaf_genre"]),
                f"{result['leaf_confidence']:.1%} confidence",
            )

    if backend.startswith("MERT"):
        st.caption(
            f"Active audio analyzed: **{result['active_seconds'] / 60.0:.2f} min** "
            f"({result['mert_windows']} MERT windows · {result['whisper_windows']} Whisper windows)"
        )
    else:
        st.caption(
            f"Active audio analyzed: **{result['active_seconds'] / 60.0:.2f} min** "
            f"({result['mert_windows']} 3-ch HPSS Log-Mel windows via Audio CRNN)"
        )

    tab_l1, tab_l2, tab_all = st.tabs(["Level 1 (6 Macro)", "Level 2 (Nested)", "All Leaf Genres"])

    with tab_l1:
        df_l1 = prob_df(result["level1_probabilities"])
        st.bar_chart(df_l1, x="Genre", y="Probability")
        tbl = df_l1.copy()
        tbl["Probability"] = tbl["Probability"].map(lambda v: f"{v:.2%}")
        st.dataframe(tbl, hide_index=True, use_container_width=True)

    with tab_l2:
        if result["has_nested_subgenres"]:
            st.write(f"Breakdown inside **{format_label(result['parent_genre'])}**:")
            df_l2 = prob_df(result["level2_conditional_probabilities"])
            st.bar_chart(df_l2, x="Genre", y="Probability")
            tbl2 = df_l2.copy()
            tbl2["Probability"] = tbl2["Probability"].map(lambda v: f"{v:.2%}")
            st.dataframe(tbl2, hide_index=True, use_container_width=True)
        else:
            st.info(f"**{format_label(result['parent_genre'])}** is a standalone strict genre (no nested sub-genres).")

    with tab_all:
        df_leaf = prob_df(result["leaf_probabilities"])
        st.bar_chart(df_leaf, x="Genre", y="Probability")
        tbl_all = df_leaf.copy()
        tbl_all["Probability"] = tbl_all["Probability"].map(lambda v: f"{v:.2%}")
        st.dataframe(tbl_all, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()

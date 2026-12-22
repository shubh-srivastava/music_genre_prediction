# Music Genre Prediction

This project classifies Indian and global music into **2-level hierarchical genres** (**6 acoustically non-overlapping macro-genres** and **10 nested leaf sub-genres**) with **two complementary model architectures** running on local CPU:

1. **Primary Model — Dual-Encoder Transfer Learning (`MERT-v1-95M` + `Whisper`):**
   - **`m-a-p/MERT-v1-95M`** (pretrained on 160,000+ hours of music for harmony, timbre, rhythm, and instrumentation)
   - **`openai/whisper-base` encoder** (encoder-only — captures vocal phonetics & language cues like Punjabi vs. Hindi/Urdu without slow text decoding)
   - **Classical MIR Features + LightGBM** (fast tabular baseline & fusion benchmark)
2. **Trained-from-Scratch Deep Audio Model — `AudioCRNN` (2D CNN + Frequency CoordConv + BiGRU + Attention Pooling):**
   - Trained end-to-end on native-resolution **float32 3-channel HPSS Log-Mel spectrograms** (`[Full, Harmonic, Percussive]` + explicit frequency coordinate channel) with **SpecAugment**, **Mixup**, **random high-frequency rolloff**, and **song-level soft probability averaging**.

> For a deep dive into the engineering evolution, DSP & deep learning theory, code walkthrough, design decisions, benchmark ablations, and market relevance, see **[IMPLEMENTATION_AND_EXPLANATION.md](IMPLEMENTATION_AND_EXPLANATION.md)**.

---

## Key Techniques Used

### 1. Strict + Nested 2-Level Hierarchical Genre Taxonomy (6 Macro → 10 Leaf)
Every Level-1 parent is acoustically non-overlapping; finer regional/style distinctions live at Level 2:

| Level 1 (`parent_genre`) | Level 2 (`sub_genre`) | Acoustic Scope |
| :--- | :--- | :--- |
| **`indian_traditional`** | `indian_classical`, `ghazal` | Pure Hindustani/Carnatic ragas & non-film Ghazals (tanpura, sitar, sarod, flute, harmonium, tabla — zero Bollywood film songs) |
| **`retro_bollywood`** | `retro_bollywood` | 1950s–1970s golden-era orchestral film songs (strictly pre-1980) |
| **`edm`** | `edm` | Electronic dance music (synths, electronic drops, 4-on-the-floor / breakbeat production) |
| **`hiphop`** | `desi_hiphop`, `punjabi_hiphop_trap` | Rapped/rhythmic vocals, 808 sub-bass, trap/drill/boom-bap beats |
| **`modern_melodic`** | `acoustic_indie`, `bollywood_romantic` | Contemporary melodic vocals (stripped-down indie singer-songwriters vs. orchestrated Bollywood romantic ballads) |
| **`desi_dance`** | `punjabi`, `bollywood_dance` | High-energy Indian dance/party percussion (separates traditional/dhol Punjabi Bhangra from upbeat modern Bollywood dance/item hits like *Balma*, *Sheila Ki Jawani*, *Ghungroo*) |

### 2. Curated YouTube Music Collection & 50 GB Disk Guardrail
- **`build_data_plan.py`**: Fetches metadata (`yt-dlp --flat-playlist`) across 33 verified official/curated YouTube Music playlists, enforces duration filters (`90s–720s`, `<=1800s` for `indian_classical`), deduplicates within and across genres, filters Punjabi-trap bleed, and round-robin balances selections into `data_plan.csv`.
- **`download_dataset.py`**: Resumable 4-worker `192K` MP3 downloader into `data_raw/<parent_genre>/<sub_genre>/` with a **hard 50 GB disk cap** across `data_raw/` and `features/`.

### 3. Automated Audit & Leakage-Free 5-Fold Song-Level Splits
- **`audit_dataset.py`**: Separates blocking errors (corrupt audio, exact MD5 dupes, `<15s` active audio) from non-blocking informational warnings (artist concentration, high silence, spectral rolloff skew, cross-genre title overlap).
- **`create_splits.py`**: Random 5-fold `StratifiedKFold` at the **`song_id` level** strictly before window extraction (`data_manifest.csv`).

### 4. Variable-Length Preprocessing (No Zero-Padding, No `224×224` Squishing)
- **`extract_features.py`**: Uses fast `soundfile + scipy + numpy` decoding, leading/trailing silence trim (`top_db=30`), peak-safe RMS loudness normalization (`-20 dBFS`), and active 10-second window sampling (up to `K = 6` windows/song) to cache:
  - `--mode mir`: 396 classical MIR features (`features/mir_features.parquet`)
  - `--mode mert`: `MERT-v1-95M` multi-layer song & window embeddings (`features/mert_cache/`)
  - `--mode whisper`: `Whisper-base` encoder vocal embeddings (`features/whisper_cache/`)
  - `--mode mel`: 3-channel `[Full, Harmonic, Percussive]` float16 Log-Mel spectrograms (`features/mel_cache/`) for `AudioCRNN`

### 5. Two Model Pipelines
- **`train_hierarchical.py`**: Benchmarks 5 feature combinations × 4 classifiers (LogReg, RBF-SVM, regularized PyTorch MLP, LightGBM) across 5 folds with block-wise StandardScaler + L2 normalization and shortcut sanity checks (`duration_only`, `rolloff95_only`), saving the winning Level-1 + Level-2 specialists to `checkpoints/hierarchical_model.joblib`.
- **`train_crnn.py` (`crnn_model.py`)**: Trains a compact ~1.6M-param **Audio CRNN** (4 frequency-aware 2D Conv blocks + CoordConv frequency channel + 2-layer BiGRU + Gated Attention Pooling + dual Level-1/Leaf heads) with SpecAugment, Mixup, random 8s crops, random high-frequency rolloff, AdamW + CosineAnnealingLR, and song-level soft probability validation.

---

## Project Files

```text
build_data_plan.py       # Fetch YT Music playlist metadata, filter/dedup, write data_plan.csv
download_dataset.py      # Resumable 192K MP3 downloader for selected tracks (50 GB hard cap)
audit_dataset.py         # Blocking error checks + non-blocking warnings & inventory CSV
create_splits.py         # Leakage-free random song-level 5-fold StratifiedKFold manifest
extract_features.py      # Active window extraction + MIR / MERT / Whisper / 3-ch Mel cache
modeling.py              # Shared ModalityBlockPreprocessor & TorchMLPClassifier classes
train_hierarchical.py    # 5-fold CV benchmark + Level-1/Level-2 MERT+Whisper training
crnn_model.py            # AudioCRNN architecture (2D CNN + CoordConv + BiGRU + Attention)
train_crnn.py            # End-to-end Audio CRNN training & song-level evaluation
predict.py               # MERT+Whisper hierarchical CLI predictor (song or folder)
predict_crnn.py          # Audio CRNN CLI predictor
app.py                   # Streamlit UI (switch between MERT+Whisper and Audio CRNN)
config.py / utils.py     # Shared paths, genre hierarchy, and helpers
```

---

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Make sure `yt-dlp` and `ffmpeg` are available on your `PATH`.

---

## End-to-End Commands

### 1. Download Any New Selected Tracks (Resumable, 50 GB Cap)
```powershell
python download_dataset.py --plan-csv data_plan.csv --output-dir data_raw --max-gb 50 --workers 4
```

### 2. Re-Audit Audio & Rebuild 5-Fold Song-Level Splits
```powershell
python audit_dataset.py --data-root data_raw --plan-csv data_plan.csv --no-fail --workers 6
python create_splits.py --inventory-csv reports/audit_inventory.csv --output-csv data_manifest.csv
```

### 3. Extract Cached Features (Resumes Automatically — Only Processes Missing Songs)
```powershell
# For MERT + Whisper + MIR hierarchical models:
python extract_features.py --manifest-csv data_manifest.csv --mode mir --max-gb 50
python extract_features.py --manifest-csv data_manifest.csv --mode whisper --max-gb 50
python extract_features.py --manifest-csv data_manifest.csv --mode mert --max-gb 50

# For Audio CRNN (3-channel HPSS Log-Mel spectrograms):
python extract_features.py --manifest-csv data_manifest.csv --mode mel --max-gb 50
```

### 4. Train Models
```powershell
# Track A: Hierarchical MERT + Whisper + MIR (5-fold CV + refits production bundle)
python train_hierarchical.py

# Track B: Audio CRNN (2D CNN + CoordConv + BiGRU + Attention Pooling)
# Fast single-fold run on CPU (~15-25 min):
python train_crnn.py --fold 0 --epochs 40 --batch-size 32

# Full 5-fold Audio CRNN CV (optional, longer on CPU / fast on GPU):
python train_crnn.py --fold all --epochs 40 --batch-size 32
```

### 5. Predict Unseen Songs (CLI or Streamlit UI)
```powershell
# MERT + Whisper hierarchical CLI (single song or folder):
python predict.py path\to\song.mp3
python predict.py path\to\songs_folder --output-csv predictions.csv

# Audio CRNN CLI:
python predict_crnn.py path\to\song.mp3 --checkpoint checkpoints\crnn_best_fold0.pt

# Streamlit Web UI (supports both MERT+Whisper and Audio CRNN):
python -m streamlit run app.py
```

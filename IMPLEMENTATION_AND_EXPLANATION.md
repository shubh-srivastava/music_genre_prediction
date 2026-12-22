# Music Genre Prediction — Complete Beginner-Friendly Guide, Code Walkthrough & Theory

> **Who is this guide for?**  
> Anyone picking up this repository with **zero prior context** — whether you are a teammate, an interviewer, a professor, or someone new to Machine Learning and Audio Processing. Every concept is explained in plain English first, followed by the exact math, **real code snippets cited directly from the project**, why each decision was made, our real benchmark numbers, and why this technology matters in the real-world music industry.

---

## Table of Contents

1. [What Does This Project Do? (The 60-Second Explanation)](#1-what-does-this-project-do-the-60-second-explanation)
2. [Plain-English Glossary (Terms You Will See)](#2-plain-english-glossary-terms-you-will-see)
3. [The Story Behind the Project: Why Our First Two CNNs Failed](#3-the-story-behind-the-project-why-our-first-two-cnns-failed)
4. [Step 1 — Designing Clean Genres (The 2-Level Tree & The "Balma" Lesson)](#4-step-1--designing-clean-genres-the-2-level-tree--the-balma-lesson)
5. [Step 2 — Collecting, Downloading, Auditing & Splitting the Data](#5-step-2--collecting-downloading-auditing--splitting-the-data)
6. [Step 3 — Audio Cleaning & Feature Extraction (How Computers "Hear" Music)](#6-step-3--audio-cleaning--feature-extraction-how-computers-hear-music)
7. [Step 4 — Model Track A: MERT + Whisper + MIR (Our Best Model)](#7-step-4--model-track-a-mert--whisper--mir-our-best-model)
8. [Step 5 — Model Track B: Audio CRNN (Our Trained-from-Scratch Deep CNN)](#8-step-5--model-track-b-audio-crnn-our-trained-from-scratch-deep-cnn)
9. [Step 6 — Prediction & The Web App (`predict.py` & `app.py`)](#9-step-6--prediction--the-web-app-predictpy--apppy)
10. [Real Results: Proof That the System Works (1,150 Songs, 10 Genres)](#10-real-results-proof-that-the-system-works-1150-songs-10-genres)
11. [Why Does This Matter in the Real World? (Market Relevance)](#11-why-does-this-matter-in-the-real-world-market-relevance)
12. [Common Questions & Design Decisions (Interview / Viva Q&A)](#12-common-questions--design-decisions-interview--viva-qa)

---

## 1. What Does This Project Do? (The 60-Second Explanation)

Imagine you upload any MP3 song — say a 20-minute sitar raga, an Arijit Singh Bollywood ballad, a Sidhu Moose Wala Punjabi trap track, an Avicii EDM anthem, or *"Balma"* from *Khiladi 786*.

This project listens to the raw audio waveform (no song title, no artist name, no metadata!) and predicts **two levels of genre** on a normal laptop CPU:

1. **Level 1 — Broad Sound Family (6 Macro-Genres):**  
   e.g., *"This is `Hip-Hop` (94% confident)"* or *"This is `Desi Dance` (91% confident)"*.
2. **Level 2 — Specific Sub-Genre (10 Leaf Genres):**  
   e.g., *"Inside `Hip-Hop`, this is `Punjabi Hip-Hop / Trap` (95% confident)"* or *"Inside `Desi Dance`, this is `Bollywood Dance` (89% confident)"*.

### Big-Picture Pipeline Diagram

```mermaid
flowchart LR
    A["1. Collect Playlists\nYouTube Music\n(build_data_plan.py)"] --> B["2. Download MP3s\nUniform 192 kbps\n50 GB Safety Cap\n(download_dataset.py)"]
    B --> C["3. Audit Audio\nCheck Corrupt/Dupes\n(audit_dataset.py)"]
    C --> D["4. Fair 5-Fold Split\nSplit by Whole Song\n(create_splits.py)"]
    D --> E["5. Clean & Slice\nTrim Silence, Norm Vol\nPick 6 Active 10s Clips\n(extract_features.py)"]
    E --> F["6A. Extract Fingerprints\nMERT + Whisper + MIR\n(Cached to disk)"]
    E --> G["6B. Extract Spectrograms\n3-Ch HPSS Log-Mel\n(Cached to disk)"]
    F --> H["7A. Train Fast MLPs/SVMs\nLevel-1 + Level-2\n(train_hierarchical.py)"]
    G --> I["7B. Train Audio CRNN\n2D CNN + BiGRU\n(train_crnn.py)"]
    H --> J["8. Predict & Web UI\npredict.py / app.py"]
    I --> J
```

---

## 2. Plain-English Glossary (Terms You Will See)

If you have never worked with audio or AI before, keep this tiny cheat-sheet handy:

| Term | Plain-English Meaning |
| :--- | :--- |
| **Waveform** | The raw digital audio file: thousands of numbers per second recording how fast a speaker cone vibrates (e.g., `22,050` numbers per second = `22,050 Hz` sample rate). |
| **Spectrogram** | Turning sound into a 2D heat-map picture: **Left-to-right = Time**, **Bottom-to-top = Pitch/Frequency** (bass at bottom, vocals in middle, cymbals at top), **Brightness = Loudness**. |
| **Mel Scale** | A frequency scale warped to match how **human ears** hear pitch (we hear small differences in low notes much better than in super-high notes). |
| **Embedding** | A compact list of numbers (e.g., `768` numbers) produced by a neural network that acts as a **musical fingerprint** summarizing what a song sounds like. |
| **Foundation Model** | A huge AI model already trained by research labs on hundreds of thousands of hours of audio (like `MERT` on music and `Whisper` on human voices). Instead of teaching a model from scratch, we reuse its already-trained "ears." |
| **Data Leakage** | Accidentally letting test-exam answers sneak into the training material (for example, putting minute 1–3 of a song in training and minute 4–6 of the *same* song in testing). It makes accuracy look artificially high during testing, then fail on real new songs. |
| **5-Fold Cross-Validation (CV)** | Splitting the dataset into 5 equal groups ("folds"). We train on 4 groups and test on the 5th, repeating 5 times so **every single song is tested fairly as an unseen song exactly once**. |
| **Accuracy vs. Macro-F1** | **Accuracy** = % of all songs guessed right. **Macro-F1** = average score across *every genre equally*, so a genre with 81 songs counts just as much as one with 125 songs. |
| **Overfitting** | When a model memorizes the training songs (getting 99–100% on training) instead of learning general musical rules, causing poor predictions on new songs. |
| **Shortcut Learning** | When an AI cheats using non-musical clues — e.g., noticing *"Classical songs are usually 15 minutes long"* or *"Old Bollywood videos have static hiss"* instead of listening to the music. |

---

## 3. The Story Behind the Project: Why Our First Two CNNs Failed

Understanding **what went wrong earlier** is the best way to understand why every file in the current project exists.

### Attempt 1: Slicing Songs into 3-Second Pictures + ImageNet ResNet-18
Originally, the project turned 3-second song clips into PNG spectrogram pictures and trained **ResNet-18** (a famous image-recognition CNN pretrained on ImageNet — photos of dogs, cars, and trees).

**Five hidden bugs killed it:**
1. **Severe Data Leakage in Classical & Ghazal:** Long classical recordings were chopped into 100 clips named `classical001.wav .. classical100.wav`. Only 38 of 100 classical songs were even used (62 were thrown away!), and different clips of the *same* recording landed in both training and test sets. Classical showed a fake **99.3%** test score while non-leaked genres collapsed (`punjabi`: **36.6%**, `bollywood_new`: **42.6%**).
2. **Solid-White "Silence" Bug:** Songs shorter than 3 minutes (35 hip-hop songs, 27 old Bollywood songs, 26 indie songs) were padded with digital zeros (pure silence). When converting an all-zero chunk to decibels using `ref=np.max`, math clamped `0 / 0` to `0 dB` → turning pure silence into **solid bright-white pictures** labeled mostly `hiphop` and `indian_indie`!
3. **3 Seconds Is Too Short:** A 3-second slice of an EDM song might be a quiet piano intro; a 3-second slice of a Bollywood song might be a guitar riff.
4. **Overlapping Labels:** Modern Punjabi songs (Sidhu Moose Wala, AP Dhillon, Karan Aujla) use the exact same hip-hop 808 trap beats as Desi Hip-Hop, so **350 out of 900** Punjabi chunks were predicted as `hiphop` (more than `punjabi` itself!).
5. **Vision CNN Mismatch + Zero Augmentation:** ResNet-18 has **11.2 million parameters**, had zero audio augmentation, used a high constant learning rate (`1e-3`), and started overfitting by **Epoch 2** while taking **8 hours** on CPU.

### Attempt 2: Squishing an Entire Song into One `224×224` Picture
Next, we tried putting an **entire song** into a single `224×224` spectrogram image. Surprisingly, test accuracy jumped to ~87.5% — **yet it still failed on real songs!** Why?
- **Mathematical Time-Blurring:** A 4-minute song has ~10,300 time frames; a 20-minute classical song has ~51,600 frames. Squishing 10,000–50,000 frames into **224 pixels wide** means each pixel column averages **1 to 5+ seconds of audio**. Every drum beat, BPM, hi-hat, and melody note gets blurred into mush.
- **Shortcut Learning:** Because different genres had different average lengths (classical ~10 min vs. hip-hop ~3 min) and different YouTube download sources (music videos with silent intros vs. clean audio), the CNN cheated by reading **song length and video intros** instead of music.

### The Breakthrough (Attempt 3 — This Project)
We rebuilt the project from the ground up on four solid pillars:
1. **Fix the Genres:** Separate genres strictly by **how they sound**, using a 2-level hierarchy.
2. **Fix the Data:** Clean studio YouTube Music playlists, uniform bitrate, zero-leakage song-level splits, silence trimming, and **6 active 10-second clips per song** (constant time scale, zero padding, zero squishing!).
3. **Use Real Audio AI Brains (Track A):** Combine **`MERT-v1-95M`** (a music foundation model trained on 160,000+ hours of music) + **`Whisper`** (a vocal/language model trained on 680,000 hours of speech) + **MIR DSP features**.
4. **Build a Proper Audio CNN Too (Track B):** A compact **1.74M-parameter `AudioCRNN`** built specifically for sound (3-channel Harmonic/Percussive Log-Mel + Frequency CoordConv + BiGRU + Attention + SpecAugment + Mixup).

---

## 4. Step 1 — Designing Clean Genres (The 2-Level Tree & The "Balma" Lesson)

### Why "Bollywood" and "Punjabi" Cannot Be Flat Genres
**"Bollywood"** is a movie industry; **"Punjabi"** is a language. Neither is a single musical sound!
- A Bollywood movie can contain a soft acoustic ballad (*Iktara*), a rock anthem (*Bulleya*), a 1950s orchestral classic (*Lag Ja Gale*), or an energetic dance item number (*Balma*, *Sheila Ki Jawani*).
- A Punjabi artist can make a traditional dhol Bhangra wedding song (*Tunak Tunak Tun*, *Mundian To Bach Ke*) OR a dark 808 trap hip-hop track (*295*, *Brown Munde*).

### The Solution: 6 Strict Macro-Genres → 10 Nested Leaf Genres
In [config.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/config.py#L16-L24), we define a **2-level tree**:

```python
# config.py (lines 17-24)
GENRE_HIERARCHY: dict[str, list[str]] = {
    "indian_traditional": ["indian_classical", "ghazal"],
    "retro_bollywood": ["retro_bollywood"],
    "edm": ["edm"],
    "hiphop": ["desi_hiphop", "punjabi_hiphop_trap"],
    "modern_melodic": ["acoustic_indie", "bollywood_romantic"],
    "desi_dance": ["punjabi", "bollywood_dance"],
}
```

**How to read this tree:**
- **Level 1 (Left side — 6 Strict Macro-Genres):** Every parent has a completely distinct *acoustic sound*:
  1. `indian_traditional` (125 classical + 81 ghazal = 206 songs): Acoustic Indian instruments (sitar, tanpura, harmonium, tabla, flute), no Western drum kits.
  2. `retro_bollywood` (124 songs): 1950s–1970s golden-era orchestral playback classics.
  3. `edm` (125 songs): Electronic synthesizers, 4-on-the-floor kicks, club drops.
  4. `hiphop` (86 desi + 122 punjabi trap = 208 songs): Rapped vocals, 808 sub-bass, trap/drill/boom-bap beats.
  5. `modern_melodic` (125 indie + 124 romantic = 249 songs): Slow-to-midtempo contemporary emotional/melodic songs.
  6. `desi_dance` (123 punjabi + 115 bollywood dance = 238 songs): High-energy Indian dance/party percussion.
- **Level 2 (Right side — 10 Specific Leaves):** Inside the 4 macro-genres that have two children, a **dedicated specialist classifier** makes the fine distinction (e.g., inside `hiphop`, one specialist focuses *only* on telling `desi_hiphop` apart from `punjabi_hiphop_trap`!).

### The Real-World "Balma" Discovery (Closed-World Lesson)
Earlier, before we added `bollywood_dance`, we tested the upbeat dance song **"Balma"** (from *Khiladi 786*). The old 9-class model predicted **`punjabi` (85.76%)**.
- **Why?** A classifier works like a multiple-choice exam — its probabilities *must* add up to 100% across the choices it was given. Since `bollywood_dance` wasn't on the exam, *"Balma"* was too energetic for `modern_melodic` (slow romantic/indie), too modern for `retro_bollywood` (1950s–70s), and too Indian-percussive for Western `edm` — leaving `punjabi` (the only upbeat Indian dance class) as the closest acoustic choice.
- **How we fixed it:** We created **`desi_dance`** as the shared upbeat Indian dance macro-genre and added **`bollywood_dance`** (115 tracks from official 00s/10s/modern Bollywood Dance playlists) right beside `punjabi`. Now Level 1 recognizes high-energy Indian dance, and the `desi_dance` Level-2 specialist separates Punjabi Bhangra from Hindi Bollywood dance at **90.34% accuracy**!

### How Final Probabilities Are Calculated (Cascaded Math)
For any sub-genre $c$ inside parent genre $p$:

$$P(\text{leaf } c \mid \text{song}) = P(\text{parent } p \mid \text{song}) \times P(\text{leaf } c \mid \text{parent } p,\, \text{song})$$

*Simple example:* If Level 1 says `hiphop` = `92%`, and the `hiphop` specialist says `punjabi_hiphop_trap` = `95%` and `desi_hiphop` = `5%`, then:
- `punjabi_hiphop_trap` final probability = $0.92 \times 0.95 = 87.4\%$
- `desi_hiphop` final probability = $0.92 \times 0.05 = 4.6\%$

---

## 5. Step 2 — Collecting, Downloading, Auditing & Splitting the Data

### 5.1 Playlist Discovery & Filtering (`build_data_plan.py`)
We curated **33 verified public YouTube Music playlists** (3–6 per leaf genre, stored in [playlists_catalog.csv](file:///c:/Users/Sriva/Desktop/music_genre_prediction/playlists_catalog.csv)). Almost all are **official YouTube Music audio-only playlists** (`RDCLAK5uy_...`) rather than Official Music Videos, so tracks start and end with music instead of 45 seconds of movie dialogue.

**Why [build_data_plan.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/build_data_plan.py) filters tracks BEFORE downloading a single MP3:**
1. **Duration filter (`90s <= duration <= 720s`, or `<= 1800s` for `indian_classical`):**
   - Drops `< 90s` YouTube Shorts, song teasers, and skits.
   - Drops `> 12 min` 1-hour jukebox compilations and full-album uploads (which previously polluted our old `ghazhal` folder with two 49-minute videos!).
   - Gives `indian_classical` up to 30 minutes because authentic sitar/vocal ragas are legitimately 10–25 minutes long.
2. **Within-genre & cross-genre deduplication:** Checks both YouTube `video_id` and cleaned song titles so the same song can never appear in two genres.
3. **Artist bleed filter:** Automatically excludes known Punjabi trap artists (`Sidhu Moose Wala`, `AP Dhillon`, `Karan Aujla`, `Shubh`, etc.) if they sneak into community `desi_hiphop` or `punjabi` playlists.
4. **Round-robin playlist balancing (`assign_balanced_statuses`):** Picks 1 track from Playlist 1, 1 from Playlist 2, 1 from Playlist 3, repeating until hitting 125 per leaf. That ensures `retro_bollywood` gets an equal blend of 50s, 60s, and 70s songs instead of 100 songs from the 1950s!

### 5.2 Safe, Resumable Downloading (`download_dataset.py`)
[download_dataset.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/download_dataset.py) downloads only `selected` rows from [data_plan.csv](file:///c:/Users/Sriva/Desktop/music_genre_prediction/data_plan.csv) into `data_raw/<parent_genre>/<sub_genre>/` using 4 parallel workers:
- **Uniform `192K` MP3 format** (`yt-dlp -x --audio-format mp3 --audio-quality 192K`) — prevents the AI from guessing genres by audio file quality.
- **Resumable:** Checks `find_existing_file(out_dir, video_id)` first; if a song already downloaded, it skips it instantly.
- **Hard 50 GB Safety Cap:** Before every download, a thread-locked check (`size_lock`) sums the exact disk size of `data_raw/` + `features/`. If it ever reaches `50.0 GB`, `stop_event.set()` halts all workers immediately. *(All 1,150 tracks + all 4 feature caches actually use under 8 GB!)*

### 5.3 Automated Quality Audit (`audit_dataset.py`)
Before any training happens, [audit_dataset.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/audit_dataset.py) decodes every single MP3 and separates problems into two clear buckets:
- **Blocking Errors (`reports/audit_errors.csv` — must be 0):**
  1. Corrupted/unreadable audio file
  2. Exact binary duplicate (identical MD5 file hash)
  3. Less than 15 seconds of actual music left after trimming silence
- **Non-Blocking Warnings (`reports/audit_warnings.csv` — informational only, never stops pipeline):**
  1. Single artist/label appearing in `> 10%` of a genre (often just record labels like `T-Series` or `Saregama Music`)
  2. Very similar song titles across different genres
  3. Tracks with `> 30%` silence
  4. Big differences in high-frequency cutoff across genres

**Our dataset audit result:** **1,150 valid tracks, 0 blocking errors.**

### 5.4 Leakage-Free 5-Fold Song-Level Splitting (`create_splits.py`)
[create_splits.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/create_splits.py) assigns every unique song to one of 5 folds (`0, 1, 2, 3, 4`) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified by `sub_genre`, and writes [data_manifest.csv](file:///c:/Users/Sriva/Desktop/music_genre_prediction/data_manifest.csv).

**Why this matters:**
- Every model we build (`MIR`, `MERT`, `Whisper`, `AudioCRNN`) reads the **exact same 5 folds** from `data_manifest.csv`, so we can compare models 100% fairly.
- Splitting happens **before** slicing songs into 10-second windows, guaranteeing **zero data leakage**.
- **Why random song-level instead of artist-grouped?** Many Indian artists sing across multiple genres (e.g., Arijit Singh in `bollywood_romantic` and `bollywood_dance`; Diljit Dosanjh in `punjabi` and `punjabi_hiphop_trap`). Grouping by artist across genres breaks genre balance across folds.

---

## 6. Step 3 — Audio Cleaning & Feature Extraction (How Computers "Hear" Music)

All audio cleaning and feature extraction lives in [extract_features.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/extract_features.py).

### 6.1 Fast Audio Loading, Silence Trimming & Volume Normalization
On Windows, `librosa.load` / `librosa.effects.trim` hung due to `soxr` / `numba` JIT compilation stalls. We replaced it with pure **`soundfile` + `scipy.signal.resample_poly` + NumPy**, which runs **10× faster** (~0.3s/song) with zero hangs:

```python
# extract_features.py (lines 77-96)
def clean_and_normalize_audio(path: Path, sample_rate: int, target_dbfs: float = -20.0) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)          # Stereo -> Mono
    if sr != sample_rate:
        g = math.gcd(sr, sample_rate)
        y = resample_poly(y, sample_rate // g, sr // g).astype(np.float32, copy=False)
    y = np.ascontiguousarray(y, dtype=np.float32)

    trimmed = trim_silence(y, top_db=30.0)                # Cut quiet intros/outros
    if len(trimmed) < sample_rate * 5:
        trimmed = y

    rms = float(np.sqrt(np.mean(trimmed * trimmed)) + 1e-8)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    normalized = trimmed * (target_rms / rms)             # Equalize loudness to -20 dBFS
    peak = float(np.max(np.abs(normalized)) + 1e-8)
    if peak > 0.99:
        normalized = normalized * (0.99 / peak)           # Prevent clipping distortion
    return np.ascontiguousarray(normalized, dtype=np.float32)
```

**Line-by-line plain-English explanation:**
1. **Stereo → Mono (`np.mean(y, axis=1)`):** Averages left and right channels into one clean mono track.
2. **Polyphase Resampling (`resample_poly`):** Converts any file's native sample rate (e.g., `48,000 Hz`) cleanly to what each model expects (`24,000 Hz` for MERT, `22,050 Hz` for MIR/CRNN, `16,000 Hz` for Whisper) with built-in anti-aliasing filtering.
3. **Silence Trimming (`trim_silence`, `top_db=30.0`):** Measures loudness (RMS energy) across short frames and drops leading/trailing parts that are more than `30 dB` quieter than the loudest moment:
   $$\text{dB}_t = 20 \log_{10}\!\left(\frac{\text{RMS}_t}{\max_\tau \text{RMS}_\tau + \epsilon}\right)$$
4. **Loudness Normalization (`-20 dBFS`):** Modern EDM/hip-hop tracks are mastered much louder than 1960s recordings. Scaling every track to the same average loudness (`-20 dBFS`) stops the AI from guessing genre by volume — and the `peak > 0.99` check ensures we never clip loud drum hits.

### 6.2 Active Window Sampling — Handling Both 2-Minute & 25-Minute Songs Cleanly
Instead of squishing a whole song into one blurry square OR zero-padding short songs, `extract_active_windows` picks **up to `K = 6` evenly spaced 10-second active clips** across the song:

```python
# extract_features.py (lines 99-131)
def extract_active_windows(signal: np.ndarray, sample_rate: int, window_seconds: float = 10.0, max_windows: int = 6):
    win_len = int(sample_rate * window_seconds)
    n = len(signal)
    if n < win_len:
        return [signal] if n >= sample_rate * 3 else []   # Never zero-pad!

    if n > sample_rate * 120:
        margin = int(n * 0.05)                            # Skip first/last 5% fade-in/out
        body = signal[margin : n - margin]
    else:
        body = signal

    starts = list(range(0, len(body) - win_len + 1, win_len)) or [0]
    candidates = [body[s : s + win_len] for s in starts]
    energies = np.array([float(np.sqrt(np.mean(w * w))) for w in candidates], dtype=np.float32)
    med_e = float(np.median(energies)) if len(energies) else 0.0
    active = [w for w, e in zip(candidates, energies) if e >= max(1e-4, 0.10 * med_e)]
    if not active:
        active = candidates

    if len(active) <= max_windows:
        return active
    indices = np.linspace(0, len(active) - 1, max_windows, dtype=int)
    return [active[i] for i in indices]
```

**Why this is such a huge upgrade:**
- **No duration shortcut:** Every window is always 10 real seconds at the exact same speed/scale.
- **No silent/dead chunks:** Any window quieter than 10% of the song's median energy is automatically thrown out.
- **Full-song coverage:** `np.linspace` spreads the 6 windows evenly from beginning to middle to end (capturing verses, choruses, and drops), whether the song is 3 minutes or 25 minutes long.

### 6.3 Classical MIR Features (`--mode mir`, 396 Features/Song)
For each 10s window, `compute_mir_features` measures traditional sound-engineering properties and summarizes them across the song (`mean` and `std`):
- **MFCCs (20 + $\Delta$ + $\Delta^2$):** Captures the overall "tone color" (timbre) of voices and instruments using the human-hearing Mel scale ($m = 2595 \log_{10}(1 + f/700)$) + DCT compression.
- **Spectral Centroid, Bandwidth, Rolloff (85%/95%), Flatness & Contrast:** Measures how bright, noisy, sharp, or hollow a track sounds (e.g., warm analog 1960s strings vs. crisp modern EDM synths).
- **HPSS (Harmonic vs. Percussive Separation — Fitzgerald 2010):**
  - In a spectrogram, sustained notes (flute, sitar, singing) look like **horizontal stripes** → extracted with a horizontal median filter (`median_filter(mag_T, size=(1, 17))`).
  - Drum hits (dhol, tabla, kick, snare) look like **vertical spikes** → extracted with a vertical median filter (`median_filter(mag_T, size=(17, 1))`).
  - Comparing harmonic vs. percussive energy cleanly separates melodic classical/ghazals from beat-driven hip-hop/EDM/bhangra!
- **12-Bin Chroma:** Measures which of the 12 musical notes (C, C#, D, ..., B) are active — captures chords and raga scales.
- **Onset Strength & Tempo (BPM):** Measures rhythmic punchiness and estimates song tempo via autocorrelation.
- **5 Frequency-Band Energy Ratios:** Sub-bass (`20–80 Hz`), Bass (`80–250 Hz`), Mid (`250–2000 Hz`), High-Mid (`2–6 kHz`), Brilliance (`6–11 kHz`).

---

## 7. Step 4 — Model Track A: MERT + Whisper + MIR (Our Best Model)

### The Core Idea (Simple Analogy)
Imagine trying to teach a brand-new student to recognize 10 complex Indian & global music genres using only ~100 examples per genre — they'll get confused and memorize random details.

Now imagine instead you hire **two already-trained world-class experts**:
1. **Expert 1 — `MERT-v1-95M` (The Musicologist):** Already listened to **160,000+ hours of music**. It understands instruments (sitar vs. guitar vs. synth), harmony, rhythm, production era, and groove.
2. **Expert 2 — `Whisper-base` Encoder (The Linguist / Vocal Expert):** Already listened to **680,000 hours of human speech across 99 languages** (including Hindi, Punjabi, Urdu, and English). It understands vocal cadence, singing vs. rapping, and subtle language phonetics.

You play every song once to both experts, write down their numerical notes (**embeddings**) to disk (`features/mert_cache/` and `features/whisper_cache/`), and then train a **small, fast neural network (MLP)** to combine their notes and predict the exact genre!

### 7.1 How `MERT-v1-95M` Extracts Music Embeddings (`extract_features.py`)
`MERT-v1-95M` has a 7-layer 1D Audio CNN followed by **12 Transformer layers** (`768` numbers wide).
- **Important engineering trick:** Different layers of MERT focus on different musical cues — **middle layers (4–8)** focus on instruments/timbre, while **upper layers (9–12)** focus on overall genre/style.
- Because newer `transformers v5` returns `outputs.hidden_states = None` for MERT's custom model file, we attach lightweight **PyTorch forward hooks** directly onto `model.encoder.layers` ([extract_features.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/extract_features.py#L421-L435)):

```python
# extract_features.py (lines 421-435)
encoder_layers = getattr(getattr(model, "encoder", None), "layers", None)
if encoder_layers is not None:
    for layer in encoder_layers:
        def _make_hook():
            def _hook(_mod, _inp, out):
                tensor = out[0] if isinstance(out, tuple) else out
                if tensor.ndim == 3:
                    vec = tensor.squeeze(0).mean(dim=0) if tensor.shape[0] == 1 else tensor.squeeze(1).mean(dim=0)
                    hook_layer_means.append(vec.detach().cpu().numpy().astype(np.float32))
            return _hook
        hook_handles.append(layer.register_forward_hook(_make_hook()))
```

- For each song, we combine the top-4 layers' **mean** (`768`) + **standard deviation** across the 6 windows (`768`) + middle layers 4–8 **mean** (`768`) → a rich **`2,304`-number music fingerprint**!

### 7.2 How `Whisper` Extracts Vocal Embeddings Without Slow Transcription
Whisper normally has two halves: an **Encoder** (turns audio into phonetic features) and a **Decoder** (types out text words one by one).
- We **throw away the text Decoder** (`encoder = full_model.get_encoder()` in [extract_features.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/extract_features.py#L507)). Why?
  1. It runs **5–10× faster on CPU**.
  2. It never hallucinates fake lyrics during instrumental solos.
  3. It keeps all of Whisper's rich **vocal/language/accent awareness**!
- **Crucial Bug Prevention (Valid-Frame Slicing):** Whisper always pads audio up to 30 seconds (`1,500` time frames at `20 ms` each). If a clip is 20 seconds, the last 10 seconds are fake padding. So we slice strictly to the real audio frames before pooling:
  ```python
  # extract_features.py (lines 532-535)
  valid_frames = max(1, min(enc_out.shape[0], int((len(w) / sr) / 0.02)))
  valid_hs = enc_out[:valid_frames]
  emb = torch.cat([valid_hs.mean(dim=0), valid_hs.std(dim=0)], dim=0)
  ```
  This gives a clean **`1,024`-number vocal/language fingerprint** per song!

### 7.3 Fair Modality Balancing (`modeling.py` — `ModalityBlockPreprocessor`)
MERT has `2,304` numbers, Whisper has `1,024` numbers, and MIR has `396` numbers. If you just glue them together raw, MERT's sheer size can drown out Whisper or MIR.

In [modeling.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/modeling.py#L16-L41), `ModalityBlockPreprocessor` solves this cleanly **strictly inside each training fold** (so test fold stats never leak!):

```python
# modeling.py (lines 31-41)
def transform(self, blocks: dict[str, np.ndarray], indices: np.ndarray | None = None) -> np.ndarray:
    parts: list[np.ndarray] = []
    for name in self.modalities:
        arr = blocks[name] if indices is None else blocks[name][indices]
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        scaled = self.scalers[name].transform(arr).astype(np.float32)
        norms = np.linalg.norm(scaled, axis=1, keepdims=True) + 1e-8
        parts.append(scaled / norms)               # Give every modality equal L2 length = 1.0!
    return np.concatenate(parts, axis=1).astype(np.float32)
```

### 7.4 Training the Downstream Classifiers (`train_hierarchical.py`)
Why does `train_hierarchical.py` finish in ~12 minutes while `extract_features.py` took ~3.3 hours?
- All heavy deep learning (running 115 million frozen weights of MERT + Whisper over audio) **already happened once** and was saved to `features/`.
- `train_hierarchical.py` trains lightweight downstream classifiers directly on those cached `(1150, D)` tables in RAM!
- For **every task** (Level 1 + all 4 Level-2 specialists), it automatically benchmarks **5 feature combinations** (`mir_only`, `mert_only`, `whisper_only`, `mert_whisper`, `mert_whisper_mir`) across **4 classifier families**:
  1. **Logistic Regression** (with automatic inner 3-fold regularization tuning)
  2. **RBF-SVM** (smooth curved decision boundaries — won our `indian_traditional` specialist!)
  3. **LightGBM** (gradient-boosted decision trees)
  4. **Regularized PyTorch MLP (`TorchMLPClassifier` in [modeling.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/modeling.py#L44-L141)):**
     - `Input → 256 (LayerNorm + GELU + Dropout 40%) → 128 (LayerNorm + GELU + Dropout 30%) → Classes`
     - Uses **class-weighted Cross-Entropy with Label Smoothing (`0.08`)** (so classes with slightly fewer songs like `ghazal` (81) get fair weight and the network avoids overconfident guessing), plus **AdamW** and **CosineAnnealingLR**.
- Finally, it picks the **best `(feature_set, classifier)` independently for Level 1 and for each Level-2 specialist**, refits them on all 1,150 songs, and saves the production bundle to `checkpoints/hierarchical_model.joblib`!

---

## 8. Step 5 — Model Track B: Audio CRNN (Our Trained-from-Scratch Deep CNN)

While Track A (MERT + Whisper) gives the highest accuracy, we also built a **real, audio-native Deep CNN/CRNN trained completely from scratch** ([crnn_model.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/crnn_model.py) + [train_crnn.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/train_crnn.py)) that fixes every single flaw of our old ResNet-18 CNN.

### 8.1 How `AudioCRNN` Works (Step by Step)

```mermaid
flowchart LR
    A["3-Channel Float32 Log-Mel\nFull + Harmonic + Percussive\n[B, 3, 128, T]"] --> B["+ Frequency CoordConv\nAdds pitch map [-1..+1]\n[B, 4, 128, T]"]
    B --> C["4x Conv2D Blocks\n1.74M params total\nShrinks Freq, Keeps Time"]
    C --> D["2-Layer BiGRU\nListens forward & backward\nacross the 8-10s clip"]
    D --> E["Gated Attention Pool\n+ Std Pool\nFocuses on best moments"]
    E --> F1["Level-1 Head\n(6 Macro-Genres)"]
    E --> F2["Leaf Head\n(10 Leaf Genres)"]
```

**Five smart design choices inside [crnn_model.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/crnn_model.py):**
1. **3 Meaningful Audio Channels (not fake RGB PNGs):** Instead of saving an 8-bit grayscale PNG and copying it 3 times, `extract_features.py --mode mel` saves native **float16 3-channel Log-Mel spectrograms**: `[Full Log-Mel, Harmonic Log-Mel, Percussive Log-Mel]`.
2. **Frequency CoordConv (`_append_freq_coords`, lines 109–114):**
   - A normal photo CNN treats the top and bottom of an image identically (a cat at the top is still a cat). In music, **top vs. bottom is pitch** (bottom = 60 Hz kick drum, middle = vocals, top = hi-hats)!
   - Adding a 4th channel going smoothly from `-1.0` (bass) to `+1.0` (treble) tells every single conv filter *exactly which frequency band it is looking at*:
   ```python
   # crnn_model.py (lines 109-114)
   def _append_freq_coords(self, x: torch.Tensor) -> torch.Tensor:
       b, _, f, t = x.shape
       coords = torch.linspace(-1.0, 1.0, steps=f, device=x.device, dtype=x.dtype)
       coords = coords.view(1, 1, f, 1).expand(b, 1, f, t)
       return torch.cat([x, coords], dim=1)
   ```
3. **Compact Size (`1,736,337` parameters vs. ResNet-18's `11.2M`):** 6.5× fewer parameters means far less overfitting on ~1,150 songs AND a tiny ~7 MB checkpoint that needs zero external HuggingFace weights!
4. **BiGRU + Gated Attention Pooling (`lines 49–58, 87–96`):**
   - After the 2D CNN extracts local textures, a **Bidirectional GRU** reads the timeline forward and backward to hear rhythm and phrasing.
   - **Gated Attention Pooling** assigns a learned importance weight $a_t$ to every moment in time ($z = \sum_t a_t h_t$), automatically ignoring quiet transitions and zooming in on chorus/drums/vocals!
5. **Dual Multi-Task Heads (`lines 106–107`):** Predicts both Level-1 (6) and Leaf (10) genres simultaneously using combined loss $\mathcal{L} = 0.4\,\mathcal{L}_{\text{L1}} + 0.6\,\mathcal{L}_{\text{leaf}}$.

### 8.2 Audio Data Augmentations (`train_crnn.py`)
To make 1,150 songs feel like tens of thousands of distinct training examples, [train_crnn.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/train_crnn.py#L57-L91) applies **5 audio augmentations on-the-fly** during training only:
1. **Random 8-second crop** from inside a random 10-second window on every epoch.
2. **SpecAugment (Frequency & Time Masking):** Randomly blanks out horizontal frequency stripes and vertical time stripes so the CNN can't rely on one single instrument or beat.
3. **Mixup ($\lambda \sim \text{Beta}(0.4, 0.4)$):** Blends two songs together (e.g., 70% EDM + 30% Hip-Hop) and asks the model to predict `[0.70 EDM, 0.30 Hip-Hop]` — dramatically reduces overfitting!
4. **Random High-Frequency Rolloff (25% chance):** Softly dims the top frequencies so the CNN is forced to learn music instead of memorizing vintage/MP3 bandwidth cutoffs.
5. **Song-Level Soft Voting Validation (`evaluate_songs`):** Every epoch scores **all 6 windows** of each validation song and averages their predicted probabilities to measure true song-level accuracy.

---

## 9. Step 6 — Prediction & The Web App (`predict.py` & `app.py`)

### Smart Inference (`predict.py` & `predict_crnn.py`)
When you pass a brand-new unseen song into [predict.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/predict.py):
1. **Automatic Modality Detection (`lines 68–72`):** Inspects the saved `checkpoints/hierarchical_model.joblib` bundle to see which modalities (`mert`, `whisper`, `mir`) are actually needed across Level 1 and Level 2 — and loads **only those**.
2. **Pickle Compatibility Shim (`_load_bundle_compat`, lines 31–44):** Ensures saved checkpoints load smoothly regardless of which script originally trained them.
3. **Identical Preprocessing:** Imports `clean_and_normalize_audio` and `extract_active_windows` directly from `extract_features.py` so inference audio cleaning is **100% identical** to training (zero train/test skew!).
4. **Cascaded Prediction (`lines 256–275`):**
   ```python
   # predict.py (lines 259-271)
   for parent, p_prob in l1_probs.items():
       children = self.hierarchy[parent]
       if len(children) == 1:
           leaf_probs[children[0]] = p_prob
       else:
           sp = self.bundle["level2"][parent]
           X_sp = sp["preprocessor"].transform(blocks)
           sp_probs_arr = sp["model"].predict_proba(X_sp)[0]
           for j, child in enumerate(sp["classes"]):
               leaf_probs[child] = p_prob * float(sp_probs_arr[j])
   ```
5. **Interactive Streamlit Web App ([app.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/app.py)):**
   - Uses `@st.cache_resource` so MERT & Whisper load into RAM **once** (predictions take only ~10–12 seconds per song on CPU after initial load).
   - Lets you upload any audio file, listen to it right in the browser, **switch between MERT+Whisper and Audio CRNN** in the sidebar, and inspect probability charts across **Level 1 (6 Macro)**, **Level 2 (Nested Specialist)**, and **All 10 Leaf Genres**.

---

## 10. Real Results: Proof That the System Works (1,150 Songs, 10 Genres)

These are the **real, leakage-free 5-fold song-level out-of-fold results** from your latest 1,150-song 10-class run ([model_card.json](file:///c:/Users/Sriva/Desktop/music_genre_prediction/checkpoints/model_card.json) and [cv_benchmark_results.csv](file:///c:/Users/Sriva/Desktop/music_genre_prediction/reports/cv_benchmark_results.csv)):

### 10.1 Shortcut Sanity Check (Proving the Model Is NOT Cheating)
Before trusting any score, we trained dummy models using *only* song duration or *only* high-frequency bandwidth:
- **Duration-only dummy model:** `22.78%` accuracy (`19.95%` Macro-F1)
- **95% Bandwidth-only dummy model:** `24.17%` accuracy (`21.30%` Macro-F1)
- **Our real hierarchical model:** **`94.35%` Level-1 / `88.70%` 10-Class Leaf** — proving the model is genuinely listening to music and vocals, not exploiting file-length or bitrate shortcuts!

### 10.2 Full 5-Fold Cross-Validation Leaderboard (1,150 Songs, 10 Leaf Genres)

| Task | `mir_only` (Best) | `whisper_only` (Best) | `mert_only` (Best) | **Winning Model** | **Winning Acc** | **Winning Macro-F1** |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **Level 1 (6 Strict Macro)** | 86.96% F1 | 91.62% F1 | 93.05% F1 | **`mert_whisper + mlp`** | **94.35%** (±0.61%) | **94.85%** (±0.73%) |
| **L2: `indian_traditional`**<br>(`indian_classical` vs. `ghazal`) | 86.88% F1 | 93.87% F1 | 92.35% F1 | **`mert_whisper_mir + svm_rbf`** | **95.15%** (±3.09%) | **94.87%** (±3.29%) |
| **L2: `hiphop`**<br>(`desi_hiphop` vs. `punjabi_hiphop_trap`) | 80.49% F1 | 91.56% F1 | 92.53% F1 | **`mert_whisper + mlp`** | **93.75%** (±3.21%) | **93.55%** (±3.38%) |
| **L2: `desi_dance`** *(NEW!)*<br>(`punjabi` vs. `bollywood_dance`) | 80.25% F1 | 87.39% F1 | 88.23% F1 | **`mert_whisper_mir + mlp`** | **90.34%** (±3.49%) | **90.33%** (±3.48%) |
| **L2: `modern_melodic`**<br>(`acoustic_indie` vs. `bollywood_romantic`) | 77.51% F1 | 84.32% F1 | 85.54% F1 | **`mert_whisper_mir + mlp`** | **88.76%** (±2.38%) | **88.75%** (±2.36%) |
| **End-to-End 10-Class Leaf** | — | — | — | **Cascaded Hierarchical Bundle** | **88.70%** | **88.52%** |

### 10.3 What the Numbers Teach Us
1. **Combining Modalities Beats Every Single Encoder Alone:**
   - Look at `indian_traditional` (`indian_classical` vs. `ghazal`): `mert_only` gets `92.35%`, `whisper_only` gets `93.87%` (because Ghazals feature poetic Urdu singing!), and fusing all three (`mert_whisper_mir + svm_rbf`) jumps to **`95.15%`**!
   - Look at the brand-new **`desi_dance` (`punjabi` vs. `bollywood_dance`)**: `mir_only` (`80.3%`) → `whisper_only` (`87.4%`) → `mert_only` (`88.2%`) → **`mert_whisper_mir + mlp` (`90.34%`)**!
   - Look at **`modern_melodic` (`acoustic_indie` vs. `bollywood_romantic`)**: `mir_only` (`77.5%`) → `mert_only` (`85.5%`) → **`mert_whisper_mir + mlp` (`88.76%`)** — adding MIR's timbral/spectral-contrast features alongside MERT + Whisper boosted separating unplugged indie guitars from lush Bollywood orchestration!
2. **Notice Why Per-Parent Model Selection Paid Off:** Instead of forcing one rigid feature set everywhere, `train_hierarchical.py` let each Level-2 specialist pick its own optimal blend (3 specialists automatically chose full 3-way `mert_whisper_mir` fusion, while Level-1 & `hiphop` chose `mert_whisper`), and `predict.py` seamlessly executes that exact combination at inference time.
3. **Error Analysis Insight (`reports/top_misclassifications.csv`):** Many of the remaining "errors" are genuine boundary/crossover tracks (e.g., an electronic track inside an indie playlist, an unplugged Bollywood acoustic track like *Nazm Nazm* sounding like `acoustic_indie`, or a Hindi+Punjabi collaboration like *DIVINE & Karan Aujla – Hisaab*).

---

## 11. Why Does This Matter in the Real World? (Market Relevance)

Music Information Retrieval (MIR) — teaching computers to understand audio automatically — powers core infrastructure across the global streaming, media, and creator economy:

1. **Solving the "Cold-Start" Problem for Streaming Apps (Spotify, YouTube Music, JioSaavn, Gaana, Wynk, Apple Music):**
   - Over **100,000 new tracks are uploaded every single day**. Recommendation engines like *"users who played X also played Y"* fail completely on brand-new songs with zero plays.
   - Content-based audio models like ours listen to the raw audio on Day 0 and immediately route a new song into the right radio station, workout mix, or regional playlist.
2. **Huge Gap in Non-Western / South Asian Audio AI:**
   - Almost all public MIR datasets (like GTZAN or FMA) and off-the-shelf Western audio taggers know Western rock, jazz, and country — they have **zero understanding** of Hindustani/Carnatic ragas, Ghazals, Golden-Era Bollywood, Desi Hip-Hop, or Punjabi Bhangra vs. Punjabi Trap.
   - India is one of the fastest-growing streaming markets in the world, and Indian music is deeply **multilingual**. Combining a music model (**MERT**) with a multilingual vocal model (**Whisper**) directly solves regional/bilingual music classification that Western-only tools fail on.
3. **Sync Licensing, Film, Advertising & Archival Catalog Tagging:**
   - Music libraries and legacy record labels (T-Series, Saregama, Tips, Sony Music India, Epidemic Sound, Hoopr) hold tens of thousands of poorly tagged songs. Automatically tagging tracks by broad energy/family (`desi_dance`, `modern_melodic`) and specific style (`retro_bollywood`, `ghazal`) turns raw audio archives into searchable revenue-generating catalogs for ads, reels, and movies.
4. **Short-Form Video, Retail & Radio Automation:**
   - Platforms like Instagram Reels and YouTube Shorts match audio clips to video trends; cafés, gyms, and retail chains automate background music moods (`acoustic_indie` for cafés, `edm` / `desi_dance` for gyms) without hiring manual curators for every track.
5. **Affordable, CPU-Friendly Deployment:**
   - Because inference uses frozen compact encoders (`MERT-v1-95M` + `Whisper-base` encoder-only) or the tiny 7 MB `AudioCRNN`, the entire system runs on standard CPUs without expensive 24/7 cloud GPUs.

---

## 12. Common Questions & Design Decisions (Interview / Viva Q&A)

**Q1. Why didn't we just train a ResNet-18 CNN on spectrogram images?**
Because ResNet-18 was designed for photographs (dogs, cars), assumes shifting a pattern vertically doesn't change its meaning (false for musical pitch!), has 11.2M parameters that quickly overfit ~1,150 songs, and previously got only 36–42% on overlapping genres. Moving to audio-pretrained foundation models (`MERT + Whisper`) jumped Level-1 accuracy to **94.35%**, and when we did build a CNN (`AudioCRNN`), we engineered it specifically for audio (3-ch HPSS float32 Log-Mel + Frequency CoordConv + BiGRU + Attention + SpecAugment + Mixup).

**Q2. Why was `train_hierarchical.py` so fast (~12 minutes) if deep learning usually takes hours?**
The heavy deep learning (~115 million frozen parameters of MERT + Whisper processing raw audio) already ran once during `extract_features.py` (~3.3 hours) and saved compact song fingerprints to `features/`. Training the small downstream MLPs (~885K params each) on those cached numbers only takes ~2 seconds per fold!

**Q3. Why not fine-tune MERT's 95 million weights directly on our 1,150 songs?**
With ~100 songs per class, updating 95M parameters would quickly memorize the specific training tracks (catastrophic overfitting) and take days on a local CPU. Freezing MERT + Whisper and training regularized heads gave **94.85% Level-1 Macro-F1** with super tight fold-to-fold stability (`±0.73%`).

**Q4. Why use Whisper if we aren't converting songs to text lyrics?**
Whisper's encoder already understands vocal timbre, singing vs. rapping prosody, and phonetics across 99 languages (Hindi, Punjabi, Urdu, English). Using *only* the encoder skips slow, error-prone lyric transcription while giving huge boosts on bilingual/vocal genre pairs (`desi_hiphop` vs. `punjabi_hiphop_trap`, `indian_classical` vs. `ghazal`, `punjabi` vs. `bollywood_dance`).

**Q5. Why didn't we use 1 full-song spectrogram image per song?**
Squishing a 4-to-20-minute song into a `224×224` image blurs 1–5 seconds of audio into every single pixel column (destroying beats and melodies) and leaks song duration as a shortcut. Sampling **6 active 10-second windows** at native time resolution captures full-song context across any song length with zero blurring and zero duration leakage.

**Q6. What happens if someone uploads a genre the model has never seen (e.g., Heavy Metal or Western Jazz)?**
Because softmax probabilities always add up to 100%, the model will pick the closest genre among its 10 trained buckets (just like *"Balma"* landed in `punjabi` before we added `bollywood_dance`). To handle completely unknown genres in production, the standard upgrade is **Out-of-Distribution (OOD) detection**: measuring how far a song's `MERT + Whisper` fingerprint sits from the nearest training genre centroid (cosine/Mahalanobis distance) and returning `"Unknown / Outside Trained Genres"` if it exceeds a calibrated threshold.

**Q7. How could this system be scaled to 100,000+ songs in production?**
1. **Multi-label tagging** (`BCEWithLogitsLoss` with sigmoid outputs) so crossover songs can carry multiple tags simultaneously (e.g., `bollywood_dance` + `edm`).
2. **ONNX Runtime + INT8 Quantization** to accelerate CPU inference of MERT + Whisper by 2–3×.
3. **Attention Pooling over MERT Windows:** Replace fixed `mean + std` pooling over the 6 cached `[6, 768]` MERT window embeddings (already saved in `features/mert_cache/`) with a trainable attention layer so the model automatically weights chorus/vocal sections higher than intros.

---

### Quick File Reference

| Script / File | Role |
| :--- | :--- |
| [config.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/config.py) | Central genre tree (6 macro → 10 leaf), paths, model names, 50 GB cap |
| [build_data_plan.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/build_data_plan.py) | Curates YouTube Music playlists, filters durations/dupes → `data_plan.csv` |
| [download_dataset.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/download_dataset.py) | Resumable 4-worker uniform `192K` MP3 downloader (50 GB cap) |
| [audit_dataset.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/audit_dataset.py) | Checks corrupt files, MD5 dupes, silence, artist/bandwidth warnings |
| [create_splits.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/create_splits.py) | Creates leakage-free 5-fold song-level splits → `data_manifest.csv` |
| [extract_features.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/extract_features.py) | Silence trim, `-20 dBFS` norm, active 10s windows + MIR/Whisper/MERT/Mel caches |
| [modeling.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/modeling.py) | Shared `ModalityBlockPreprocessor` & `TorchMLPClassifier` |
| [train_hierarchical.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/train_hierarchical.py) | 5-fold CV benchmark + Level-1/Level-2 refitting → `checkpoints/hierarchical_model.joblib` |
| [crnn_model.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/crnn_model.py) | `AudioCRNN` architecture (2D CNN + Freq CoordConv + BiGRU + Attention) |
| [train_crnn.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/train_crnn.py) | End-to-end Audio CRNN training with SpecAugment, Mixup & song-level validation |
| [predict.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/predict.py) | CLI predictor for single songs or folders using MERT + Whisper + MIR bundle |
| [predict_crnn.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/predict_crnn.py) | CLI predictor using a trained `AudioCRNN` checkpoint |
| [app.py](file:///c:/Users/Sriva/Desktop/music_genre_prediction/app.py) | Interactive Streamlit web UI (switch between MERT+Whisper and Audio CRNN) |

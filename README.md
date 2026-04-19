# 🎙️ LangDetect — Speaker Diarization & Language Detection

A Python pipeline that takes a multi-speaker audio file, separates it by speaker using **pyannote**, and identifies the **language** each speaker is speaking using **OpenAI Whisper**. Results are saved as a structured JSON file alongside the segmented audio clips.

---

## ✨ Features

- **Speaker diarization** — Splits audio into per-speaker segments using `pyannote/speaker-diarization-3.1`
- **Language detection** — Identifies the language spoken by each speaker using Whisper
- **Per-speaker audio export** — Saves individual chunks and a merged WAV per speaker
- **Timestamped output directories** — Each run produces a uniquely named `speaker_segments_run_<timestamp>/` folder
- **JSON results** — Outputs `languages.json` with language code, name, and confidence per speaker

---

## 🏗️ How It Works

```
input.wav
    │
    ▼
[Step 1] pyannote Speaker Diarization
    │   → segments audio by speaker turn
    │   → saves chunk_XX_SPEAKER_YY.wav per turn
    │
    ▼
[Step 2] Merge per-speaker audio
    │   → concatenates all chunks per speaker
    │   → saves merged_SPEAKER_YY.wav
    │
    ▼
[Step 3] Whisper Language Detection
    │   → runs on each merged speaker file
    │   → returns language code + confidence
    │
    ▼
languages.json
{
  "SPEAKER_00": { "language_code": "hi", "language_name": "hindi", "confidence": 0.98 },
  "SPEAKER_01": { "language_code": "en", "language_name": "english", "confidence": 0.91 }
}
```

---

## 🛠️ Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.9+ |
| pip | Latest |
| ffmpeg | Any recent (required by pydub and Whisper) |

**HuggingFace account required** — you must:
1. Get a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Accept the model terms at [huggingface.co/pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/langdetect.git
cd langdetect
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Install ffmpeg if not already present:

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your HuggingFace token and the path to your input audio:

```env
HUGGINGFACE_TOKEN=your_huggingface_token_here
AUDIO_FILE=input.wav
```

### 5. Place your audio file

Put your WAV file in the project root and make sure `AUDIO_FILE` in `.env` matches the filename:

```bash
# Example — rename your file
cp /path/to/your/recording.wav input.wav
```

> **Note:** The input must be a `.wav` file. Convert with ffmpeg if needed:
> ```bash
> ffmpeg -i recording.mp3 input.wav
> ```

### 6. Run the pipeline

```bash
python langDetect.py
```

---

## 📁 Output Structure

Each run creates a timestamped folder:

```
speaker_segments_run_2025-06-23_14-30-00/
├── chunk_00_SPEAKER_00.wav   # Individual speaker turn
├── chunk_01_SPEAKER_01.wav
├── chunk_02_SPEAKER_00.wav
├── ...
├── merged_SPEAKER_00.wav     # All turns for SPEAKER_00 concatenated
├── merged_SPEAKER_01.wav     # All turns for SPEAKER_01 concatenated
└── languages.json            # Language detection results
```

`languages.json` example:

```json
{
  "SPEAKER_00": {
    "language_code": "hi",
    "language_name": "hindi",
    "confidence": 0.9812
  },
  "SPEAKER_01": {
    "language_code": "te",
    "language_name": "telugu",
    "confidence": 0.8734
  }
}
```

---

## ⚙️ Configuration

All configuration is via environment variables (`.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `HUGGINGFACE_TOKEN` | *(required)* | HuggingFace access token |
| `AUDIO_FILE` | `input.wav` | Path to the input WAV file |
| `WHISPER_MODEL` | `base` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-3.1` | Pyannote model from HuggingFace |

Larger Whisper models improve language detection accuracy at the cost of speed. For most use cases, `base` or `small` is sufficient.

---

## 📝 Notes

- Generated output directories (`speaker_segments_run_*/`) and all `.wav` files are excluded from version control via `.gitignore`. Only commit source code.
- The diarization model requires a GPU for reasonable speed on long recordings. CPU inference is supported but slow.
- Whisper language detection works best on at least a few seconds of speech per speaker.
import os
import datetime
import json
from collections import defaultdict
from pydub import AudioSegment
from pyannote.audio import Pipeline
import whisper
from dotenv import load_dotenv

load_dotenv()

# ======= STEP 1: SETUP =======
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
AUDIO_FILE = os.getenv("AUDIO_FILE", "input.wav")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")

if not HUGGINGFACE_TOKEN:
    raise EnvironmentError("HUGGINGFACE_TOKEN is not set. Please configure your .env file.")

if not os.path.exists(AUDIO_FILE):
    raise FileNotFoundError(f"Audio file not found: {AUDIO_FILE}. Set AUDIO_FILE in .env or place your WAV file at this path.")

timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
OUTPUT_DIR = f"speaker_segments_run_{timestamp}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ======= STEP 2: DIARIZATION =======
print("[INFO] Loading diarization pipeline...")
diarization_pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=HUGGINGFACE_TOKEN)

print(f"[INFO] Running diarization on: {AUDIO_FILE}")
diarization = diarization_pipeline(AUDIO_FILE)

audio = AudioSegment.from_wav(AUDIO_FILE)
chunk_paths = defaultdict(list)

for i, (turn, _, speaker) in enumerate(diarization.itertracks(yield_label=True)):
    segment = audio[int(turn.start * 1000): int(turn.end * 1000)]
    filename = f"chunk_{i:02d}_{speaker}.wav"
    path = os.path.join(OUTPUT_DIR, filename)
    segment.export(path, format="wav")
    chunk_paths[speaker].append(path)
    print(f"  ↳ Saved: {path}")

# ======= STEP 3: MERGE SPEAKER AUDIO =======
merged_paths = {}
print("[INFO] Merging speaker-wise segments...")

for speaker, paths in chunk_paths.items():
    merged = AudioSegment.empty()
    for p in paths:
        merged += AudioSegment.from_wav(p)
    merged_path = os.path.join(OUTPUT_DIR, f"merged_{speaker}.wav")
    merged.export(merged_path, format="wav")
    merged_paths[speaker] = merged_path
    print(f"  ↳ Merged: {merged_path}")

# ======= STEP 4: LANGUAGE DETECTION (WHISPER) =======
print(f"[INFO] Loading Whisper model: {WHISPER_MODEL}")
model = whisper.load_model(WHISPER_MODEL)

LANG_CODE_TO_NAME = whisper.tokenizer.LANGUAGES
LANG_RESULTS = {}

print("[INFO] Detecting language for each speaker...")
for speaker, path in merged_paths.items():
    audio_arr = whisper.load_audio(path)
    audio_arr = whisper.pad_or_trim(audio_arr)
    mel = whisper.log_mel_spectrogram(audio_arr).to(model.device)
    _, probs = model.detect_language(mel)
    lang_code = max(probs, key=probs.get)
    lang_name = LANG_CODE_TO_NAME.get(lang_code, lang_code)

    LANG_RESULTS[speaker] = {
        "language_code": lang_code,
        "language_name": lang_name,
        "confidence": round(probs[lang_code], 4)
    }
    print(f"  ↳ {speaker}: {lang_name} ({lang_code}) — confidence: {round(probs[lang_code], 4)}")

# ======= STEP 5: SAVE OUTPUT =======
output_json = os.path.join(OUTPUT_DIR, "languages.json")
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(LANG_RESULTS, f, indent=2, ensure_ascii=False)

print(f"\n✅ Done. Language results saved to: {output_json}")
print(f"📂 All speaker segments saved in: {OUTPUT_DIR}/")

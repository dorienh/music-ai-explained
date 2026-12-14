"""How much of the sung text can a speech recogniser recover? A rough intelligibility check.

For each distinct clip in ~/ace-music/clips/ (repeats of one setting are byte-identical, so each is
scored once):
  1. HTDemucs separates the vocal from the accompaniment.
  2. Whisper medium (faster-whisper, CPU, int8) transcribes the vocal, with greedy
     decoding (temperature 0, so the same audio always gives the same text), without
     feeding the previous chunk's text back in, and with voice-activity detection.
     Without these, Whisper invents a phrase over instrumental passages and repeats it.
  3. Word error rate against the lyrics: substitutions, deletions and insertions divided
     by the number of lyric words. Lower is better. A 90-second clip reaches only part of
     the lyrics, so the reference is the lyric prefix that best matches the transcript.

    python lyric_check.py
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from faster_whisper import WhisperModel
import librosa

from experiments import CLIPS, LYRICS

HERE = Path(__file__).parent


def words(text):
    text = re.sub(r"\[.*?\]", " ", text)            # drop section tags
    return re.findall(r"[a-z']+", text.lower())


def edit_distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def best_prefix_wer(ref, hyp):
    best = (1.0, len(ref))
    for n in range(max(1, len(hyp) // 2), len(ref) + 1):
        wer = edit_distance(ref[:n], hyp) / n
        if wer < best[0]:
            best = (wer, n)
    return best


if __name__ == "__main__":
    separator = get_model("htdemucs").eval()
    asr = WhisperModel("medium", device="cpu", compute_type="int8")
    ref = words(LYRICS)
    by_hash, results = {}, {}
    for wav in sorted(CLIPS.glob("*.wav")):
        digest = hashlib.md5(wav.read_bytes()).hexdigest()
        if digest not in by_hash:
            audio, sr = sf.read(wav, dtype="float32", always_2d=True)          # (samples, 2) at 48 kHz
            x = librosa.resample(audio.T, orig_sr=sr, target_sr=separator.samplerate)
            with torch.no_grad():
                stems = apply_model(separator, torch.tensor(x)[None], device="cpu", progress=False)[0]
            vocal = stems[separator.sources.index("vocals")].mean(0).numpy()
            vocal16 = librosa.resample(vocal, orig_sr=separator.samplerate, target_sr=16000).astype(np.float32)
            segments, _ = asr.transcribe(vocal16, language="en", beam_size=5, temperature=0.0,
                                         condition_on_previous_text=False, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments)
            wer, n = best_prefix_wer(ref, words(text))
            by_hash[digest] = dict(transcript=text, wer=wer, reference_words=n)
        results[wav.stem] = dict(md5=digest, **by_hash[digest])
        r = results[wav.stem]
        print(f"{wav.stem:16s} WER {r['wer']:.2f} over {r['reference_words']} lyric words | {r['transcript'][:80]}", flush=True)
    (HERE / "lyric_check.json").write_text(json.dumps(results, indent=1))

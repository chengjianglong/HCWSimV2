"""Speak the demo video's voice-over (scripts/demo_narration.json) with Kokoro TTS, one WAV per segment.

    tools/tts_venv/bin/python scripts/make_narration.py [--out renders/demo4k/narration]

Needs a separate environment (Kokoro pins its own torch / spaCy):
    uv venv --python 3.10 tools/tts_venv
    VIRTUAL_ENV=tools/tts_venv uv pip install "kokoro>=0.9" soundfile "misaki[en]" en_core_web_sm@<spaCy model wheel>
The Kokoro-82M weights (Apache-2.0) download from Hugging Face on first use. Writes <id>.wav (24 kHz mono) and
durations.json ({id: seconds}); scripts/make_demo_video.py --narration reads both.
"""
import argparse
import json
import os

import numpy as np
import soundfile as sf
from kokoro import KPipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 24000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=os.path.join(ROOT, "scripts", "demo_narration.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "renders", "demo4k", "narration"))
    a = ap.parse_args()
    cfg = json.load(open(a.script))
    os.makedirs(a.out, exist_ok=True)
    tts = KPipeline(lang_code="a")
    durations = {}
    for key, text in cfg["lines"].items():
        parts = [r.audio.numpy() for r in tts(text, voice=cfg["voice"], speed=cfg.get("speed", 1.0))]
        gap = np.zeros(int(0.25 * SR), np.float32)  # a breath between the pipeline's sentence chunks
        audio = np.concatenate([x for p in parts for x in (p, gap)][:-1])
        audio = audio / max(np.abs(audio).max(), 1e-6) * 0.89  # peak -1 dBFS
        sf.write(os.path.join(a.out, key + ".wav"), audio, SR)
        durations[key] = round(len(audio) / SR, 2)
        print(f"[narration] {key:10s} {durations[key]:5.1f} s")
    json.dump(durations, open(os.path.join(a.out, "durations.json"), "w"), indent=1)
    print(f"[narration] {sum(durations.values()):.0f} s of speech -> {a.out}")


if __name__ == "__main__":
    main()

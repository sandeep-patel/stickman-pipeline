"""Kokoro TTS worker. Run by the Kokoro environment's own Python, not this project's venv:

    <kokoro python> kokoro_synth.py jobs.json <model.onnx> <voices.bin>

jobs.json is a list of {"text", "voice", "speed", "lang", "out"}; each job writes a mono WAV.
"""
import json
import sys
import wave

import numpy as np
from kokoro_onnx import Kokoro

jobs = json.load(open(sys.argv[1]))
engine = Kokoro(sys.argv[2], sys.argv[3])
for job in jobs:
    samples, rate = engine.create(job["text"], voice=job["voice"], speed=job["speed"], lang=job["lang"])
    with wave.open(job["out"], "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())

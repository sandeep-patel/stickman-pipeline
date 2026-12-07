#!/usr/bin/env python3
"""Sound effects from Mixkit (https://mixkit.co/free-sound-effects/), cached one file at a time.

sfx_library.json maps a cue name ("record_scratch") to a Mixkit sound id. A cue is
downloaded to assets/_sfx/{cue}.mp3 the first time a story uses it and reused after that.

Mixkit's sound effects are free to use in commercial and personal videos with no
attribution, but may not be redistributed as files, so assets/_sfx/ is in .gitignore.

To add a cue: open the sound on mixkit.co, take the number from its preview URL
(assets.mixkit.co/active_storage/sfx/<id>/<id>-preview.mp3) and add an entry to
sfx_library.json. Claude is offered every cue in that file when it writes a story.

    python sfx_manager.py            # download the whole library (to audition the sounds)
"""
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SFX_DIR = ROOT / "assets" / "_sfx"
URL = "https://assets.mixkit.co/active_storage/sfx/{id}/{id}-preview.mp3"
MAX_SECONDS = 3.0      # longer sounds (applause, boo) are cut here with a fade-out
PEAK = 0.5             # every cue is normalised to this peak before the mix gain is applied

LIBRARY = json.loads((ROOT / "sfx_library.json").read_text())

# Background music works the same way: music_library.json maps a mood to a Mixkit track,
# downloaded to assets/_music/{mood}.mp3 on first use (https://mixkit.co/free-stock-music/).
MUSIC_DIR = ROOT / "assets" / "_music"
MUSIC_URL = "https://assets.mixkit.co/music/{id}/{id}.mp3"
MUSIC = json.loads((ROOT / "music_library.json").read_text())


def ensure_sfx(cues):
    """Download any of these cues that are not cached. Returns the set that is usable."""
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    ready, made = set(), 0
    for cue in sorted(set(cues)):
        if cue not in LIBRARY:
            print(f"  ! unknown sound effect '{cue}' (not in sfx_library.json), skipping it")
            continue
        path = SFX_DIR / f"{cue}.mp3"
        if not path.exists():
            try:
                req = urllib.request.Request(URL.format(id=LIBRARY[cue]["mixkit_id"]),
                                             headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if len(data) < 1000:
                    raise RuntimeError("download too small")
                path.write_bytes(data)
                made += 1
                print(f"  + sfx {cue}.mp3 (Mixkit #{LIBRARY[cue]['mixkit_id']}: {LIBRARY[cue]['title']})")
            except Exception as err:
                print(f"  ! could not download sound effect '{cue}' ({err}); the video will go without it")
                continue
        ready.add(cue)
    if cues:
        print(f"  assets/_sfx/: {made} downloaded, {len(ready) - made} reused from cache")
    return ready


def load(cue, sample_rate):
    """Decoded mono float32 samples, trimmed, faded and peak-normalised. None if unavailable."""
    path = SFX_DIR / f"{cue}.mp3"
    if not path.exists():
        return None
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if not len(audio):
        return None
    loud = np.nonzero(np.abs(audio) > 0.02)[0]
    if len(loud):  # drop leading silence so the hit lands on its cue
        audio = audio[max(0, loud[0] - int(0.01 * sample_rate)):]
    audio = audio[: int(MAX_SECONDS * sample_rate)].copy()
    fade = min(len(audio), int(0.25 * sample_rate))
    audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    peak = float(np.abs(audio).max())
    return audio * (PEAK / peak) if peak > 0 else None


def _decode(path, sample_rate):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def load_music(mood, sample_rate, n_samples):
    """A music bed n_samples long at RMS 1.0-relative loudness (caller scales it). None if unavailable.

    Downloads the track on first use, loops it if the video is longer, fades in and out.
    """
    if mood not in MUSIC:
        if mood:
            print(f"  ! unknown music mood '{mood}' (not in music_library.json), no music")
        return None
    path = MUSIC_DIR / f"{mood}.mp3"
    if not path.exists():
        MUSIC_DIR.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(MUSIC_URL.format(id=MUSIC[mood]["mixkit_id"]),
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 10000:
                raise RuntimeError("download too small")
            path.write_bytes(data)
            print(f"  + music {mood}.mp3 (Mixkit #{MUSIC[mood]['mixkit_id']}: {MUSIC[mood]['title']})")
        except Exception as err:
            print(f"  ! could not download music '{mood}' ({err}); the video will go without it")
            return None
    track = _decode(path, sample_rate)
    if len(track) < sample_rate:
        return None
    loud = np.nonzero(np.abs(track) > 0.02)[0]
    track = track[loud[0]:] if len(loud) else track
    bed = np.resize(track, n_samples).copy()      # repeats the track when the video is longer
    rms = float(np.sqrt(np.mean(bed ** 2)))
    if rms <= 0:
        return None
    bed /= rms
    fade_in, fade_out = min(n_samples, int(0.4 * sample_rate)), min(n_samples, int(1.2 * sample_rate))
    bed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    bed[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return bed


if __name__ == "__main__":
    ensure_sfx(LIBRARY)

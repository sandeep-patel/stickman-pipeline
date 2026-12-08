#!/usr/bin/env python3
"""Render a story (see story.py) to output/{theme_slug}_short.mp4.

Voices each beat with edge-tts, blocks the scene as a moving two-shot (speaker on
one side, listener on the other, everyone else slides off), lip-syncs from audio
RMS + line sentiment, adds camera punch-ins, pose pops, hook banner, captions and
emoji, and pipes raw frames into ffmpeg (libx264 / aac / 30fps / yuv420p).

    python build_short.py story.json          # assets must already exist (run_pipeline.py does both)
"""
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import asset_manager
import sfx_manager

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
W, H, FPS = 1080, 1920, 30
SR = 44100

SLOT_X = {"left": 270, "right": 810}   # where a character's head centre stands
FLOOR_Y = 1440                         # where feet land
OFFSTAGE = 460                         # px beyond the frame edge
SLIDE_EASE = 0.20                      # 0-1, higher = faster entrances/exits

LEAD_IN, LINE_GAP, RECAST_GAP, TAIL = 0.15, 0.15, 0.50, 0.40   # seconds
# Tight gaps: the first line starts almost immediately and there is little dead air at
# the end, because cold viewers swipe during silence, not during speech.
PUNCH_ZOOM, CAMERA_Y, CAMERA_EASE = 1.25, 900, 0.30
WIDE_EVERY = 5                         # besides cast changes, every Nth beat is a wide shot
POP_OFFSETS = (-20, -8, -2)            # 3-frame ease-out bounce on a pose change

HOOK_Y, CAPTION_Y, EMOJI_Y = 180, 1450, 1290
CAPTION_MAX_WORDS, CAPTION_MAX_CHARS = 3, 18
CAPTION_COLOR, CAPTION_ACTIVE = (255, 255, 255), (255, 230, 0)
MOUTH_SMALL_AT, MOUTH_WIDE_AT = 0.15, 0.55   # fraction of the line's loudness

MUSIC_GAIN = 0.14                      # background music loudness relative to the voices (0 = off)
SFX_GAIN = 0.55                        # sound-effect loudness relative to the voices (0 = off)
ENTRANCE_SFX = "whoosh"                # played when a character slides in ("" to disable)
SFX_END_HOLD = 0.6                     # share of an "end" cue that plays before the next line starts

# Lip-sync: "rms" swaps three mouths by loudness. "rhubarb" uses Rhubarb Lip Sync to pick one of
# nine mouth shapes from the actual speech sounds. "auto" uses Rhubarb when its binary is found
# ($RHUBARB, tools/rhubarb/rhubarb, or on PATH) and falls back to rms otherwise.
LIPSYNC = os.environ.get("LIPSYNC", "auto")

SAY_VOICES = ["Daniel", "Samantha", "Fred", "Karen", "Ralph", "Moira"]   # last-resort offline fallback

# Voice engine: "edge" (Microsoft neural voices, online, exact word timings) or "kokoro"
# (local Kokoro-82M, offline, word timings estimated). Edge falls back to Kokoro, then `say`.
TTS_ENGINE = os.environ.get("TTS_ENGINE", "edge")
KOKORO_HOME = Path(os.environ.get("KOKORO_HOME", "~/.cache/hyperframes/tts")).expanduser()
KOKORO_PYTHON = Path(os.environ.get("KOKORO_PYTHON", "~/.hyperframes/kokoro-venv/bin/python")).expanduser()
KOKORO_MODEL = Path(os.environ.get("KOKORO_MODEL", KOKORO_HOME / "models" / "kokoro-v1.0.onnx"))
KOKORO_VOICES = Path(os.environ.get("KOKORO_VOICES", KOKORO_HOME / "voices" / "voices-v1.0.bin"))
KOKORO_SPEED = 1.08
KOKORO_POOL = {   # (accent, gender) -> voices handed out in order, one per character
    ("us", "m"): ["am_michael", "am_fenrir", "am_puck", "am_adam", "am_eric", "am_liam"],
    ("us", "f"): ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_nova", "af_jessica"],
    ("gb", "m"): ["bm_george", "bm_lewis", "bm_daniel", "bm_fable"],
    ("gb", "f"): ["bf_emma", "bf_isabella", "bf_alice", "bf_lily"],
}
FEMALE_EDGE = ("Jenny", "Aria", "Michelle", "Emma", "Ava", "Sonia", "Libby", "Natasha", "Ana", "Maisie")
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]
EMOJI_FONT = "/System/Library/Fonts/Apple Color Emoji.ttc"

# Line sentiment -> the mouth a character rests on between syllables and while listening.
SMIRK_WORDS = ("smug", "smirk", "grin", "laugh", "happy", "proud", "cheer", "confident", "wave")
FROWN_WORDS = ("angry", "mad", "furious", "rage", "facepalm", "nervous", "sweat", "sad", "worried",
               "shock", "annoy", "cross", "panic", "scared", "cry", "disgust")


def rest_mouth(pose):
    if any(w in pose for w in SMIRK_WORDS):
        return "smirk"
    if any(w in pose for w in FROWN_WORDS):
        return "frown"
    return "closed"


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
async def _edge_line(beat, char, path, sem):
    import edge_tts

    async with sem:
        last_err = None
        for attempt in range(3):
            try:
                kwargs = dict(rate=char["rate"], pitch=char["pitch"])
                try:  # edge-tts >= 7.1 only emits word boundaries when asked
                    comm = edge_tts.Communicate(beat["text"], char["voice"], boundary="WordBoundary", **kwargs)
                except TypeError:
                    comm = edge_tts.Communicate(beat["text"], char["voice"], **kwargs)
                words = []
                with open(path, "wb") as f:
                    async for chunk in comm.stream():
                        if chunk["type"] == "audio":
                            f.write(chunk["data"])
                        elif chunk["type"] == "WordBoundary":
                            words.append((chunk["text"], chunk["offset"] / 1e7, chunk["duration"] / 1e7))
                if path.stat().st_size == 0:
                    raise RuntimeError("empty audio")
                return words
            except Exception as err:
                last_err = err
                await asyncio.sleep(1 + attempt)
        raise last_err


async def _edge_all(story, work):
    sem = asyncio.Semaphore(4)
    return await asyncio.gather(*[
        _edge_line(b, story["characters"][b["speaker"]], work / f"line_{i:02d}.mp3", sem)
        for i, b in enumerate(story["dialogue"])])


def decode_audio(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
        check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    loud = np.nonzero(np.abs(audio) > 0.01)[0]
    if len(loud):  # trim trailing silence so the back-and-forth stays tight
        audio = audio[: min(len(audio), loud[-1] + int(0.10 * SR))]
    return audio


def kokoro_available():
    return KOKORO_PYTHON.exists() and KOKORO_MODEL.exists() and KOKORO_VOICES.exists()


def kokoro_cast(story):
    """Give every character a distinct Kokoro voice matching their edge voice's accent and gender."""
    pools = {k: list(v) for k, v in KOKORO_POOL.items()}
    cast = {}
    for cid, c in story["characters"].items():
        if c.get("kokoro_voice"):
            cast[cid] = c["kokoro_voice"]
            continue
        key = ("gb" if c["voice"].startswith("en-GB") else "us",
               "f" if any(n in c["voice"] for n in FEMALE_EDGE) else "m")
        pool = pools[key]
        cast[cid] = pool.pop(0) if pool else KOKORO_POOL[key][0]
    return cast


def _kokoro_all(story, work):
    cast = kokoro_cast(story)
    jobs = [{"text": b["text"], "voice": cast[b["speaker"]], "speed": KOKORO_SPEED,
             "lang": "en-gb" if cast[b["speaker"]].startswith("b") else "en-us",
             "out": str(work / f"line_{i:02d}.wav")} for i, b in enumerate(story["dialogue"])]
    (work / "kokoro_jobs.json").write_text(json.dumps(jobs))
    subprocess.run([str(KOKORO_PYTHON), str(ROOT / "kokoro_synth.py"), str(work / "kokoro_jobs.json"),
                    str(KOKORO_MODEL), str(KOKORO_VOICES)], check=True, capture_output=True)
    return [decode_audio(job["out"]) for job in jobs]


def synthesize(story, work, engine):
    """Per beat: (audio float32 array, [(word, start_s, dur_s)...] or [])."""
    beats = story["dialogue"]
    no_timings = [[] for _ in beats]
    if engine == "kokoro":
        if not kokoro_available():
            sys.exit("Kokoro is not set up here. Point KOKORO_PYTHON, KOKORO_MODEL and KOKORO_VOICES at an "
                     "environment with kokoro-onnx and its model files, or use --tts edge.")
        return _kokoro_all(story, work), no_timings
    try:
        boundaries = asyncio.run(_edge_all(story, work))
        return [decode_audio(work / f"line_{i:02d}.mp3") for i in range(len(beats))], boundaries
    except Exception as err:
        if kokoro_available():
            print(f"  ! edge-tts failed ({err!r}). Falling back to local Kokoro voices.")
            try:
                return _kokoro_all(story, work), no_timings
            except Exception as kerr:
                print(f"  ! Kokoro failed too ({kerr!r}).")
        if not shutil.which("say"):
            sys.exit(f"edge-tts failed ({err!r}) and there is no offline fallback on this system.")
        print(f"  ! edge-tts failed ({err!r}). Falling back to the offline macOS `say` voices.")
        order = list(story["characters"])
        clips = []
        for i, b in enumerate(beats):
            path = work / f"line_{i:02d}.aiff"
            voice = SAY_VOICES[order.index(b["speaker"]) % len(SAY_VOICES)]
            if subprocess.run(["say", "-v", voice, "-o", str(path), b["text"]]).returncode != 0:
                subprocess.run(["say", "-o", str(path), b["text"]], check=True)
            clips.append(decode_audio(path))
        return clips, no_timings


def find_rhubarb():
    for cand in (os.environ.get("RHUBARB"), ROOT / "tools" / "rhubarb" / "rhubarb", shutil.which("rhubarb")):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def rhubarb_cues(binary, beats, clips, work):
    """Per beat: [(start_s, end_s, shape)] relative to the clip, shape in A-H or X (rest)."""
    def one(i):
        wav, txt, out = work / f"lip_{i:02d}.wav", work / f"lip_{i:02d}.txt", work / f"lip_{i:02d}.json"
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes((np.clip(clips[i], -1, 1) * 32767).astype(np.int16).tobytes())
        txt.write_text(beats[i]["text"])   # knowing the words makes the recognition far more reliable
        subprocess.run([binary, "-f", "json", "--extendedShapes", "GHX", "--dialogFile", str(txt),
                        "-o", str(out), str(wav)], check=True, capture_output=True, timeout=180)
        return [(c["start"], c["end"], c["value"]) for c in json.loads(out.read_text())["mouthCues"]]

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, range(len(beats))))


def word_timings(text, boundaries, duration):
    tokens = text.split()
    if len(boundaries) == len(tokens):
        starts, exact = [b[1] for b in boundaries], True
    else:  # no (or mismatched) boundaries: spread words by length
        weights = [len(t) + 1 for t in tokens]
        total, acc, starts = sum(weights), 0, []
        lead = min(0.08, duration * 0.1)
        for w in weights:
            starts.append(lead + (duration - lead) * acc / total)
            acc += w
        exact = False
    return list(zip(tokens, starts, starts[1:] + [duration])), exact


# ---------------------------------------------------------------------------
# Stage blocking
# ---------------------------------------------------------------------------
def plan_blocking(story):
    """For each beat decide who stands left and right. Returns [{'left': id|None, 'right': id|None}]."""
    chars, beats = story["characters"], story["dialogue"]
    other = {"left": "right", "right": "left"}
    plan, prev, last_spoke = [], {"left": None, "right": None}, []
    for i, b in enumerate(beats):
        speaker, listener = b["speaker"], b["listener"]
        where = {cid: side for side, cid in prev.items() if cid}
        if listener is None:
            # whoever is already opposite, else the last other speaker, else the next one to speak
            if speaker in where and prev[other[where[speaker]]]:
                listener = prev[other[where[speaker]]]
            else:
                listener = next((c for c in reversed(last_spoke) if c != speaker), None) or \
                    next((x["speaker"] for x in beats[i + 1:] if x["speaker"] != speaker), None)
        # move as few people as possible: anyone already on stage keeps their spot
        if speaker in where:
            side = where[speaker]
        elif listener in where:
            side = other[where[listener]]
        else:
            side = chars[speaker]["stage_side"]
        cur = {side: speaker, other[side]: listener}
        plan.append(cur)
        prev = cur
        last_spoke.append(speaker)
    return plan


# ---------------------------------------------------------------------------
# Overlays
# ---------------------------------------------------------------------------
def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def render_hook(text):
    if not text:
        return None
    max_w, pad, size = 900, 34, 58
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    while True:
        font = load_font(size)
        rows, cur = [], ""
        for word in text.split():
            trial = f"{cur} {word}".strip()
            if cur and probe.textlength(trial, font=font) > max_w:
                rows.append(cur)
                cur = word
            else:
                cur = trial
        rows.append(cur)
        if len(rows) <= 3 or size <= 40:
            break
        size -= 4
    line_h = int(size * 1.28)
    box_w = int(max(probe.textlength(r, font=font) for r in rows)) + pad * 2
    box_h = line_h * len(rows) + pad * 2
    s = 2
    img = Image.new("RGBA", ((box_w + 12) * s, (box_h + 18) * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6 * s, 14 * s, (box_w + 6) * s, (box_h + 14) * s], radius=38 * s, fill=(0, 0, 0, 70))
    d.rounded_rectangle([6 * s, 4 * s, (box_w + 6) * s, (box_h + 4) * s], radius=38 * s,
                        fill=(255, 255, 255, 255), outline=(20, 20, 24, 255), width=5 * s)
    img = img.resize((box_w + 12, box_h + 18), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    for i, row in enumerate(rows):
        d.text((6 + box_w / 2, 4 + pad + line_h * i + line_h / 2), row, font=font, fill=(12, 12, 16, 255), anchor="mm")
    return img


def chunk_words(words):
    chunks, cur, chars = [], [], 0
    for word in words:
        if cur and (len(cur) >= CAPTION_MAX_WORDS or chars + len(word[0]) > CAPTION_MAX_CHARS):
            chunks.append(cur)
            cur, chars = [], 0
        cur.append(word)
        chars += len(word[0]) + 1
    if cur:
        chunks.append(cur)
    return chunks


class CaptionRenderer:
    def __init__(self):
        self.cache = {}
        self.probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    def get(self, tokens, active):
        key = (tokens, active)
        if key not in self.cache:
            self.cache[key] = self._render(tokens, active)
        return self.cache[key]

    def _render(self, tokens, active):
        words = [t.upper() for t in tokens]
        size = 92
        while True:
            font = load_font(size)
            stroke = max(6, size // 10)
            space = self.probe.textlength(" ", font=font)
            widths = [self.probe.textlength(w, font=font) for w in words]
            total = sum(widths) + space * (len(words) - 1)
            if total <= W - 120 or size <= 48:
                break
            size -= 6
        pad = stroke + 8
        img = Image.new("RGBA", (int(total) + pad * 2, int(size * 1.4) + pad * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x = pad
        for i, word in enumerate(words):
            d.text((x, img.height / 2), word, font=font, anchor="lm",
                   fill=CAPTION_ACTIVE if i == active else CAPTION_COLOR,
                   stroke_width=stroke, stroke_fill=(0, 0, 0))
            x += widths[i] + space
        return img


def render_emoji(char, cache={}):
    if not char:
        return None
    if char not in cache:
        img = None
        try:
            font = ImageFont.truetype(EMOJI_FONT, 160)  # Apple Color Emoji is bitmap-only; 160 is its largest size
            canvas = Image.new("RGBA", (360, 260), (0, 0, 0, 0))
            ImageDraw.Draw(canvas).text((180, 130), char, font=font, embedded_color=True, anchor="mm")
            box = canvas.getbbox()
            img = canvas.crop(box) if box else None
        except Exception:
            img = None
        if img is None:
            print(f"  ! could not render emoji {char!r}, skipping it")
        cache[char] = img
    return cache[char]


def paste_centered(frame, img, cx, cy, scale=1.0):
    if scale != 1.0:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.BILINEAR)
    frame.paste(img, (int(cx - img.width / 2), int(cy - img.height / 2)), img)


# ---------------------------------------------------------------------------
# Sprites
# ---------------------------------------------------------------------------
class Sprites:
    """Loads character poses + mouths, mirrored on demand so everyone faces inward."""

    def __init__(self, story, manifest):
        self.folder = asset_manager.theme_dir(story["theme_slug"])
        self.manifest = manifest
        self.bodies, self.mouths = {}, {}
        self.raw_mouths = {m: Image.open(asset_manager.SHARED / f"mouth_{m}.png").convert("RGBA")
                           for m in asset_manager.MOUTHS}

    def body(self, cid, pose, facing):
        """-> (image, (mouth_x, mouth_y), head_r) for a character facing 'left' or 'right'."""
        key = (cid, pose, facing)
        if key not in self.bodies:
            name = f"{cid}_{pose}.png"
            if not (self.folder / name).exists():
                name = f"{cid}_neutral.png"
            img = Image.open(self.folder / name).convert("RGBA")
            info = self.manifest["sprites"].get(name) or {"mouth": [asset_manager.HEAD_X, 245], "head_r": 95}
            mx, my = info["mouth"]
            if facing != info.get("faces", self.manifest["characters"][cid]["faces"]):
                img, mx = ImageOps.mirror(img), img.width - mx
            self.bodies[key] = (img, (mx, my), info["head_r"])
        return self.bodies[key]

    def mouth(self, kind, head_r, facing):
        size = round(head_r / 5) * 5
        key = (kind, size, facing)
        if key not in self.mouths:
            img = self.raw_mouths[kind]
            if facing == "left":  # sprites are drawn for a right-facing head
                img = ImageOps.mirror(img)
            scale = size / 95
            self.mouths[key] = img.resize((max(8, round(img.width * scale)), max(6, round(img.height * scale))),
                                          Image.LANCZOS)
        return self.mouths[key]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def output_stem(story):
    return story.get("slug") or story["theme_slug"]


def build(story, out_path=None, tts=None, lipsync=None):
    t0 = time.time()
    engine = tts or TTS_ENGINE
    lipsync = lipsync or LIPSYNC
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Run ./setup.sh (or: brew install ffmpeg).")
    chars, beats = story["characters"], story["dialogue"]
    out_path = Path(out_path or OUTPUT / f"{output_stem(story)}_short.mp4").resolve()
    work = OUTPUT / "work" / output_stem(story)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    manifest = asset_manager.load_manifest(story["theme_slug"])
    sprites = Sprites(story, manifest)
    bg = Image.open(sprites.folder / "bg_scene.png").convert("RGB")
    if bg.size != (W, H):
        bg = ImageOps.fit(bg, (W, H), Image.LANCZOS)

    # ---- 1. voices + timeline ------------------------------------------
    print(f"Voicing {len(beats)} lines ({len({b['speaker'] for b in beats})} voices) with {engine}...")
    clips, boundaries = synthesize(story, work, engine)
    blocking = plan_blocking(story)
    wanted = {b["sfx"] for b in beats if b.get("sfx")} | ({ENTRANCE_SFX} if ENTRANCE_SFX else set())
    usable = sfx_manager.ensure_sfx(wanted) if SFX_GAIN > 0 else set()
    sounds = {cue: sfx_manager.load(cue, SR) for cue in usable}
    sounds = {cue: audio for cue, audio in sounds.items() if audio is not None}

    def end_cue(beat):  # the sound that plays as a reaction after this beat's line, if any
        return sounds.get(beat.get("sfx")) if beat.get("sfx_at") == "end" else None

    cursor, estimated = LEAD_IN, 0
    for i, (b, clip, bounds) in enumerate(zip(beats, clips, boundaries)):
        recast = i > 0 and set(blocking[i].values()) != set(blocking[i - 1].values())
        if i > 0:
            gap = RECAST_GAP if recast else LINE_GAP
            reaction = end_cue(beats[i - 1])
            if reaction is not None:  # let the reaction sound breathe before the next line
                gap = max(gap, len(reaction) / SR * SFX_END_HOLD)
            cursor += gap
        dur = len(clip) / SR
        words, exact = word_timings(b["text"], bounds, dur)
        estimated += 0 if exact else 1
        b.update(start=cursor, end=cursor + dur, clip=clip, recast=recast,
                 stage_from=0.0 if i == 0 else beats[i - 1]["end"],
                 chunks=[[(tok, cursor + s, cursor + e) for tok, s, e in ch] for ch in chunk_words(words)])
        cursor += dur
    last_cue = end_cue(beats[-1])
    total = cursor + max(TAIL, len(last_cue) / SR + 0.2 if last_cue is not None else 0)
    n_frames = math.ceil(total * FPS)
    if estimated:
        print(f"  {estimated} line(s) have no exact word timings; caption highlights are estimated there")

    master = np.zeros(int(n_frames / FPS * SR) + 1, dtype=np.float32)
    for b in beats:
        s = int(b["start"] * SR)
        master[s: s + len(b["clip"])] += b["clip"]

    # sound effects go into a separate copy so they never move anyone's mouth
    mix = master.copy()
    placed = []

    def place(cue, at):
        audio = sounds.get(cue)
        if audio is None:
            return
        s = max(0, int(at * SR))
        n = min(len(audio), len(mix) - s)
        if n > 0:
            mix[s: s + n] += audio[:n] * SFX_GAIN
            placed.append(cue)

    for i, b in enumerate(beats):
        if b.get("sfx"):
            place(b["sfx"], b["end"] + 0.04 if b["sfx_at"] == "end" else b["start"] - 0.05)
        if b["recast"] and ENTRANCE_SFX:
            place(ENTRANCE_SFX, b["stage_from"] + 0.05)
    if placed:
        print(f"  {len(placed)} sound effects placed: {', '.join(placed)}")
    if MUSIC_GAIN > 0 and story.get("music"):
        bed = sfx_manager.load_music(story["music"], SR, len(mix))
        voiced = master[np.abs(master) > 0.01]
        if bed is not None and len(voiced):   # level the music against how loud the voices actually are
            mix += bed * float(np.sqrt(np.mean(voiced ** 2))) * MUSIC_GAIN
            print(f"  music: {story['music']}")
    wav_path = work / "dialogue.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())

    # ---- 2. per-frame plan ---------------------------------------------
    spf = SR / FPS
    rms = np.array([float(np.sqrt(np.mean(master[int(f * spf): int((f + 1) * spf)] ** 2))) for f in range(n_frames)])
    mouth_level = np.zeros(n_frames, dtype=np.int8)
    talking = [None] * n_frames        # beat index whose audio is playing
    staged = [0] * n_frames            # beat index that controls blocking / camera / poses
    for i, b in enumerate(beats):
        f0, f1 = int(b["start"] * FPS), min(n_frames, math.ceil(b["end"] * FPS))
        ref = float(np.percentile(rms[f0:f1], 95)) or 1.0
        for f in range(f0, f1):
            level = rms[f] / ref
            mouth_level[f] = 0 if level < MOUTH_SMALL_AT else (1 if level < MOUTH_WIDE_AT else 2)
            talking[f] = i
        for f in range(int(b["stage_from"] * FPS), n_frames):
            staged[f] = i

    # phoneme lip-sync (optional): a mouth shape per frame while a line is playing
    mouth_shape = [None] * n_frames
    rhubarb = find_rhubarb() if lipsync in ("auto", "rhubarb") else None
    if lipsync == "rhubarb" and not rhubarb:
        print("  ! Rhubarb binary not found (see README); using loudness lip-sync")
    if rhubarb:
        try:
            for b, cues in zip(beats, rhubarb_cues(rhubarb, beats, clips, work)):
                for start, end, shape in cues:
                    for f in range(int((b["start"] + start) * FPS), min(n_frames, math.ceil((b["start"] + end) * FPS))):
                        mouth_shape[f] = shape
            print("  lip-sync: Rhubarb (phoneme shapes)")
        except Exception as err:
            mouth_shape = [None] * n_frames
            print(f"  ! Rhubarb failed ({err}); using loudness lip-sync")

    hook_img = render_hook(story["hook"])
    captions = CaptionRenderer()

    # ---- 3. render -> ffmpeg -------------------------------------------
    print(f"Rendering {n_frames} frames ({total:.1f}s)...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(wav_path),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", str(SR),
         "-movflags", "+faststart", str(out_path)],
        stdin=subprocess.PIPE)

    def offstage_x(side):
        return -OFFSTAGE if side == "left" else W + OFFSTAGE

    # actor state: x position, side they are on (or last were on), pose, resting mouth
    actors = {cid: {"x": offstage_x(c["stage_side"]), "side": c["stage_side"], "on": False,
                    "pose": "neutral", "pose_at": -99, "rest": "closed"} for cid, c in chars.items()}
    for side, cid in blocking[0].items():   # the opening pair starts in place
        if cid:
            actors[cid].update(x=SLOT_X[side], side=side, on=True)
    cam = [1.0, W / 2, H / 2]
    current = -1
    try:
        for f in range(n_frames):
            t = f / FPS
            i = staged[f]
            beat = beats[i]
            if i != current:            # a new beat takes over the stage
                current = i
                on_stage = {cid: side for side, cid in blocking[i].items() if cid}
                for cid, a in actors.items():
                    if cid in on_stage:
                        if not a["on"]:  # enter from the edge of the side they are joining
                            a["x"] = offstage_x(on_stage[cid])
                        a.update(side=on_stage[cid], on=True)
                    else:
                        a["on"] = False
                for cid, a in actors.items():
                    if cid == beat["speaker"]:
                        if a["pose"] != beat["pose"]:
                            a.update(pose=beat["pose"], pose_at=f)
                        a["rest"] = rest_mouth(beat["pose"])
                    else:  # a pose belongs to the line it was written for: listeners relax to neutral
                        a.update(pose="neutral", rest="closed")

            scene = bg.copy()
            speaking = beats[talking[f]]["speaker"] if talking[f] is not None else None
            draw_order = sorted(actors, key=lambda c: (actors[c]["on"], c == beat["speaker"]))
            for cid in draw_order:
                a = actors[cid]
                goal = SLOT_X[a["side"]] if a["on"] else offstage_x(a["side"])
                a["x"] += (goal - a["x"]) * SLIDE_EASE
                if not -OFFSTAGE + 60 < a["x"] < W + OFFSTAGE - 60:
                    continue
                facing = "right" if a["side"] == "left" else "left"
                body, (mx, my), head_r = sprites.body(cid, a["pose"], facing)
                age = f - a["pose_at"]
                x = int(a["x"]) - asset_manager.HEAD_X
                y = FLOOR_Y - asset_manager.FEET_Y + (POP_OFFSETS[age] if 0 <= age < len(POP_OFFSETS) else 0)
                scene.paste(body, (x, y), body)
                kind = a["rest"]
                if cid == speaking and mouth_shape[f]:
                    if mouth_shape[f] != "X":          # X = pause inside the line: keep the resting mouth
                        kind = "rh_" + mouth_shape[f]
                elif cid == speaking and mouth_level[f]:
                    kind = "open_small" if mouth_level[f] == 1 else "open_wide"
                mouth = sprites.mouth(kind, head_r, facing)
                scene.paste(mouth, (x + mx - mouth.width // 2, y + my - mouth.height // 2), mouth)

            # camera: wide on cast changes and every Nth beat after the opening; otherwise
            # punch in on the speaker. Beat 0 punches in from frame 0 — a static wide opening
            # reads as a dead first frame and cold viewers swipe before anyone speaks. (Note
            # 0 % WIDE_EVERY == 0, so the opening needs the explicit i > 0 guard.)
            wide = beat["recast"] or (i > 0 and i % WIDE_EVERY == 0)
            target = (1.0, W / 2, H / 2) if wide else (PUNCH_ZOOM, SLOT_X[actors[beat["speaker"]]["side"]], CAMERA_Y)
            cam = [c + (g - c) * CAMERA_EASE for c, g in zip(cam, target)]
            if cam[0] > 1.002:
                cw, ch = W / cam[0], H / cam[0]
                cx = min(max(cam[1], cw / 2), W - cw / 2)
                cy = min(max(cam[2], ch / 2), H - ch / 2)
                scene = scene.resize((W, H), Image.BILINEAR, box=(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))

            # overlays (not affected by the camera)
            if hook_img:
                scene.paste(hook_img, ((W - hook_img.width) // 2, HOOK_Y - 4), hook_img)
            if talking[f] is not None:
                cur = beats[talking[f]]
                chunk = cur["chunks"][0]
                for ch in cur["chunks"]:
                    if ch[0][1] <= t:
                        chunk = ch
                active = max((k for k, wd in enumerate(chunk) if wd[1] <= t), default=0)
                age = (t - chunk[0][1]) * FPS
                pop = 1.0 if age >= 3 else 0.86 + 0.14 * max(age, 0) / 3
                paste_centered(scene, captions.get(tuple(w[0] for w in chunk), active), W / 2, CAPTION_Y, pop)
                emoji = render_emoji(cur["emoji"])
                if emoji:
                    age = (t - cur["start"]) * FPS
                    scale = min(age / 4, 1.0) * 1.18 if age < 4 else max(1.0, 1.18 - 0.06 * (age - 4))
                    if scale > 0.05:
                        paste_centered(scene, emoji, W / 2, EMOJI_Y, scale)

            ff.stdin.write(scene.tobytes())
        ff.stdin.close()
    except BrokenPipeError:
        sys.exit("ffmpeg stopped unexpectedly - see the error above.")
    if ff.wait() != 0:
        sys.exit("ffmpeg failed - see the error above.")
    print(f"Done in {time.time() - t0:.0f}s -> {out_path}")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from story import validate_story
    asset_manager.load_env()
    build(validate_story(json.loads(Path(sys.argv[1]).read_text())))

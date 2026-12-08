# Stick-figure Shorts pipeline

Turns a one-line topic into a 1080x1920 stick-figure dialogue Short: Claude writes and stages the
story, Gemini draws only the art that is not cached yet, and everything else (voices, lip-sync,
camera, captions, sound effects, music, encoding) runs locally on macOS.

## Setup

```bash
./setup.sh
source .venv/bin/activate
python run_pipeline.py --demo --open        # 4 characters, no API keys needed
```

Put keys in `.env` (not committed):

```
ANTHROPIC_API_KEY=...     # story writing
GEMINI_API_KEY=...        # background and character art
```

## Usage

```bash
python run_pipeline.py --topic "customer returns a 5 year old toaster" --theme "appliance store"
python run_pipeline.py --batch topics.txt --theme "appliance store"
python run_pipeline.py --story output/<name>_story.json      # re-render after editing the story
python run_pipeline.py --topic "..." --dry-run                # write the story, list the art it needs
```

| Flag | What it does |
|---|---|
| `--theme` | Setting. Stories with the same theme share cached backgrounds and characters. |
| `--batch FILE` | One topic per line, or `theme \| topic`. A failed topic does not stop the rest. |
| `--dry-run` | Stops before generating art and prints how many images the story would cost. |
| `--offline-art` | Draws placeholder stick figures locally instead of calling Gemini. |
| `--tts edge\|kokoro` | Voice engine. See below. |
| `--open` | Opens each video when it finishes. |

Each run writes `output/<name>_short.mp4`, `<name>_story.json` and `<name>_meta.txt` (YouTube
title, description and hashtags).

## How it fits together

| File | Role |
|---|---|
| `run_pipeline.py` | Entry point: story, assets, render, batch. |
| `story.py` | Story format, validation, and the Claude structured-output call. |
| `asset_manager.py` | Per-pose art cache, Gemini generation, chroma key, mouth anchors. |
| `placeholder_art.py` | Local stick-figure art for `--demo` / `--offline-art`. |
| `sfx_manager.py` | Mixkit sound effects and music, downloaded once per cue. |
| `build_short.py` | Voices, two-shot blocking, lip-sync, camera, overlays, audio mix, ffmpeg. |
| `kokoro_synth.py` | Worker run by the Kokoro environment for local voices. |

### Art cache

```
assets/<theme>/bg_scene.png              1080x1920
assets/<theme>/<char_id>_<pose>.png      720x1000 RGBA, head centred on x=360, feet at y=980, no mouth
assets/<theme>/manifest.json             cast + the mouth anchor of every sprite
assets/_shared/mouth_*.png               5 mouth sprites
```

Every file is checked individually, so a new story only pays for poses that do not exist yet. To
redo one pose, delete its PNG and re-run. If a mouth sits in the wrong place, edit that sprite's
`"mouth": [x, y]` in `manifest.json`. A character keeps the art style it was first drawn in
(Gemini or placeholder); delete the theme folder to start it over.

Reuse first, to save tokens: before generating any new art, look up the repo — check the
theme's `manifest.json` and the sprites already in `assets/` and reuse any character, pose or
background that fits, even across stories. Only generate what is genuinely missing. Every
sprite and background is committed to git, so a later story never pays Gemini tokens twice
for the same image. (SFX and music downloads are the exception: they are not committed,
because Mixkit's licence does not allow redistributing them.)

### Sound

`sfx_library.json` and `music_library.json` map cue names and moods to
[Mixkit](https://mixkit.co/free-sound-effects/) ids. Claude chooses from those lists per beat
(`"sfx"`, `"sfx_at": "start" | "end"`) and per story (`"music"`). To add or swap a sound, change
the `mixkit_id`. Loudness is set by `SFX_GAIN` and `MUSIC_GAIN` at the top of `build_short.py`.
The downloaded files are not committed, because Mixkit's licence does not allow redistributing them.

### Voices

| Engine | Needs | Word timings | Notes |
|---|---|---|---|
| `edge` (default) | Internet | Exact | Microsoft neural voices via `edge-tts`. Free, but an unofficial endpoint. |
| `kokoro` | A local Kokoro install | Estimated | Kokoro-82M, fully offline. Used automatically if edge fails. |

Kokoro is found through `KOKORO_PYTHON`, `KOKORO_MODEL` and `KOKORO_VOICES`; the defaults point at
the copy HyperFrames installs (`~/.hyperframes/kokoro-venv`, `~/.cache/hyperframes/tts`). Set
`TTS_ENGINE=kokoro` in `.env` to make it the default.

### Lip-sync

By default mouths follow loudness (three shapes). With [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync)
installed they follow the actual speech sounds (nine shapes). Install it once:

```bash
mkdir -p tools && cd tools
curl -L -o rhubarb.zip https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.14.0/Rhubarb-Lip-Sync-1.14.0-macOS.zip
unzip -q rhubarb.zip && mv Rhubarb-Lip-Sync-1.14.0-macOS rhubarb && rm rhubarb.zip
```

The pipeline picks it up automatically (`tools/rhubarb/rhubarb`, `$RHUBARB`, or on `PATH`).
`--lipsync rms` forces the loudness method. Rhubarb 1.14.0 is an Intel build, so it runs under Rosetta on
Apple Silicon and roughly doubles render time (about 25 extra seconds for a one-minute video).

## Tuning

The constants at the top of `build_short.py` control stage positions, camera zoom, caption size,
lip-sync thresholds, timing gaps and audio levels. `CLAUDE_MODEL` and `GEMINI_IMAGE_MODEL`
override the models.

### Retention tuning

Shorts are judged in the first seconds, so the pipeline is tuned for a 20–30 second video:
new stories aim for 6–8 beats and 80 spoken words, beat 1 is the hook spoken by a character
(no setup or greeting, and the `hook` banner says the same thing), the camera punches in on
the speaker from frame 0 instead of opening wide, and the gaps around each line are tight
(`LEAD_IN` 0.15s, `TAIL` 0.40s). `write_meta()` appends `#toonshorts #cartoon #funny` to the
YouTube title. Older, longer stories still validate and render — they just print a length
warning.

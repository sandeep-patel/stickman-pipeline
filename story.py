"""Story format, validation, and the Claude call that writes a story.

Story JSON (what every other module consumes):

{
  "theme_slug": "bank_vault",
  "title": "YouTube title",  "description": "...",  "hashtags": ["shorts", "retail"],   # optional
  "music": "comical",                               # optional mood from music_library.json
  "hook": "Top banner text",
  "bg_scene_prompt": "9:16 flat 2D vector cartoon background, no characters ...",
  "characters": {
    "customer": {
      "name": "Customer",
      "visual_desc": "stick figure with a red baseball cap ...",
      "stage_side": "left",                      # "left" | "right"
      "voice": "en-US-GuyNeural",
      "rate": "+8%", "pitch": "+0Hz",            # optional edge-tts offsets
      "required_poses": ["neutral", "smug", "pointing_angry"]
    }
  },
  "dialogue": [
    {"speaker": "customer", "listener": "teller", "pose": "smug", "text": "...", "emoji": "😏",
     "sfx": "record_scratch", "sfx_at": "end"}       # optional; cue names are in sfx_library.json
  ]
}
"""
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Literal

ROOT = Path(__file__).resolve().parent
SFX_LIBRARY = json.loads((ROOT / "sfx_library.json").read_text())
MUSIC_LIBRARY = json.loads((ROOT / "music_library.json").read_text())
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")

# Voices the free edge-tts endpoint actually serves (en-US-DavisNeural is not one of them).
VOICES = [
    "en-US-GuyNeural", "en-US-JennyNeural", "en-US-AndrewNeural", "en-US-AriaNeural",
    "en-US-ChristopherNeural", "en-US-MichelleNeural", "en-US-EricNeural", "en-US-EmmaNeural",
    "en-US-BrianNeural", "en-US-AvaNeural", "en-US-RogerNeural", "en-US-SteffanNeural",
    "en-GB-RyanNeural", "en-GB-SoniaNeural", "en-GB-ThomasNeural", "en-GB-LibbyNeural",
    "en-AU-NatashaNeural",
]


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def validate_story(data):
    """Check and normalise a story dict. Exits with a readable message when it is unusable."""
    def fail(msg):
        sys.exit(f"Invalid story: {msg}")

    if not isinstance(data, dict):
        fail("top level must be an object")
    chars_in = data.get("characters")
    if isinstance(chars_in, list):  # Claude's structured output returns a list with ids
        chars_in = {c.get("id", ""): c for c in chars_in}
    if not isinstance(chars_in, dict) or len(chars_in) < 2:
        fail("'characters' needs at least 2 entries")

    characters = {}
    for i, (raw_id, c) in enumerate(chars_in.items()):
        cid = slugify(raw_id)
        if not cid:
            fail("a character has an empty id")
        side = c.get("stage_side")
        if side not in ("left", "right"):
            fail(f"character '{cid}': stage_side must be 'left' or 'right'")
        poses = [slugify(p) for p in c.get("required_poses", []) if slugify(p)]
        characters[cid] = {
            "name": str(c.get("name") or cid.replace("_", " ").title()),
            "visual_desc": str(c.get("visual_desc") or "plain stick figure"),
            "stage_side": side,
            "voice": c.get("voice") or VOICES[i % len(VOICES)],
            "rate": c.get("rate") or "+8%",
            "pitch": c.get("pitch") or "+0Hz",
            "required_poses": ["neutral"] + [p for p in dict.fromkeys(poses) if p != "neutral"],
        }

    dialogue = []
    for i, b in enumerate(data.get("dialogue") or []):
        speaker = slugify(b.get("speaker", ""))
        if speaker not in characters:
            fail(f"dialogue[{i}]: speaker '{b.get('speaker')}' is not in characters")
        text = " ".join(str(b.get("text", "")).split())
        if not text:
            fail(f"dialogue[{i}]: empty text")
        listener = slugify(b.get("listener") or "")
        if listener not in characters or listener == speaker:
            listener = None
        pose = slugify(b.get("pose") or "neutral") or "neutral"
        if pose not in characters[speaker]["required_poses"]:
            characters[speaker]["required_poses"].append(pose)
        sfx = slugify(b.get("sfx") or "")
        if sfx == "none":
            sfx = ""
        if sfx and sfx not in SFX_LIBRARY:
            print(f"  ! dialogue[{i}]: sound effect '{sfx}' is not in sfx_library.json, dropping it")
            sfx = ""
        dialogue.append({"speaker": speaker, "listener": listener, "pose": pose, "text": text,
                         "emoji": str(b.get("emoji") or "").strip(),
                         "sfx": sfx, "sfx_at": "end" if b.get("sfx_at") == "end" else "start"})
    if not dialogue:
        fail("'dialogue' is empty")

    # Retention tuning: cold viewers drop off fast after ~30 seconds, so new stories aim
    # for 6-8 beats and 80 spoken words. Older, longer stories still validate and render —
    # this is a warning, not a failure.
    words = sum(len(b["text"].split()) for b in dialogue)
    if len(dialogue) > 8 or words > 80:
        print(f"  ! {len(dialogue)} beats / {words} spoken words: retention drops after ~30s, "
              "aim for 6-8 beats and 80 words")

    music = slugify(data.get("music") or "")
    if music == "none":
        music = ""
    if music and music not in MUSIC_LIBRARY:
        print(f"  ! music mood '{music}' is not in music_library.json, dropping it")
        music = ""
    tags = [slugify(t).replace("_", "") for t in (data.get("hashtags") or [])]

    return {
        "theme_slug": slugify(data.get("theme_slug") or "untitled") or "untitled",
        "slug": slugify(data.get("slug") or ""),
        "title": " ".join(str(data.get("title") or "").split()),
        "description": str(data.get("description") or "").strip(),
        "hashtags": [t for t in dict.fromkeys(tags) if t],
        "music": music,
        "hook": " ".join(str(data.get("hook", "")).split()),
        "bg_scene_prompt": str(data.get("bg_scene_prompt") or "simple shop interior with a counter"),
        "characters": characters,
        "dialogue": dialogue,
    }


SYSTEM = """You write and stage viral 9:16 stick-figure dialogue YouTube Shorts in the \
"malicious compliance / retail story" genre. You design the whole production: the cast, how \
each character looks, where they stand, which poses the artist has to draw, and the dialogue.

Story
- 6 to 8 beats and no more than 80 spoken words in total, so the video lands at 20-30 \
seconds. Retention falls off fast after ~30 seconds, so every beat has to earn its place.
- Beat 1 IS the hook: the single most shocking or conflict-heavy line of the story, spoken \
by a character. No setup, no greeting, no exposition before it. The `hook` banner text says \
the same thing as beat 1, not a separate teaser.
- Every beat after the first either escalates the conflict or lands a joke. Cut any beat \
that only sets up the next one.
- The final beat is the most shareable line in the story — something a viewer would quote or \
send to a friend (a threat, a twist, a dare). End on the punchline; no wrap-up beat after \
the payoff.
- Each beat is one or two short, punchy spoken sentences, 14 words at most. No narration or \
stage directions.
- Use as many characters as the story needs (2 to 5). Bring a third or fourth character in \
only when their entrance changes the scene (a manager is called, a bystander weighs in).
- Fictional people and businesses only. No real brands or real people.

Cast
- Character ids are short snake_case roles ("customer", "teller", "manager").
- visual_desc describes a 2D stick-figure design an illustrator can draw consistently: round \
white head, thin black stick limbs, plus hair, headwear, outfit colours and one or two \
accessories that make this character recognisable at a glance. Never mention the mouth, and \
never use green in the design (art is produced on a green screen).
- stage_side is the side of the frame the character normally stands on; they face inward. Put \
the two leads on opposite sides. Give every character a different voice that fits them.
- required_poses lists every pose slug that character uses in the dialogue, always starting \
with "neutral". A pose slug is snake_case body language plus expression, e.g. "smug", \
"pointing_angry", "facepalm", "shocked", "arms_crossed", "nervous_sweat", "holding_papers", \
"laughing", "deadpan". Each new pose costs an image generation, so reuse a character's poses \
across beats: 2 to 4 poses per character is right, and change pose when the emotion changes.

Beats
- Only two characters are on screen at once. "listener" is who the speaker is talking to; \
they stand on the opposite side. When a new character joins, the one who is neither speaker \
nor listener slides out.
- "pose" must be one of the speaker's required_poses.
- "emoji" is exactly one simple emoji (no skin tones, no joined sequences).
- "sfx" is a sound effect for the beat, or "none". Sound effects are seasoning: use one on \
roughly a third of the beats, where it sharpens a reaction, a reveal, a prop or the punchline, \
and leave the rest "none". Never repeat the same cue on consecutive beats. "sfx_at" is "start" \
when the sound sets up or accompanies the line (a gasp, a bell, coins) and "end" when it is \
the reaction to the line (a record scratch after an absurd demand, a rimshot after the joke). \
A whoosh is added automatically when a character enters, so do not use "whoosh" for entrances. \
Available cues:
{sfx_menu}

Other fields
- music: the background-music mood that fits the story, or "none". Moods:
{music_menu}
- title: the YouTube title, under 60 characters, written to make someone stop scrolling. \
No hashtags, no clickbait the video does not pay off. The pipeline appends the channel \
hashtags to the title automatically, so never put hashtags in the title yourself.
- description: one or two sentences for the YouTube description that tease the story \
without giving away the ending.
- hashtags: 4 to 6 lowercase tags without the # sign, starting with "shorts".
- hook: top banner, under 50 characters, curiosity-driven, no hashtags. It says the same \
thing as beat 1 — it is not a separate teaser.
- theme_slug: snake_case name for the setting (it names the asset cache folder).
- bg_scene_prompt: a flat 2D vector cartoon background for a vertical frame with no people, \
describing the room, its key props and its colour palette (no green)."""


def write_story(topic, theme=None, existing_cast=None):
    """Ask Claude for a story. Returns a validated story dict."""
    import anthropic
    from pydantic import BaseModel, Field

    Voice = Literal[tuple(VOICES)]

    class Character(BaseModel):
        id: str = Field(description="snake_case character id")
        name: str
        visual_desc: str
        stage_side: Literal["left", "right"]
        voice: Voice
        required_poses: List[str]

    Sfx = Literal[tuple(["none"] + list(SFX_LIBRARY))]

    class Beat(BaseModel):
        speaker: str = Field(description="character id")
        listener: str = Field(description="character id of who they are talking to")
        pose: str
        text: str
        emoji: str
        sfx: Sfx
        sfx_at: Literal["start", "end"]

    Music = Literal[tuple(["none"] + list(MUSIC_LIBRARY))]

    class Story(BaseModel):
        theme_slug: str
        title: str
        description: str
        hashtags: List[str]
        music: Music
        hook: str
        bg_scene_prompt: str
        characters: List[Character]
        dialogue: List[Beat]

    prompt = f"Write a Short about this topic:\n\n{topic}\n"
    if theme:
        prompt += f"\nSetting / theme: {theme}. Use \"{slugify(theme)}\" as theme_slug.\n"
    if existing_cast:
        prompt += ("\nThese characters already have finished artwork for this theme. Reuse them, with the "
                   "same id, visual_desc and stage_side, wherever they fit the story, and prefer the poses "
                   "they already have. Add new characters or poses only when the story needs them:\n"
                   + json.dumps(existing_cast, indent=2, ensure_ascii=False) + "\n")

    try:
        client = anthropic.Anthropic()
        print(f"Writing story with {CLAUDE_MODEL}...")
        response = client.beta.messages.parse(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            system=SYSTEM.replace("{sfx_menu}", "\n".join(
                f'  "{cue}": {info["use"]}' for cue, info in SFX_LIBRARY.items())
            ).replace("{music_menu}", "\n".join(
                f'  "{mood}": {info["use"]}' for mood, info in MUSIC_LIBRARY.items())),
            messages=[{"role": "user", "content": prompt}],
            output_format=Story,
            output_config={"effort": "medium"},
            # If a safety classifier declines, the API re-runs the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError:
        sys.exit("Claude rejected the credentials. Set ANTHROPIC_API_KEY (or run `ant auth login`).")
    except anthropic.RateLimitError:
        sys.exit("Claude rate limit hit. Wait a minute and run again.")
    except anthropic.APIStatusError as err:
        sys.exit(f"Claude API error {err.status_code}: {err.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Claude API. Check your connection.")
    except anthropic.AnthropicError as err:  # e.g. no credentials configured at all
        sys.exit(f"Claude client error: {err}\nSet ANTHROPIC_API_KEY (or run `ant auth login`).")

    if response.stop_reason == "refusal":
        sys.exit("Claude declined to write this story. Try rewording the topic.")
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        sys.exit(f"Claude did not return a complete story (stop_reason={response.stop_reason}).")
    return validate_story(response.parsed_output.model_dump())

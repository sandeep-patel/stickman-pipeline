#!/usr/bin/env python3
"""Per-pose asset cache + consistency engine.

    assets/_shared/mouth_{closed,open_small,open_wide,smirk,frown}.png   120x80 RGBA
    assets/_shared/mouth_rh_{A..H}.png                                   120x80 RGBA (Rhubarb shapes)
    assets/{theme_slug}/bg_scene.png                                     1080x1920 RGB
    assets/{theme_slug}/{char_id}_{pose}.png                             720x1000 RGBA
    assets/{theme_slug}/manifest.json                                    cast + mouth anchors

Every file is checked individually: only the PNGs a story needs and that are not
on disk yet get generated. With GEMINI_API_KEY set they come from the Gemini image
model (neutral first, then each missing pose with the neutral as the reference
image); without a key, or with offline=True, placeholder_art.py draws them.

Either way each character image arrives on solid #00FF00 and goes through:
chroma-key + green despill -> head detection -> scale to the neutral's head size ->
paste onto a 720x1000 canvas with the head centred on x=360 and feet at y=980.
The detected mouth anchor is stored per sprite in manifest.json; if a mouth lands
in the wrong place on one pose, edit that one "mouth": [x, y] entry.

To use your own art, drop a 720x1000 transparent PNG at the path above (head
centred on x=360, feet at y=980, no mouth) and add/adjust its manifest entry.

    python asset_manager.py story.json [--offline]
    python asset_manager.py --reanchor [theme ...]     # recompute mouth anchors from the PNGs
"""
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import placeholder_art

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SHARED = ASSETS / "_shared"



def load_env(path=ROOT / ".env"):
    """Read KEY=value lines from .env into the environment (real env vars win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key and value:
            os.environ.setdefault(key, value)


load_env()
IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
SPRITE_W, SPRITE_H = 720, 1000
HEAD_X, FEET_Y = 360, 980
BODY_H = 840                    # neutral pose is scaled to this height
MOUTHS = ("closed", "open_small", "open_wide", "smirk", "frown",
          "rh_A", "rh_B", "rh_C", "rh_D", "rh_E", "rh_F", "rh_G", "rh_H")   # rh_* = Rhubarb phoneme shapes

STYLE = ("Flat 2D vector cartoon in the style of viral stick-figure story animations: "
         "thick uniform black outlines, flat solid colours, no gradients, no shading, no texture.")


# ---------------------------------------------------------------------------
# Chroma key + geometry
# ---------------------------------------------------------------------------
def chroma_key(img, lo=0.10, hi=0.42):
    """#00FF00-ish background -> transparent RGBA, with edge green-despill."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    other = np.maximum(r, b)
    greenness = g - other                       # > 0 only where green dominates
    alpha = 1.0 - np.clip((greenness - lo) / (hi - lo), 0.0, 1.0)
    g = np.where(greenness > 0, other, g)       # despill: clamp green to the other channels
    out = np.dstack([r, g, b, alpha])
    return Image.fromarray((out * 255).round().astype(np.uint8), "RGBA")


def find_head(rgba):
    """(cx, cy, radius) of the fattest blob in the top part of the figure - the head.

    Stick limbs are thin, so repeatedly eroding the silhouette leaves the head last.
    """
    alpha = rgba.getchannel("A")
    box = alpha.point(lambda v: 255 if v > 128 else 0).getbbox()
    if not box:
        return None
    k = 4
    small = alpha.resize((rgba.width // k, rgba.height // k), Image.BILINEAR).point(lambda v: 255 if v > 128 else 0)
    top, bottom = box[1] // k, box[3] // k
    limit = top + int((bottom - top) * 0.45)
    mask = np.array(small)
    mask[limit:, :] = 0
    cur = Image.fromarray(mask)
    last, steps = np.array(cur), 0
    while True:
        nxt = cur.filter(ImageFilter.MinFilter(3))
        arr = np.array(nxt)
        if not arr.any():
            break
        cur, last, steps = nxt, arr, steps + 1
        if steps > 200:
            break
    ys, xs = np.nonzero(last)
    if not len(xs):
        return None
    cx, cy = float(xs.mean() * k), float(ys.mean() * k)
    # exact radius: distance from that centre to the nearest transparent pixel
    reach = (steps + 2) * k * 2
    x0, y0 = max(0, int(cx - reach)), max(0, int(cy - reach))
    window = np.asarray(alpha.crop((x0, y0, int(cx + reach), int(cy + reach)))) < 128
    wy, wx = np.nonzero(window)
    if len(wx):
        radius = float(np.sqrt(((wx + x0 - cx) ** 2 + (wy + y0 - cy) ** 2).min()))
    else:
        radius = (steps + 1) * k * 1.414
    return cx, cy, max(20.0, radius)


def normalise(rgba, head_r=None):
    """Place a keyed figure on the standard canvas: head on x=360, feet on y=980.

    The neutral pose (head_r=None) is scaled to BODY_H tall. Every other pose is
    scaled so its head is the same size as the neutral's, which keeps the
    character the same size however far the arms reach.
    """
    box = rgba.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox()
    if not box:
        raise ValueError("image is empty after chroma key")
    fig = rgba.crop(box)
    head = find_head(fig) or (fig.width / 2, fig.height * 0.12, fig.height * 0.11)
    scale = BODY_H / fig.height if head_r is None else head_r / head[2]
    fig = fig.resize((max(1, round(fig.width * scale)), max(1, round(fig.height * scale))), Image.LANCZOS)
    head = tuple(v * scale for v in head)
    canvas = Image.new("RGBA", (SPRITE_W, SPRITE_H), (0, 0, 0, 0))
    ox, oy = round(HEAD_X - head[0]), FEET_Y - fig.height
    canvas.alpha_composite(fig, (max(ox, 0), max(oy, 0)), (max(-ox, 0), max(-oy, 0)))
    return canvas, (head[0] + ox, head[1] + oy, head[2])


def find_face(rgba, head):
    """(x0, y0, x1, y1, eyes_x) for the visible face: the largest patch of light skin near the head.

    Hair, hats and ponytails are part of the head blob but not of the face, so the mouth is
    placed from this box (its width and its chin) and not from the head centre. eyes_x is the
    horizontal centre of the features drawn inside the face (eyes, brows, glasses), or None.
    It shows which way the head is really turned, whatever the prompt asked for.
    """
    cx, cy, r = head
    k = 2
    x0, y0 = max(0, int(cx - 1.7 * r)), max(0, int(cy - 1.7 * r))
    x1, y1 = min(rgba.width, int(cx + 1.7 * r)), min(rgba.height, int(cy + 1.7 * r))
    win = rgba.crop((x0, y0, x1, y1))
    win = np.asarray(win.resize((max(1, win.width // k), max(1, win.height // k)), Image.BILINEAR)).astype(np.int16)
    lo, hi = win[..., :3].min(axis=2), win[..., :3].max(axis=2)
    skin = (win[..., 3] > 200) & (lo > 190) & (hi - lo < 62)      # white, or the pale flush of an angry face
    seen = np.zeros_like(skin, dtype=bool)
    best = None
    h, w = skin.shape
    for sy, sx in zip(*np.nonzero(skin)):
        if seen[sy, sx]:
            continue
        stack, seen[sy, sx] = [(sy, sx)], True
        n, bx0, by0, bx1, by1 = 0, sx, sy, sx, sy
        members = []
        while stack:
            y, x = stack.pop()
            n += 1
            members.append((y, x))
            bx0, by0, bx1, by1 = min(bx0, x), min(by0, y), max(bx1, x), max(by1, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and skin[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if best is None or n > best[0]:
            best = (n, bx0, by0, bx1, by1, members)
    if best is None or best[0] * k * k < 0.25 * r * r:   # no real face found (e.g. a mask or a dark head)
        return None
    _, bx0, by0, bx1, by1, members = best

    # features inside the face = pixels that are not skin but have skin on all four sides
    face = np.zeros_like(skin)
    ys, xs = zip(*members)
    face[list(ys), list(xs)] = True
    box = face[by0:by1 + 1, bx0:bx1 + 1]
    left = np.maximum.accumulate(box, axis=1)
    right = np.maximum.accumulate(box[:, ::-1], axis=1)[:, ::-1]
    up = np.maximum.accumulate(box, axis=0)
    down = np.maximum.accumulate(box[::-1], axis=0)[::-1]
    inside = ~box & left & right & up & down
    inside[int(box.shape[0] * 0.72):] = False            # ignore anything drawn in the mouth/chin area
    eyes_x = None
    if inside.sum() >= 6:
        eyes_x = x0 + (bx0 + float(np.nonzero(inside)[1].mean()) + 0.5) * k
    return x0 + bx0 * k, y0 + by0 * k, x0 + (bx1 + 1) * k, y0 + (by1 + 1) * k, eyes_x


def mouth_anchor(head, faces, rgba=None):
    """Mouth position, head radius for scaling the mouth, and which way this sprite really faces.

    `faces` is the direction the character was asked to face; it is only the fallback.
    """
    direction = 1 if faces == "right" else -1
    face = find_face(rgba, head) if rgba is not None else None
    if face:
        half = (face[2] - face[0]) / 2                       # half the face width
        centre = (face[0] + face[2]) / 2
        x = centre + direction * 0.30 * half
        if face[4] is not None:
            offset = (face[4] - centre) / half               # where the eyes sit across the face, -1..1
            if abs(offset) > 0.08:                           # clearly turned: trust the drawing
                faces = "right" if offset > 0 else "left"
            x = centre + max(-0.45, min(0.45, offset)) * half   # the mouth goes under the eyes
        return {"mouth": [round(x), round(face[3] - 0.42 * half)],   # measured up from the chin
                "head_r": round(half * 1.08), "faces": faces}
    cx, cy, r = head
    return {"mouth": [round(cx + direction * 0.40 * r), round(cy + 0.58 * r)], "head_r": round(r), "faces": faces}


def reanchor(slug):
    """Recompute every sprite's mouth anchor in a theme from its PNG (overwrites hand edits)."""
    manifest = load_manifest(slug)
    for name in sorted(manifest["sprites"]):
        path = theme_dir(slug) / name
        cid = next((c for c in sorted(manifest["characters"], key=len, reverse=True) if name.startswith(c + "_")), None)
        if not path.exists() or cid is None:
            continue
        img = Image.open(path).convert("RGBA")
        head = find_head(img) or (HEAD_X, 190, 95)
        manifest["sprites"][name] = mouth_anchor(head, manifest["characters"][cid]["faces"], img)
    save_manifest(slug, manifest)
    print(f"  re-anchored {len(manifest['sprites'])} sprites in assets/{slug}/")


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------
class Gemini:
    def __init__(self, key):
        from google import genai
        from google.genai import types
        self.client, self.types = genai.Client(api_key=key), types

    def image(self, prompt, reference=None, aspect="3:4"):
        contents = [prompt] if reference is None else [prompt, reference]
        last_err = None
        for attempt in range(4):   # the image endpoint returns the odd 503/429 or an empty reply
            if attempt:
                time.sleep(4 * attempt)
            try:
                resp = self.client.models.generate_content(
                    model=IMAGE_MODEL, contents=contents,
                    config=self.types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=self.types.ImageConfig(aspect_ratio=aspect)))
            except Exception as err:
                last_err = err
                if not any(code in str(err) for code in ("503", "429", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    raise
                continue
            for cand in resp.candidates or []:
                for part in (cand.content.parts if cand.content else None) or []:
                    if part.inline_data and part.inline_data.data:
                        return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
            last_err = RuntimeError("Gemini returned no image")
        raise last_err


def neutral_prompt(char, faces):
    return (f"{STYLE}\nDraw ONE full-body stick-figure character: {char['visual_desc']}\n"
            f"- Round white head, simple dot eyes and eyebrows, thin black stick limbs.\n"
            f"- NO MOUTH and no nose: leave the lower half of the face completely blank white "
            f"(a mouth is added later for lip-sync).\n"
            f"- Standing upright in a relaxed neutral pose, arms at the sides, body and face turned to "
            f"face the {faces.upper()} side of the image (three-quarter view).\n"
            f"- Whole figure visible head to feet, centred, filling about 85% of the image height.\n"
            f"- Background: one solid, perfectly flat pure chroma-key green (#00FF00). No floor, no shadow, "
            f"no props behind the character, no text, no border. Do not use green anywhere on the character.")


def pose_prompt(char, pose, faces):
    return (f"{STYLE}\nThe attached image is the reference character. Redraw this EXACT same character "
            f"in a new pose: \"{pose.replace('_', ' ')}\".\n"
            f"- Change only the body posture, arm and hand gesture, and the eyes/eyebrows so they clearly "
            f"read as \"{pose.replace('_', ' ')}\". Exaggerate the body language.\n"
            f"- Keep the same outfit, colours, accessories, line weight, head size, body proportions and "
            f"overall size in the frame. Still facing the {faces.upper()} side.\n"
            f"- Still NO MOUTH and no nose: the lower half of the face stays completely blank. Keep hands "
            f"and props away from the mouth and chin (a hand may cover the eyes or forehead, never the "
            f"lower face).\n"
            f"- Same solid flat pure chroma-key green (#00FF00) background. No shadow, no text, no extra "
            f"characters. Whole figure visible head to feet.")


def background_prompt(story):
    return (f"{STYLE}\n9:16 vertical background scene, NO people or characters: {story['bg_scene_prompt']}\n"
            f"Composition: straight-on side view. The floor fills the bottom 28% of the image with a clear "
            f"horizontal floor line. The top quarter is plain wall with nothing important (a title banner "
            f"covers it). Keep the left and right thirds clear at standing height so characters can be "
            f"placed there; put props in the centre and on the walls. No text or lettering.")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def theme_dir(slug):
    return ASSETS / slug


def load_manifest(slug):
    path = theme_dir(slug) / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"characters": {}, "sprites": {}}


def save_manifest(slug, manifest):
    (theme_dir(slug) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def ensure_mouths():
    SHARED.mkdir(parents=True, exist_ok=True)
    if all((SHARED / f"mouth_{m}.png").exists() for m in MOUTHS):
        return
    for name, img in placeholder_art.draw_mouths().items():
        img.save(SHARED / f"mouth_{name}.png")
    print(f"  + mouth sprites -> assets/_shared/ ({len(MOUTHS)} files)")


def missing_assets(story):
    """Files this story needs that are not cached yet (what a run would have to generate)."""
    folder = theme_dir(story["theme_slug"])
    needed = ["bg_scene.png"] + [f"{cid}_{pose}.png" for cid, c in story["characters"].items()
                                 for pose in c["required_poses"]]
    return [name for name in needed if not (folder / name).exists()]


def ensure_assets(story, offline=False):
    """Create whatever this story needs that is not cached yet. Returns the manifest."""
    slug = story["theme_slug"]
    folder = theme_dir(slug)
    folder.mkdir(parents=True, exist_ok=True)
    ensure_mouths()
    manifest = load_manifest(slug)

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gemini = None
    if not offline and key:
        gemini = Gemini(key)
    elif not offline:
        print("  ! GEMINI_API_KEY not set: drawing placeholder art for anything missing")
    made = reused = 0

    # background
    bg_path = folder / "bg_scene.png"
    if bg_path.exists():
        reused += 1
    else:
        img = None
        if gemini:
            try:
                print("  + bg_scene.png (Gemini)")
                img = ImageOps.fit(gemini.image(background_prompt(story), aspect="9:16"), (1080, 1920), Image.LANCZOS)
            except Exception as err:
                print(f"  ! background generation failed ({err}); using a placeholder")
        if img is None:
            print("  + bg_scene.png (placeholder)")
            img = placeholder_art.draw_background(slug)
        img.save(bg_path)
        made += 1

    # characters: neutral anchor first, then every other required pose
    for index, (cid, char) in enumerate(story["characters"].items()):
        meta = manifest["characters"].setdefault(cid, {})
        meta.setdefault("faces", "right" if char["stage_side"] == "left" else "left")
        meta.setdefault("source", "gemini" if gemini else "placeholder")
        meta.update(name=char["name"], visual_desc=char["visual_desc"], voice=char["voice"],
                    stage_side=char["stage_side"])
        faces = meta["faces"]
        use_gemini = gemini if meta["source"] == "gemini" else None  # never mix styles within a character
        poses = ["neutral"] + [p for p in char["required_poses"] if p != "neutral"]
        reference = None
        for pose in poses:
            name = f"{cid}_{pose}.png"
            path = folder / name
            if path.exists():
                reused += 1
                if name not in manifest["sprites"]:  # hand-made art: detect its anchor once
                    art = Image.open(path).convert("RGBA")
                    manifest["sprites"][name] = mouth_anchor(find_head(art) or (HEAD_X, 190, 95), faces, art)
                continue
            try:
                if use_gemini and pose == "neutral":
                    raw = use_gemini.image(neutral_prompt(char, faces))
                elif use_gemini:
                    if reference is None:  # re-create the green-backed reference from the cached neutral
                        neutral = Image.open(folder / f"{cid}_neutral.png").convert("RGBA")
                        reference = Image.new("RGB", neutral.size, (0, 255, 0))
                        reference.paste(neutral, (0, 0), neutral)
                    raw = use_gemini.image(pose_prompt(char, pose, faces), reference=reference)
                else:
                    raw = placeholder_art.draw_character(cid, char["visual_desc"], pose, index, faces)
                sprite, head = normalise(chroma_key(raw), None if pose == "neutral" else meta.get("head_r"))
            except Exception as err:
                if pose == "neutral":
                    raise SystemExit(f"Could not create {name}: {err}")
                print(f"  ! {name} failed ({err}); the neutral pose will stand in for it this run")
                continue
            if pose == "neutral":
                meta["head_r"] = round(head[2], 1)
            sprite.save(path)
            manifest["sprites"][name] = mouth_anchor(head, faces, sprite)
            save_manifest(slug, manifest)  # after every file, so an interrupted run keeps its progress
            made += 1
            print(f"  + {name} ({'Gemini' if use_gemini else 'placeholder'})")

    save_manifest(slug, manifest)
    print(f"  assets/{slug}/: {made} generated, {reused} reused from cache")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--reanchor":   # python asset_manager.py --reanchor [theme ...]
        for theme in sys.argv[2:] or sorted(p.name for p in ASSETS.iterdir() if (p / "manifest.json").exists()):
            reanchor(theme)
        sys.exit()
    from story import validate_story
    ensure_assets(validate_story(json.loads(Path(sys.argv[1]).read_text())), offline="--offline" in sys.argv)

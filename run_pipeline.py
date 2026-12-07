#!/usr/bin/env python3
"""Topic -> story (Claude) -> missing art only (Gemini) -> voiced, lip-synced Short (ffmpeg).

    python run_pipeline.py --demo --open
    python run_pipeline.py --topic "customer returns a 5 year old toaster" --theme "appliance store"
    python run_pipeline.py --story output/appliance_store_story.json      # re-render / hand-edited story

Keys:  ANTHROPIC_API_KEY for --topic,  GEMINI_API_KEY for generated art.
Without a Gemini key (or with --offline-art / --demo) placeholder stick figures are drawn locally.
"""
import argparse
import json
import subprocess
from pathlib import Path

import asset_manager
import build_short
import story as story_mod

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Generate a multi-character stick-figure Short.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--topic", help="what the story is about (written by Claude)")
    src.add_argument("--story", type=Path, help="render an existing story JSON")
    src.add_argument("--demo", action="store_true", help="bundled 4-character story, no API keys, placeholder art")
    ap.add_argument("--theme", help="setting, e.g. 'bank vault'. Stories with the same theme share cached art")
    ap.add_argument("--offline-art", action="store_true", help="draw placeholder art instead of calling Gemini")
    ap.add_argument("--open", action="store_true", help="open the video when finished")
    args = ap.parse_args()

    print("[1/3] Story")
    if args.topic:
        existing = None
        if args.theme:  # tell Claude which characters this theme already has art for
            manifest = asset_manager.load_manifest(story_mod.slugify(args.theme))
            sprites = manifest["sprites"]
            existing = [{"id": cid, "name": c.get("name"), "visual_desc": c.get("visual_desc"),
                         "stage_side": c.get("stage_side"),
                         "poses_already_drawn": sorted(n[len(cid) + 1:-4] for n in sprites if n.startswith(cid + "_"))}
                        for cid, c in manifest["characters"].items()] or None
        story = story_mod.write_story(args.topic, args.theme, existing)
        if args.theme:
            story["theme_slug"] = story_mod.slugify(args.theme)
        build_short.OUTPUT.mkdir(exist_ok=True)
        saved = build_short.OUTPUT / f"{story['theme_slug']}_story.json"
        saved.write_text(json.dumps(story, indent=2, ensure_ascii=False))
        print(f"  saved {saved.relative_to(ROOT)} (edit it and re-run with --story to tweak)")
    else:
        path = ROOT / "demo_story.json" if args.demo else args.story
        story = story_mod.validate_story(json.loads(path.read_text()))
    poses = sum(len(c["required_poses"]) for c in story["characters"].values())
    print(f"  \"{story['hook']}\"")
    print(f"  {len(story['characters'])} characters, {poses} poses, {len(story['dialogue'])} beats, "
          f"theme '{story['theme_slug']}'")

    print("[2/3] Assets")
    asset_manager.ensure_assets(story, offline=args.demo or args.offline_art)

    print("[3/3] Render")
    out = build_short.build(story)
    if args.open:
        subprocess.run(["open", str(out)])


if __name__ == "__main__":
    main()

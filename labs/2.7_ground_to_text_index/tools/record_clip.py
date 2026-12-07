"""Score five text queries against the four packet images with a real CLIP model.

Usage:  python3 tools/record_clip.py                      (rewrites the recording)
        python3 tools/record_clip.py --out my_clip.json   (your own copy)

This is an optional, ungraded step. It needs torch, transformers and Pillow,
which are deliberately not in requirements.txt, and it downloads about 600 MB of
model weights the first time. It runs on CPU. If the packages are missing it
prints SKIP and exits 0. A relative --out path is relative to the lab folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Optional

LAB = Path(__file__).resolve().parent.parent
MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
IMAGES = ("fig1", "fig2", "fig3", "fig4")
QUERIES = (
    "applications processed in August 2026",
    "applications processed in September 2026",
    "self-service kiosk in the lobby",
    "intake system architecture diagram",
    "evening shift staffing table",
)


def score_images() -> tuple[list[list[float]], str]:
    """Cosine similarity of every query with every image, rounded to 4 places."""
    # Without this, some transformers versions also download a second copy of the
    # weights (safetensors) in the background and delay the script's exit.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
    # Imported here so that a machine without them gets a SKIP, not a crash.
    # pylint: disable=import-outside-toplevel
    import torch
    import transformers
    from PIL import Image

    manifest = json.loads((LAB / "data" / "manifest.json").read_text(encoding="utf-8"))
    paths = {a["asset_id"]: LAB / a["path"] for a in manifest if a["kind"] == "image"}
    images = [Image.open(paths[i]).convert("RGB") for i in IMAGES]
    # Downloads are pinned to the full commit hash in REVISION. Bandit's B615 does
    # not follow a constant, hence the two markers below.
    model = transformers.CLIPModel.from_pretrained(  # nosec B615
        MODEL, revision=REVISION
    )
    processor = transformers.CLIPProcessor.from_pretrained(  # nosec B615
        MODEL, revision=REVISION
    )
    model.eval()
    inputs = processor(
        text=list(QUERIES), images=images, return_tensors="pt", padding=True
    )
    with torch.no_grad():
        out = model(**inputs)
    text = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
    image = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
    cosines = (text @ image.T).tolist()
    return [[round(x, 4) for x in row] for row in cosines], transformers.__version__


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Record CLIP cosine scores.")
    parser.add_argument("--out", default="data/recorded/clip_scores.json")
    args = parser.parse_args(argv)
    try:
        scores, version = score_images()
    except ImportError as exc:
        print(f"SKIP: CLIP needs torch, transformers and Pillow ({exc}).")
        return 0
    record = {
        "producer": f"recorded: real model output, CPU, transformers {version}",
        "model": MODEL,
        "revision": REVISION,
        "recorded_on": date.today().isoformat(),
        "queries": list(QUERIES),
        "assets": list(IMAGES),
        "scores": scores,
    }
    out = LAB / args.out  # an absolute --out stays absolute
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    for query, row in zip(QUERIES, scores):
        best = IMAGES[row.index(max(row))]
        print(f"  top image for {query!r}: {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate the repository's social preview image (1280 x 640 PNG).

    pip install "pillow>=10.1"
    python scripts/make_social_preview.py            # writes docs/social-preview.png

Numbers are read from results/leakage_check.json (written by scripts/leakage_check.py).
GitHub has no API for social previews: upload the PNG under Settings > General > Social preview.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "social-preview.png"
W, H, PAD = 1280, 640, 80
NAVY, WHITE, SLATE, AMBER = "#0F4C81", "#FFFFFF", "#C9D6E3", "#D3831A"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"] if bold else ["Inter-Regular.otf", "DejaVuSans.ttf"]
    for name in names:
        for base in ("/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", ""):
            try:
                return ImageFont.truetype(str(Path(base) / name) if base else name, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def main() -> None:
    r = json.loads((ROOT / "results" / "leakage_check.json").read_text(encoding="utf-8"))
    before, after = r["original_split"], r["after_drop_duplicates"]
    img = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(img)
    d.rectangle((PAD, PAD, PAD + 96, PAD + 8), fill=AMBER)
    d.text((PAD, PAD + 36), "The Logistics Friction", font=font(72, bold=True), fill=WHITE)
    d.text((PAD, PAD + 136), "Late-delivery prediction on Olist orders: a 5-person team project", font=font(30), fill=SLATE)
    d.text((PAD, PAD + 182), "FastAPI and Streamlit demo, plus a reproducible leakage check", font=font(30), fill=SLATE)
    facts = [
        (f"{before['test_share_with_feature_vector_in_train']:.1%}", "of test rows also in train"),
        (f"{before['xgboost_pr_auc']:.3f}", "team XGBoost PR-AUC"),
        (f"{after['xgboost_pr_auc']:.3f}", "after removing duplicates"),
    ]
    x = PAD
    for value, label in facts:
        d.text((x, 410), value, font=font(60, bold=True), fill=WHITE)
        d.text((x, 486), label, font=font(26), fill=SLATE)
        x += 380
    foot = font(24)
    d.text((PAD, H - 56), "github.com/aloo7/The-Logistics-Friction", font=foot, fill=SLATE)
    d.text((W - PAD, H - 56), "fork of hiten4/The-Logistics-Friction", font=foot, fill=SLATE, anchor="ra")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)} ({W}x{H})")


if __name__ == "__main__":
    main()

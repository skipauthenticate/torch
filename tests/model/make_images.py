#!/usr/bin/env python3
"""Draws the test images of the model parity reference with images (reference-qwen4-ud-q6_k_xl-images.json) into
tests/model/images/ as gzip-compressed binary PPMs, sides multiples of 32 pixels so no resize touches them:

  - sign.ppm.gz (512 x 352, 176 tokens): a sign reading "TORCH 0.8" over three colored shapes;
  - chart.ppm.gz (320 x 512, 160 tokens, portrait): a bar chart of four labeled bars.

The committed files are what the reference was made from; drawing them again needs the same Pillow (10.2.0) and
DejaVu Sans Bold to give the same bytes. Needs Pillow.

  make_images.py [OUT_DIR]
"""
import gzip
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def sign():
    im = Image.new("RGB", (512, 352), (250, 248, 240))
    d = ImageDraw.Draw(im)
    d.rectangle((16, 16, 495, 135), fill=(20, 40, 90))
    d.text((256, 76), "TORCH 0.8", font=ImageFont.truetype(FONT, 64), fill=(255, 255, 255), anchor="mm")
    d.ellipse((40, 180, 170, 310), fill=(210, 40, 40))
    d.rectangle((200, 180, 330, 310), fill=(40, 90, 210))
    d.polygon([(425, 180), (360, 310), (490, 310)], fill=(40, 160, 70))
    return im


def chart():
    im = Image.new("RGB", (320, 512), (255, 255, 255))
    d = ImageDraw.Draw(im)
    small = ImageFont.truetype(FONT, 18)
    d.text((160, 24), "Apples sold", font=ImageFont.truetype(FONT, 24), fill=(0, 0, 0), anchor="mm")
    d.line((40, 440, 300, 440), fill=(0, 0, 0), width=2)
    for i, (day, value, color) in enumerate([("Mon", 12, (230, 120, 30)), ("Tue", 30, (60, 140, 220)),
                                             ("Wed", 21, (90, 180, 90)), ("Thu", 7, (200, 60, 120))]):
        x = 52 + i * 64
        top = 440 - value * 12
        d.rectangle((x, top, x + 44, 439), fill=color)
        d.text((x + 22, top - 14), str(value), font=small, fill=(0, 0, 0), anchor="mm")
        d.text((x + 22, 462), day, font=small, fill=(0, 0, 0), anchor="mm")
    return im


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "images"
    out.mkdir(parents=True, exist_ok=True)
    for name, im in [("sign", sign()), ("chart", chart())]:
        assert im.width % 32 == 0 and im.height % 32 == 0
        data = b"P6\n%d %d\n255\n" % im.size + im.tobytes()
        with gzip.GzipFile(out / f"{name}.ppm.gz", "wb", mtime=0) as f:
            f.write(data)
        print(f"{out / name}.ppm.gz: {im.width} x {im.height}, {(im.width // 32) * (im.height // 32)} tokens")


if __name__ == "__main__":
    main()

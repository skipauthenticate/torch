#!/usr/bin/env python3
"""Writes a picture as the binary PPM `torch run --image` and `torch vision` read: turned upright and resized as
torch_server resizes a request's image (server/torch_server/images.py), to at most --max-tokens tokens.

  prepare_image.py PICTURE OUT.ppm [--max-tokens 1024]

Prints the size and the image's token count. Needs Pillow.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from PIL import Image  # noqa: E402

from torch_server.images import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("picture")
    ap.add_argument("out")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    rgb, w, h = prepare(Image.open(a.picture), a.max_tokens)
    with open(a.out, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h) + rgb)
    print(f"{a.out}: {w} x {h} pixels, {(w // 32) * (h // 32)} tokens")


if __name__ == "__main__":
    main()

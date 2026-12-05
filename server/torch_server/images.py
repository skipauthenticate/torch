"""A request's images: a data URL's picture decoded, turned upright and resized as Qwen4's processor resizes it, to
RGB bytes the engine's vision encoder takes (sides that are multiples of 32 pixels, one token per 32 x 32 square).

The size is the processor's smart_resize: each side rounded to a multiple of 32, then scaled down to at most
max_tokens tokens or up to at least 64 (the model's preprocessor_config.json: 65,536 pixels), keeping the aspect
ratio; the resampling is PIL's bicubic, as Hugging Face's Qwen2VLImageProcessor does it."""
import base64
import binascii
import io
import math

from PIL import Image, ImageOps

FACTOR = 32  # pixels per token side: 16-pixel patches merged 2 x 2
MIN_PIXELS = 65536
FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
MAX_SOURCE_PIXELS = 64 << 20  # a picture's size before resizing; checked from its header, before it is decoded


class ImageError(ValueError):
    """An image a request cannot use; the message says why (HTTP 400)."""


def smart_resize(height, width, max_pixels, min_pixels=MIN_PIXELS, factor=FACTOR):
    """(height, width) of the resized image: Hugging Face's smart_resize for Qwen2-VL and its successors."""
    if max(height, width) / min(height, width) > 200:
        raise ImageError(f"An image's sides may differ by at most 200 times; this one is {width} x {height}.")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def prepare(image, max_tokens):
    """(rgb bytes, width, height) of a PIL image for the engine."""
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    h, w = smart_resize(image.height, image.width, max_tokens * FACTOR * FACTOR,
                        min(MIN_PIXELS, max_tokens * FACTOR * FACTOR))
    if (w, h) != image.size:
        image = image.resize((w, h), Image.Resampling.BICUBIC)
    return image.tobytes(), w, h


def from_bytes(data, max_tokens):
    """prepare() of an encoded picture (PNG, JPEG, WebP, GIF or BMP)."""
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)  # reads the header only
        too_big = image.width * image.height > MAX_SOURCE_PIXELS
        if not too_big:
            image.load()
    except Image.DecompressionBombError:
        too_big = True
    except Exception:  # noqa: BLE001 - PIL raises many kinds for a bad file
        raise ImageError("The image is not a PNG, JPEG, WebP, GIF or BMP picture the server can decode.") from None
    if too_big:
        raise ImageError(f"The image has more than {MAX_SOURCE_PIXELS >> 20} megapixels; send a smaller one.")
    return prepare(image, max_tokens)


def from_url(url, max_tokens):
    """prepare() of an image_url part's url: a data URL (data:image/...;base64,...). The server fetches nothing."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ImageError("An image_url must be a data URL (data:image/png;base64,...); the server does not fetch "
                         "images from the network.")
    header, sep, payload = url.partition(",")
    if not sep or not header.endswith(";base64"):
        raise ImageError("An image data URL must be base64-encoded (data:image/png;base64,...).")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("The image data URL is not valid base64.") from None
    return from_bytes(data, max_tokens)

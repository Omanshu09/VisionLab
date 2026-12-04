import base64
import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import MAX_IMAGE_EDGE, MAX_IMAGE_PIXELS

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
open_image = Image.open


class InvalidImageError(ValueError):
    pass


def decode_image(content: bytes) -> tuple[Image.Image, int, int]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with open_image(io.BytesIO(content)) as opened:
                if opened.format not in {"JPEG", "PNG", "WEBP"}:
                    raise InvalidImageError("Choose a JPEG, PNG or WebP image.")
                if opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise InvalidImageError("This image exceeds the 24 megapixel limit.")
                opened.seek(0)
                image = ImageOps.exif_transpose(opened).convert("RGB")
    except InvalidImageError:
        raise
    except Image.DecompressionBombError:
        raise InvalidImageError("This image exceeds the 24 megapixel limit.") from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise InvalidImageError("This file is not a valid supported image.") from None
    width, height = image.size
    scale = min(1.0, MAX_IMAGE_EDGE / max(width, height))
    if scale < 1:
        image.thumbnail((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    return image, width, height


def inference_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image, dtype=np.uint8)


def encode_preview(image: Image.Image) -> str:
    preview = image.copy()
    preview.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=86, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_mask(mask: np.ndarray, width: int, height: int, bbox: tuple[int, int, int, int] | None = None) -> str:
    image = Image.fromarray(mask.astype(np.uint8), mode="L")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.NEAREST)
    if bbox is not None:
        left, top, right, bottom = bbox
        image.paste(0, (0, 0, width, top))
        image.paste(0, (0, bottom, width, height))
        image.paste(0, (0, top, left, bottom))
        image.paste(0, (right, top, width, bottom))
    image = image.convert("P")
    image.putpalette([0, 0, 0, 255, 255, 255])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, bits=1, transparency=0)
    return base64.b64encode(buffer.getvalue()).decode("ascii")

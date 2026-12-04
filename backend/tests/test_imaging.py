import base64
import io

import numpy as np
import pytest
from PIL import Image

from app.imaging import InvalidImageError, decode_image, encode_mask


def test_decode_resizes_while_preserving_dimensions():
    buffer = io.BytesIO()
    Image.new("RGB", (1200, 600), "white").save(buffer, format="JPEG")
    image, width, height = decode_image(buffer.getvalue())
    assert (width, height) == (1200, 600)
    assert image.size == (512, 256)


def test_invalid_bytes_are_rejected():
    with pytest.raises(InvalidImageError):
        decode_image(b"invalid")


def test_images_over_the_pixel_limit_are_rejected_clearly():
    buffer = io.BytesIO()
    Image.new("1", (4900, 4900), 0).save(buffer, format="PNG")
    with pytest.raises(InvalidImageError, match="24 megapixel"):
        decode_image(buffer.getvalue())


def test_mask_is_a_transparent_png():
    encoded = encode_mask(np.array([[0, 1], [1, 0]], dtype=bool), 2, 2)
    image = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert image.format == "PNG"
    assert image.size == (2, 2)
    assert "transparency" in image.info
    alpha = np.asarray(image.convert("RGBA"))[..., 3]
    assert alpha.tolist() == [[0, 255], [255, 0]]


def test_mask_is_cropped_to_its_box_and_resized():
    mask = np.ones((2, 2), dtype=bool)
    encoded = encode_mask(mask, 8, 8, (2, 2, 6, 6))
    alpha = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGBA"))[..., 3]
    assert alpha.shape == (8, 8)
    assert alpha[2:6, 2:6].min() == 255
    assert alpha.sum() == 255 * 16

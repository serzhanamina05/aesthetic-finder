import pytest
from PIL import Image

from prepare_subset import resize_thumbnail


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ((1920, 1080), (640, 360)),
        ((1080, 1920), (360, 640)),
        ((320, 200), (320, 200)),
    ],
)
def test_resize_thumbnail_preserves_aspect_ratio_without_upscaling(original, expected):
    with Image.new("RGB", original) as image, resize_thumbnail(image) as thumbnail:
        assert thumbnail.size == expected
        assert image.size == original

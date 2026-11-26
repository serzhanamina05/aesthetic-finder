import json
import re

import numpy as np
import pytest
from PIL import Image

from embed import DIMENSION, palette_and_mood, unit_rows, write_outputs


def test_vectors_remain_unit_length_after_serialization(tmp_path):
    rng = np.random.default_rng(42)
    images = unit_rows(rng.normal(size=(2, DIMENSION)))
    captions = unit_rows(rng.normal(size=(2, DIMENSION)))
    write_outputs(tmp_path, [{"id": "z"}, {"id": "a"}], images, captions, truncated=1)

    public = tmp_path / "web" / "public" / "data"
    saved_images = np.fromfile(public / "image_embeddings.bin", dtype="<f2").reshape(2, DIMENSION)
    saved_captions = np.load(tmp_path / "data" / "caption_embeddings.npy", allow_pickle=False)
    np.testing.assert_allclose(np.linalg.norm(saved_images.astype("f4"), axis=1), 1, atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(saved_captions, axis=1), 1, atol=1e-6)
    assert not (public / "caption_embeddings.npy").exists()
    stats = json.loads((tmp_path / "data" / "caption_embedding_stats.json").read_text())
    assert stats["truncated_captions"] == 1


def test_index_ids_match_binary_rows(tmp_path):
    ids = ["zebra", "ant"]
    vectors = np.eye(2, DIMENSION, dtype=np.float32)
    write_outputs(tmp_path, [{"id": image_id} for image_id in ids], vectors, vectors, truncated=0)

    public = tmp_path / "web" / "public" / "data"
    index = json.loads((public / "image_index.json").read_text())
    saved = np.fromfile(public / "image_embeddings.bin", dtype="<f2").reshape(-1, index["dimension"])
    assert index["ids"] == ids == [item["id"] for item in index["items"]]
    np.testing.assert_array_equal(saved, vectors)


@pytest.mark.parametrize("colours", [["blue"], ["red", "blue", "green", "yellow", "white"]])
def test_palette_has_five_hex_colours(colours):
    with Image.new("RGB", (len(colours), 1)) as image:
        for x, colour in enumerate(colours):
            with Image.new("RGB", (1, 1), colour) as pixel:
                image.paste(pixel, (x, 0))
        palette, mood = palette_and_mood(image)
        assert (palette, mood) == palette_and_mood(image)

    assert len(palette) == 5
    assert all(re.fullmatch(r"#[0-9a-f]{6}", colour) for colour in palette)
    assert len(set(palette)) == len(colours)
    if colours == ["blue"]:
        assert mood == ["cool", "vivid", "dark"]

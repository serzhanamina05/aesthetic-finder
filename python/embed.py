"""Build CLIP vectors and thumbnail palettes from data/subset.jsonl.

Mood thresholds use the pixel-frequency-weighted CIE Lab cluster centres.
Warm means mean b* >= 0 (yellow side); cool means b* < 0 (blue side).
Vivid means mean cluster chroma sqrt(a*² + b*²) >= 25; otherwise muted.
Light means mean L* >= 55 on the 0–100 scale; otherwise dark.
These are thumbnail colour heuristics.
"""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageCms

MODEL = "ViT-B-32"
PRETRAINED = "openai"
CONTEXT_LENGTH = 77
DIMENSION = 512
PALETTE_SIZE = 5
REPO_ROOT = Path(__file__).resolve().parents[1]


def unit_rows(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    lengths = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("CLIP returned a zero or non-finite feature vector.")
    return features / lengths


@lru_cache(maxsize=1)
def lab_transforms() -> tuple:
    rgb = ImageCms.createProfile("sRGB")
    lab = ImageCms.createProfile("LAB")
    return (
        ImageCms.buildTransform(rgb, lab, "RGB", "LAB"),
        ImageCms.buildTransform(lab, rgb, "LAB", "RGB"),
    )


def palette_and_mood(image: Image.Image) -> tuple[list[str], list[str]]:
    """Return five sRGB hex colours, most common first, and three mood tags.

    Run Lloyd k-means with deterministic farthest-point initialization on
    at most 64 × 64 pixels. Repeat the dominant colour if fewer than five
    clusters are populated. Repeated entries do not affect the mood.
    """
    to_lab, to_rgb = lab_transforms()
    with image.convert("RGB") as small:
        small.thumbnail((64, 64), Image.Resampling.LANCZOS)
        with ImageCms.applyTransform(small, to_lab) as lab_image:
            packed = np.asarray(lab_image).reshape(-1, 3)
            pixels = packed.astype(np.float64)
            pixels[:, 0] *= 100 / 255
            pixels[:, 1:] = packed[:, 1:].view(np.int8)

    # Start with the pixel nearest the mean, then choose the pixel farthest
    # from its closest existing centre until there are five distinct seeds.
    first = np.argmin(np.sum((pixels - pixels.mean(axis=0)) ** 2, axis=1))
    seeds = [pixels[first]]
    while len(seeds) < PALETTE_SIZE:
        distance = np.sum((pixels[:, None, :] - np.array(seeds)) ** 2, axis=2).min(axis=1)
        farthest = np.argmax(distance)
        if distance[farthest] == 0:
            break
        seeds.append(pixels[farthest])

    centres = np.array(seeds)
    for _ in range(30):
        labels = np.sum((pixels[:, None, :] - centres) ** 2, axis=2).argmin(axis=1)
        counts = np.bincount(labels, minlength=len(centres))
        updated = centres.copy()
        for i in np.flatnonzero(counts):
            updated[i] = pixels[labels == i].mean(axis=0)
        if np.allclose(updated, centres, rtol=0, atol=1e-4):
            break
        centres = updated

    labels = np.sum((pixels[:, None, :] - centres) ** 2, axis=2).argmin(axis=1)
    counts = np.bincount(labels, minlength=len(centres))
    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] > 0]
    centres, counts = centres[order], counts[order]
    lightness, _, blue_yellow = np.average(centres, axis=0, weights=counts)
    chroma = np.average(np.linalg.norm(centres[:, 1:], axis=1), weights=counts)
    mood = [
        "warm" if blue_yellow >= 0 else "cool",
        "vivid" if chroma >= 25 else "muted",
        "light" if lightness >= 55 else "dark",
    ]

    encoded = np.empty(centres.shape, dtype=np.uint8)
    encoded[:, 0] = np.rint(centres[:, 0] * 255 / 100).astype(np.uint8)
    encoded[:, 1:] = np.rint(centres[:, 1:]).astype(np.int8).view(np.uint8)
    with Image.frombytes("LAB", (len(centres), 1), encoded.tobytes()) as swatch:
        with ImageCms.applyTransform(swatch, to_rgb) as rgb_swatch:
            palette = ["#{:02x}{:02x}{:02x}".format(*rgb) for rgb in rgb_swatch.getdata()]
    palette.extend([palette[0]] * (PALETTE_SIZE - len(palette)))
    return palette, mood


def load_manifest(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as manifest:
        for number, line in enumerate(manifest, start=1):
            row = json.loads(line)
            image_id = row.get("id")
            if not isinstance(image_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
                raise ValueError(f"Invalid image ID at {path}:{number}.")
            if image_id in seen or not isinstance(row.get("caption"), str):
                raise ValueError(f"Duplicate ID or invalid caption at {path}:{number}.")
            seen.add(image_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"No images in {path}.")
    return rows


def write_outputs(
    root: Path,
    items: list[dict],
    image_vectors: np.ndarray,
    caption_vectors: np.ndarray,
    truncated: int,
) -> None:
    shape = (len(items), DIMENSION)
    if image_vectors.shape != shape or caption_vectors.shape != shape:
        raise ValueError(f"Expected {shape} image and caption embedding matrices.")
    index = {
        "model": "OpenAI CLIP ViT-B/32",
        "dimension": DIMENSION,
        "dtype": "float16",
        "byte_order": "little",
        "ids": [item["id"] for item in items],
        "items": items,
        "credit": {
            "name": "Aesthetic-4K",
            "url": "https://huggingface.co/datasets/zhang0jhon/Aesthetic-4K",
        },
    }
    stats = {
        "captions": len(items),
        "truncated_captions": truncated,
        "context_length": CONTEXT_LENGTH,
    }
    public = root / "web" / "public" / "data"
    private = root / "data"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".embed-", dir=public) as pub_tmp:
        with TemporaryDirectory(prefix=".embed-", dir=private) as priv_tmp:
            binary = Path(pub_tmp) / "image_embeddings.bin"
            index_path = Path(pub_tmp) / "image_index.json"
            captions = Path(priv_tmp) / "caption_embeddings.npy"
            stats_path = Path(priv_tmp) / "caption_embedding_stats.json"
            # Headerless, contiguous rows in index.ids order.
            image_vectors.astype("<f2").tofile(binary)
            index_path.write_text(json.dumps(index, ensure_ascii=False) + "\n", encoding="utf-8")
            np.save(captions, caption_vectors.astype("<f4"), allow_pickle=False)
            stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
            for path in (captions, stats_path, binary, index_path):
                path.replace((private if path in (captions, stats_path) else public) / path.name)


def embed_subset(root: Path, batch_size: int, device: str) -> None:
    import open_clip
    import torch

    rows = load_manifest(root / "data" / "subset.jsonl")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL,
        pretrained=PRETRAINED,
        force_quick_gelu=True,
        device=device,
        cache_dir=str(root / ".cache" / "open_clip"),
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL)
    image_vectors = np.empty((len(rows), DIMENSION), dtype=np.float32)
    caption_vectors = np.empty_like(image_vectors)
    items = []
    truncated = 0

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images = []
            captions = [row["caption"] for row in batch]
            # OpenCLIP reserves two positions for start and end tokens.
            truncated += sum(len(tokenizer.encode(text)) + 2 > CONTEXT_LENGTH for text in captions)
            for row in batch:
                image_id = row["id"]
                thumbnail = f"thumbs/{image_id}.webp"
                with Image.open(root / "web" / "public" / thumbnail) as image:
                    with image.convert("RGB") as rgb:
                        images.append(preprocess(rgb))
                        palette, mood = palette_and_mood(rgb)
                items.append({**row, "thumbnail": thumbnail, "palette": palette, "mood": mood})

            image_features = model.encode_image(torch.stack(images).to(device))
            text_features = model.encode_text(tokenizer(captions, context_length=CONTEXT_LENGTH).to(device))
            end = start + len(batch)
            image_vectors[start:end] = unit_rows(image_features.float().cpu().numpy())
            caption_vectors[start:end] = unit_rows(text_features.float().cpu().numpy())
            print(f"Embedded {end}/{len(rows)} images and captions.", flush=True)

    write_outputs(root, items, image_vectors, caption_vectors, truncated)
    print(f"Truncated captions: {truncated}/{len(rows)}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda, or mps.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    embed_subset(REPO_ROOT, args.batch_size, args.device)


if __name__ == "__main__":
    main()

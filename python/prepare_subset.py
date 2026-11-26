"""Stream Aesthetic-4K train metadata and fetch only selected images."""

import argparse
import hashlib
import json
import random
import sys
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

DATASET = "zhang0jhon/Aesthetic-4K"
REVISION = "8c5d5cb8b94230ff897d87bf060451257d1c7bf8"
SEED = 42
LONG_EDGE = 640
QUALITY = 80
REPO_ROOT = Path(__file__).resolve().parents[1]


def resize_thumbnail(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and fit within 640 × 640 without upscaling."""
    thumbnail = ImageOps.exif_transpose(image)
    thumbnail.thumbnail((LONG_EDGE, LONG_EDGE), Image.Resampling.LANCZOS)
    return thumbnail.convert("RGB")


def encode_thumbnail(source: bytes) -> tuple[bytes, int, int]:
    with Image.open(BytesIO(source)) as image:
        width, height = image.size
        with resize_thumbnail(image) as thumbnail, BytesIO() as output:
            thumbnail.save(output, format="WEBP", quality=QUALITY)
            return output.getvalue(), width, height


def prepare_subset(count: int, root: Path) -> None:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    from requests import Session

    def dataset_url(filename: str) -> str:
        return hf_hub_url(DATASET, filename, repo_type="dataset", revision=REVISION)

    # Shuffle only metadata, so no image payloads enter the shuffle buffer.
    rows = list(load_dataset(
        "json",
        data_files={"train": dataset_url("train/metadata.jsonl")},
        split="train",
        streaming=True,
    ))
    if count > len(rows):
        raise ValueError(f"Requested {count} images from {len(rows)} metadata rows.")
    random.Random(SEED).shuffle(rows)

    thumbs_dir = root / "web" / "public" / "thumbs"
    manifest = root / "data" / "subset.jsonl"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    session = Session()
    headers = build_hf_headers()
    saved = total_bytes = skipped = 0
    # An incomplete run leaves the existing manifest and thumbnails in place.
    with session, TemporaryDirectory(prefix=".subset-", dir=root) as temp:
        staging = Path(temp)
        staged_manifest = staging / "subset.jsonl"
        with staged_manifest.open("w", encoding="utf-8") as output:
            for row in rows:
                source_path = PurePosixPath(row["file_name"])
                with session.get(
                    dataset_url(f"train/{source_path.as_posix()}"),
                    headers=headers,
                    timeout=(10, 90),
                    stream=True,
                ) as response:
                    if response.status_code in (404, 410):
                        print(f"Skipping missing image {source_path}", file=sys.stderr)
                        skipped += 1
                        continue
                    response.raise_for_status()
                    source = response.content

                try:
                    webp, width, height = encode_thumbnail(source)
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                    print(f"Skipping unreadable image {source_path}: {exc}", file=sys.stderr)
                    skipped += 1
                    continue
                finally:
                    del source

                image_id = hashlib.sha256(source_path.as_posix().encode("utf-8")).hexdigest()
                (staging / f"{image_id}.webp").write_bytes(webp)
                record = {"id": image_id, "caption": row["text"], "width": width, "height": height}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                saved += 1
                total_bytes += len(webp)
                if saved % 50 == 0:
                    print(f"Prepared {saved}/{count} thumbnails", file=sys.stderr)
                if saved == count:
                    break

        if saved < count:
            raise RuntimeError(f"Only {saved} readable images found. Requested {count}.")

        for thumbnail in staging.glob("*.webp"):
            thumbnail.replace(thumbs_dir / thumbnail.name)
        staged_manifest.replace(manifest)

    print(f"Saved {saved} thumbnails ({skipped} skipped).")
    print(f"Total thumbnail size: {total_bytes:,} bytes ({total_bytes / 2**20:.2f} MiB).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="Number of readable images (default: 1000).")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    prepare_subset(args.n, REPO_ROOT)


if __name__ == "__main__":
    main()

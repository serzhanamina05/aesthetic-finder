"""Export reference OpenCLIP text vectors for the browser parity check."""

import argparse
import json
import sys
from pathlib import Path

import open_clip
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from embed import CONTEXT_LENGTH, MODEL, PRETRAINED, unit_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/open_clip")
    args = parser.parse_args()
    queries = json.loads(Path(__file__).with_name("parity-queries.json").read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    model = open_clip.create_model(
        MODEL, pretrained=PRETRAINED, force_quick_gelu=True, device="cpu",
        cache_dir=str(args.cache_dir),
    ).eval()
    tokenizer = open_clip.get_tokenizer(MODEL)
    with torch.inference_mode():
        vectors = unit_rows(model.encode_text(tokenizer(queries, context_length=CONTEXT_LENGTH)).numpy())
    records = [
        {"query": query, "text_tokens": len(tokenizer.encode(query)), "vector": vector.tolist()}
        for query, vector in zip(queries, vectors, strict=True)
    ]
    args.output.write_text(json.dumps(records), encoding="utf-8")


if __name__ == "__main__":
    main()

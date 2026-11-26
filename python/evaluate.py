"""Evaluate OpenAI CLIP models on the same Aesthetic-4K thumbnails."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from embed import CONTEXT_LENGTH, MODEL, PRETRAINED, REPO_ROOT, load_manifest, unit_rows

MODELS = (MODEL, "ViT-B-16")
VIBE_COUNT = 40
TOP_K = 20
CAUSES = (
    "very_similar_images",
    "abstract_captions",
    "truncation",
    "other",
    "unreviewed",
)
CAPTION_PROTOCOL = (
    "GPT-4o-generated captions query their own image. CLIP truncates captions "
    "to 77 tokens including start and end tokens. Only the paired image counts as correct."
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def embed_for_evaluation(root, model_name, rows, queries, batch_size, device, threads):
    import open_clip
    import torch

    torch.set_num_threads(threads)
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=PRETRAINED,
        force_quick_gelu=True,
        device=device,
        cache_dir=str(root / ".cache/open_clip"),
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    size = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())

    def encode_batches(inputs, encode_batch):
        chunks = []
        elapsed = 0.0
        for start in range(0, len(inputs), batch_size):
            begin = perf_counter()
            features = encode_batch(inputs[start:start + batch_size])
            chunks.append(unit_rows(features.float().cpu().numpy()))
            elapsed += perf_counter() - begin
        return np.concatenate(chunks), elapsed

    def image_batch(batch):
        inputs = []
        for row in batch:
            with Image.open(root / "web/public/thumbs" / f'{row["id"]}.webp') as image:
                inputs.append(preprocess(image))
        return model.encode_image(torch.stack(inputs).to(device))

    def text_batch(batch):
        tokens = tokenizer(batch, context_length=CONTEXT_LENGTH).to(device)
        return model.encode_text(tokens)

    captions = [row["caption"] for row in rows]
    with torch.inference_mode():
        image_vectors, image_seconds = encode_batches(rows, image_batch)
        caption_vectors, caption_seconds = encode_batches(captions, text_batch)
        vibe_vectors, vibe_seconds = encode_batches([query["text"] for query in queries], text_batch)

    # Apply the same storage precision to both image indexes. Restore unit
    # norms before ranking so the dot product measures cosine similarity.
    stored = image_vectors.astype("<f2")
    retained = []
    for caption in captions:
        tokens = tokenizer.encode(caption)
        limit = CONTEXT_LENGTH - 2
        retained.append(tokenizer.decode(tokens[:limit]) if len(tokens) > limit else None)
    performance = {
        "image_encode_seconds": image_seconds,
        "images_per_second": len(rows) / image_seconds,
        "caption_encode_seconds": caption_seconds,
        "vibe_encode_seconds": vibe_seconds,
        "model_parameter_bytes": size,
        "image_index_bytes": stored.nbytes,
        "embedding_dimension": stored.shape[1],
    }
    return unit_rows(stored), caption_vectors, vibe_vectors, retained, performance


def caption_retrieval(images, captions, rows, retained):
    order = np.argsort(-(captions @ images.T), axis=1, kind="stable")
    ranks = np.argmax(order == np.arange(len(rows))[:, None], axis=1) + 1
    metrics = {f"recall_at_{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)}
    metrics.update(
        median_rank=float(np.median(ranks)),
        truncated_captions=sum(prefix is not None for prefix in retained),
    )

    worst = []
    for i in np.argsort(-ranks, kind="stable"):
        if ranks[i] == 1 or len(worst) == TOP_K:
            break
        worst.append({
            "id": rows[i]["id"],
            "caption": rows[i]["caption"],
            "rank": int(ranks[i]),
            "top_result_id": rows[order[i, 0]]["id"],
            "top_result_caption": rows[order[i, 0]]["caption"],
            "truncated": retained[i] is not None,
            "retained_caption": retained[i],
        })
    return metrics, worst


def vibe_retrieval(images, vibe_vectors, rows, queries):
    order = np.argsort(-(vibe_vectors @ images.T), axis=1, kind="stable")[:, :TOP_K]
    return {
        query["id"]: [rows[i]["id"] for i in result]
        for query, result in zip(queries, order, strict=True)
    }


def run_benchmark(root, args):
    manifest = root / "data/subset.jsonl"
    rows = load_manifest(manifest)
    if len(rows) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} images, found {len(rows)} in {manifest}.")
    if len(rows) < TOP_K:
        raise ValueError(f"Evaluation requires at least {TOP_K} images.")
    queries = read_json(root / "data/vibe_queries.json")
    if len(queries) != VIBE_COUNT or len({query["id"] for query in queries}) != VIBE_COUNT:
        raise ValueError(f"Expected {VIBE_COUNT} distinct vibe query IDs.")
    if any(not isinstance(query["text"], str) or not query["text"].strip() for query in queries):
        raise ValueError("Each vibe query needs non-empty text.")

    import open_clip
    import torch

    run = {
        "image_count": len(rows),
        "subset_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "vibe_queries": queries,
        "environment": {
            "device": args.device,
            "device_name": (
                torch.cuda.get_device_name(args.device)
                if args.device.startswith("cuda") else platform.processor() or platform.machine()
            ),
            "batch_size": args.batch_size,
            "cpu_threads": args.threads,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "open_clip": open_clip.__version__,
        },
        "models": {},
    }
    for model_name in MODELS:
        print(f"Evaluating {model_name}...", flush=True)
        images, captions, vibes, retained, performance = embed_for_evaluation(
            root, model_name, rows, queries, args.batch_size, args.device, args.threads
        )
        caption_metrics, worst = caption_retrieval(images, captions, rows, retained)
        run["models"][model_name] = {
            "caption_retrieval": caption_metrics,
            "worst_misses": worst,
            "vibe_rankings": vibe_retrieval(images, vibes, rows, queries),
            "performance": performance,
        }

    # Bind labels to this subset, query set and exact candidate rankings.
    review_data = {
        "subset": run["subset_sha256"],
        "queries": queries,
        "models": {
            model: [result["vibe_rankings"], result["worst_misses"]]
            for model, result in run["models"].items()
        },
    }
    run["review_id"] = hashlib.sha256(
        json.dumps(review_data, sort_keys=True).encode("utf-8")
    ).hexdigest()
    write_json(root / "data/evaluation_run.json", run)
    return run


def precision_at_10(rankings, relevance):
    scores = []
    for query_id, candidates in rankings.items():
        selected = candidates[:10]
        labels = relevance.get(query_id, {})
        if any(type(labels.get(image_id)) is not bool for image_id in selected):
            continue
        scores.append(sum(labels[image_id] for image_id in selected) / 10)
    return (float(np.mean(scores)) if len(scores) == len(rankings) else None), len(scores)


def failure_groups(misses, causes):
    groups = {cause: [] for cause in CAUSES}
    for miss in misses:
        cause = causes.get(miss["id"], "unreviewed")
        if cause not in groups:
            raise ValueError(f"Unknown failure cause: {cause!r}")
        groups[cause].append(miss)
    return groups


def better(values, *, lower=False):
    if any(value is None for value in values.values()):
        return None
    best = min(values.values()) if lower else max(values.values())
    winners = [model for model, value in values.items() if value == best]
    return winners[0] if len(winners) == 1 else "tie"


def public_failure_examples(failures):
    """Select up to six observed misses, alternating models and deduplicating images."""
    ranked = [
        iter(sorted(
            ({**miss, "model": model, "cause": cause}
             for cause, misses in groups.items() for miss in misses),
            key=lambda miss: -miss["rank"],
        ))
        for model, groups in failures.items()
    ]
    examples = []
    seen = set()
    while ranked and len(examples) < 6:
        active = []
        for candidates in ranked:
            for miss in candidates:
                if miss["id"] in seen:
                    continue
                seen.add(miss["id"])
                examples.append(miss)
                active.append(candidates)
                break
            if len(examples) == 6:
                break
        ranked = active
    return examples


def summarize(run, labels=None):
    if labels is not None and labels.get("review_id") != run["review_id"]:
        raise ValueError("Labels are for a different review. Open the latest labelling sheet.")
    labels = labels or {}
    models = {}
    failures = {}
    for model, result in run["models"].items():
        precision, completed = precision_at_10(result["vibe_rankings"], labels.get("relevance", {}))
        models[model] = {
            "caption_retrieval": result["caption_retrieval"],
            "vibe_precision_at_10": precision,
            "fully_labelled_vibe_queries": completed,
            "performance": result["performance"],
        }
        failures[model] = failure_groups(
            result["worst_misses"], labels.get("failure_causes", {}).get(model, {})
        )

    comparison = {
        metric: better(
            {model: result["caption_retrieval"][metric] for model, result in models.items()},
            lower=metric == "median_rank",
        )
        for metric in ("recall_at_1", "recall_at_5", "recall_at_10", "median_rank")
    }
    comparison["vibe_precision_at_10"] = better(
        {model: result["vibe_precision_at_10"] for model, result in models.items()}
    )
    for metric in ("image_encode_seconds", "vibe_encode_seconds", "model_parameter_bytes", "image_index_bytes"):
        comparison[f"lowest_{metric}"] = better(
            {model: result["performance"][metric] for model, result in models.items()}, lower=True
        )
    metrics = {
        "status": "measured" if comparison["vibe_precision_at_10"] is not None else "awaiting_vibe_labels",
        "caption_protocol": CAPTION_PROTOCOL,
        "image_count": run["image_count"],
        "vibe_query_count": len(run["vibe_queries"]),
        "environment": run["environment"],
        "models": models,
        "comparison": comparison,
        "failure_cases": public_failure_examples(failures),
        "failure_counts": {
            model: {cause: len(misses) for cause, misses in groups.items()}
            for model, groups in failures.items()
        },
    }
    return metrics, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--expected-images", type=int, default=1000)
    parser.add_argument("--score-only", action="store_true", help="Reuse data/evaluation_run.json.")
    parser.add_argument("--labels", type=Path, help="JSON exported by the local labelling sheet.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    if args.labels and not args.score_only:
        parser.error("--labels requires --score-only")
    run = (
        read_json(REPO_ROOT / "data/evaluation_run.json")
        if args.score_only else run_benchmark(REPO_ROOT, args)
    )
    metrics, failures = summarize(run, read_json(args.labels) if args.labels else None)
    write_json(REPO_ROOT / "data/evaluation_failures.json", failures)
    write_json(REPO_ROOT / "web/public/data/metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

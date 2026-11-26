# Aesthetic Finder

Find images by describing a mood, palette, or scene, such as “foggy morning,
muted green.” Browse a masonry gallery, choose a preset vibe, or click a
thumbnail for its palette, source credit, and related images.

The static site uses React, TypeScript, and Vite. OpenAI CLIP ViT-B/32 creates
the image index offline. A browser worker uses the matching Xenova text encoder
and ranks the gallery by cosine similarity. The first uncached text search
downloads about 100 MB of model and runtime assets. The site needs no API key.

**Live site** · Pending confirmation after deployment.

**Screenshot** · Add a gallery screenshot at `docs/screenshot.png`.

<!-- When available: ![Aesthetic Finder gallery and search controls](docs/screenshot.png) -->

## Quick start

This release includes 172 mood photographs and their CLIP search index.
Use Show more images to load the rest of the gallery.
The photos come from Wikimedia Commons, with individual source and license links in image details.
Use Node.js 22 and run these commands from the repository root.

```bash
ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm --prefix web ci
npm --prefix web run dev
```

Open the URL Vite prints. The gallery works with the included assets. First
text search fetches the public CLIP model. The Aesthetic-4K benchmark pipeline is described below.

## Set up the Python pipeline

Use Python 3.11 and Node.js 22. Run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r python/requirements.txt
```

## Rebuild the original Aesthetic-4K benchmark dataset

```bash
source .venv/bin/activate
python python/prepare_subset.py --n 1000
python python/embed.py --device cpu
npm --prefix web run build
node web/tests/build-size.mjs
```

The subset script streams Aesthetic-4K metadata at a pinned revision, selects
readable images in seeded order, and keeps only downscaled WebP thumbnails.
Commit `web/public/thumbs/`, `web/public/data/image_index.json`, and
`web/public/data/image_embeddings.bin` to ship a rebuilt gallery.
Keep `data/subset.jsonl`, caption embeddings, and review labels local.
The size check reports the combined gallery and evaluation thumbnail size
and flags builds above 25 MB.

## Evaluation

The full benchmark is pending. Add verified results from your own run after
comparing ViT-B/32 and ViT-B/16 on the same subset. The Evaluation page reads
`web/public/data/metrics.json` and labels unpublished scores as pending.

| Metric | ViT-B/32 | ViT-B/16 |
|---|---:|---:|
| Caption recall@1 | Pending | Pending |
| Caption recall@5 | Pending | Pending |
| Caption recall@10 | Pending | Pending |
| Caption median rank | Pending | Pending |
| Vibe precision@10 | Pending | Pending |
| Image encoding time | Pending | Pending |
| Image index size | Pending | Pending |

Caption retrieval queries each image with its GPT-4o-generated caption and
credits only the paired image. Vibe precision@10 uses human judgments.
The current gallery ships with pending metrics. The labelling workflow and metric definitions are in
[docs/evaluation.md](docs/evaluation.md).

## Verification and deployment

The [verification checklist](docs/verification.md) has commands for unit tests,
browser checks, parity checks, and the size report. The Pages workflow runs
Python and TypeScript tests, type-checks the site, builds `web/dist`, and checks
the production preview under `/aesthetic-finder/` before deploying from
`main`. Run parity separately to inspect numerical drift from quantization.

Set the repository’s Pages source to **GitHub Actions**. In **Actions**, run
**Deploy Aesthetic Finder** on `main`. Open the URL reported by the deployment
and check that the gallery and search work before adding it above.

## Limitations

- GPT-4o generated the captions. They can omit or misdescribe details. CLIP
  truncates long captions to 77 tokens, including start and end tokens.
- CLIP can reflect biases in its training data. Retrieval quality may vary by
  language, culture, subject, and visual style. Palette similarity measures
  colour and can miss semantic context.
- The original Aesthetic-4K benchmark has unverified image provenance. The
  bundled gallery uses credited Wikimedia Commons thumbnails with individual
  source and license links.

## Original benchmark dataset credit

The original benchmark thumbnails come from [Aesthetic-4K](https://huggingface.co/datasets/zhang0jhon/Aesthetic-4K)
by Jinjin Zhang, Qiuyu Huang, Junjie Liu, Xiefan Guo, and Di Huang.
See [LICENSE-NOTES.md](LICENSE-NOTES.md) and the citations published on the dataset card.

```bibtex
@inproceedings{zhang2025diffusion4k,
    title={Diffusion-4K: Ultra-High-Resolution Image Synthesis with Latent Diffusion Models},
    author={Zhang, Jinjin and Huang, Qiuyu and Liu, Junjie and Guo, Xiefan and Huang, Di},
    year={2025},
    booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
}

@misc{zhang2025ultrahighresolutionimagesynthesis,
    title={Ultra-High-Resolution Image Synthesis: Data, Method and Evaluation},
    author={Zhang, Jinjin and Huang, Qiuyu and Liu, Junjie and Guo, Xiefan and Huang, Di},
    year={2025},
    note={arXiv:2506.01331},
}
```

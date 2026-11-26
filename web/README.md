# Aesthetic Finder web app

The gallery reads `public/data/image_index.json` and `public/thumbs/`.
Search also needs `public/data/image_embeddings.bin`. Generate these from the
repository root using the existing Python pipeline if you do not have them yet.

```bash
source .venv/bin/activate
python python/prepare_subset.py --n 1000
python python/embed.py --device cpu
```

Use Node.js 22. From the repository root:

```bash
ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm --prefix web ci
npm --prefix web run dev
npm --prefix web run build
npm --prefix web run preview
```

Publish `web/dist/` to GitHub Pages. Vite uses a relative base and the
route lives in the URL hash, for example `#/?q=foggy+morning%2C+muted+green`.
The gallery initially shows up to 60 images, with a control to browse more.

On the first search, the worker loads the binary index and the q4f16 text-only
CLIP encoder from the pinned Xenova revision. Search downloads roughly 100 MB
before HTTP compression and caching, including the 72.5 MB text encoder,
tokenizer, JavaScript and WebAssembly runtime. Runtime assets are included in
the static build. Later searches reuse the encoder and decoded index in memory.

## Spot-check the embedding space

From the repository root run the following command. The argument is the
zero-based index row. The script runs the same q4f16 ONNX checkpoint and tokenizer
with ONNX Runtime's CPU provider, computes the cosine against the float16
image embeddings, and prints the paired image's similarity and retrieval rank.

```bash
node --experimental-strip-types web/scripts/verify-clip.mjs 0
```

The index must come from the OpenAI ViT-B/32 image encoder. The two sides
use CLIP's projected 512-dimensional outputs. A caption-to-image spot check
checks the export and retrieval path for one pair. For dataset-wide retrieval
metrics, see `../docs/evaluation.md`.

## Gallery and evaluation

Open an image to inspect its caption, palette, source credit and up to 12
nearest image vectors. Select a swatch to sort the gallery by palette
similarity, or to boost a text search. For each chosen swatch, the worker
finds the closest palette entry in CIE Lab using ΔE76. Similarity is
`exp(-ΔE² / (2 × 20²))`. The worker averages across the selected swatches
and adds up to 0.12 to text cosine. Without text, it sorts by that palette
score alone. Palette-only sorts and related images do not load the text model.

The Evaluation route reads `public/data/metrics.json`. Preserve your existing
metrics file if you've already run the benchmark. The expanded gallery ships with pending evaluation metrics. See
`../docs/evaluation.md` for the benchmark and judgement protocol.

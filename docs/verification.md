# Verification checklist

Use Node.js 22, the repository Python virtual environment, and the installed
Python ML requirements. Generate the gallery assets with the existing subset
and embedding pipeline for a release check. Run commands from the repository root.

```bash
ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm --prefix web ci
npm --prefix web exec -- playwright install chromium
node --experimental-strip-types --test web/tests/search.test.mjs
npm --prefix web run build
node web/tests/build-size.mjs
```

## Production preview

Start the production preview in one terminal.

```bash
npm --prefix web run preview -- --host 127.0.0.1 --port 4173 --strictPort --base /aesthetic-finder/
```

Run these in a second terminal.

```bash
node web/tests/preview.mjs
mkdir -p data
python web/tests/python-parity.py data/parity_reference.json
node web/tests/browser-parity.mjs data/parity_reference.json
node --experimental-strip-types web/tests/precision-control.mjs data/parity_reference.json
```

- [ ] Cosine tests check half-float decoding, normalization, stable ties, and source exclusion.
- [ ] Palette tests check CIE Lab conversion, distance ordering, and a boost that changes the result order.
- [ ] Query tests check whitespace, Unicode normalization, case preservation, and length.
- [ ] At both 1280px and 390px, verify initial gallery, Enter search, Enter/Escape on details, restored visible focus, and zero console errors or HTTP 404s.
- [ ] The no-match UI is exercised with an injected zero-row worker reply. The real search still runs separately. Bare nearest-neighbour retrieval always returns candidates when the index is nonempty.
- [ ] Compare 10 fixed queries with the Python OpenAI ViT-B/32 QuickGELU reference, including a query that exceeds the 77-token window. Require cosine ≥ 0.95 per query for browser Q4F16. The FP32 ONNX CPU control has a separate ≥ 0.999 floor. Compare floating-point vectors by cosine, with 1 meaning identical direction.
- [ ] Record exact static bytes for JS, data, thumbnails and WASM. If total thumbnails exceed 25,000,000 bytes, flag the build. Count the evaluation thumbnails in that budget.
- [ ] Run the preview with real deployment assets and without a test asset override before publishing.

`PREVIEW_URL` overrides the URL and must end in `/aesthetic-finder/`.
`PLAYWRIGHT_CHROMIUM_EXECUTABLE` optionally selects a local Chromium binary.
`CLIP_TEST_ASSETS` optionally serves local copies of the pinned Hugging Face
files during browser tests. See the filename mapping in
`web/tests/browser-support.mjs`. Default runs fetch model files from Hugging Face. The optional FP32 control downloads a separate checkpoint of approximately 254 MB.
The size script reports uncompressed emitted bytes. Remote model weights are
outside the static build totals.

## Observed results

The unit tests and Chromium preview passed. The preview used 100 actual
gallery thumbnails staged on top of the build and local copies of the same
pinned ONNX files. Both widths had zero console errors and zero HTTP 404s.

| Text encoder compared with Python OpenCLIP | Mean cosine | Minimum cosine | Floor | Result |
|---|---:|---:|---:|---|
| Browser Q4F16 | 0.97802 | 0.94631 | 0.950 | 9 of 10 pass |
| ONNX Runtime CPU FP32 | 1.00000 | 1.00000 | 0.999 | 10 of 10 pass |

Q4F16 changes the vectors. The one miss used a 90-content-token query.
CLIP kept 75 content tokens plus the two special tokens. The tested Q4F16
model remains the production default and the test still enforces the stated
floor.

| Category | Clean checkout build (bytes) | 100-image preview (bytes) |
|---|---:|---:|
| JavaScript and MJS | 1,116,032 | 1,116,032 |
| Data | 4,996 | 161,620 |
| Thumbnails | 375,014 | 4,325,050 |
| WebAssembly | 21,596,019 | 21,596,019 |

The clean build includes ten evaluation thumbnails. The staged preview adds
100 gallery thumbnails. Neither measured build exceeded 25 MB of thumbnails.
The full 1,000-image deployment was unavailable for measurement. At the
pilot's observed average thumbnail size, 1,000 images plus the evaluation
thumbnails would total about **39.88 MB**, above the budget. This is a
projection. Run the size check on the actual gallery before publishing.

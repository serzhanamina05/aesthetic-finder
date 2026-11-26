# Architecture

The offline Python pipeline selects rows from a pinned dataset revision using a recorded seed. Original image bytes stay in memory. It writes credited thumbnails with a maximum edge of 640 pixels to `web/public/thumbs/` and publishes the image index and vectors under `web/public/data/`. The bundled mood collection has its own separate index. The original Aesthetic-4K benchmark rebuild targets 1,000.

Use OpenAI CLIP ViT-B/32 via OpenCLIP to create projected, L2-normalized image embeddings. Encode browser queries with the matching `Xenova/clip-vit-base-patch32` ONNX text projection via Transformers.js. Before publishing an index, compare projected text vectors from both runtimes on the same prompts. Rank by cosine similarity and display results in a responsive masonry grid.

Build with Vite's relative base for GitHub Pages. Resolve public assets relative to the app base and keep shareable search state in the hash, for example `#/?q=foggy%20morning`. The site runs without a backend or API keys.

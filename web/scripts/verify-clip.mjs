import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadTextEncoder, MODEL_ID, MODEL_REVISION } from "../src/clip-text.ts";
import { decodeIndex, normalize, rank } from "../src/ranking.ts";

const defaultRoot = fileURLToPath(new URL("../../", import.meta.url));
const root = resolve(process.argv[3] ?? defaultRoot);
const row = Number(process.argv[2] ?? 0);
const publicData = resolve(root, "web/public/data");
const index = JSON.parse(await readFile(resolve(publicData, "image_index.json"), "utf8"));
if (index.model !== "OpenAI CLIP ViT-B/32") throw new Error("The index is from a different CLIP model.");
if (!Number.isInteger(row) || row < 0 || row >= index.ids.length) {
  throw new Error("Select a zero-based row from the image index.");
}
const item = index.items[row];
if (item.id !== index.ids[row]) throw new Error("The caption and image index are out of order.");

const raw = await readFile(resolve(publicData, "image_embeddings.bin"));
const vectors = decodeIndex(Uint8Array.from(raw).buffer, index.ids.length, index.dimension);
const encode = await loadTextEncoder("cpu");
const text = normalize(await encode(item.caption));
const results = rank(vectors, text, index.dimension, index.ids.length);
const ownRank = results.findIndex((result) => result.row === row);
console.log(JSON.stringify({
  model: MODEL_ID,
  revision: MODEL_REVISION,
  dimension: text.length,
  caption: item.caption,
  image_id: item.id,
  paired_cosine: results[ownRank].score,
  paired_rank: ownRank + 1,
  indexed_images: results.length,
  first_image_id: index.ids[results[0].row],
}, null, 2));

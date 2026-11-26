import { readdir, stat } from "node:fs/promises";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = process.argv[2] ?? fileURLToPath(new URL("../dist/", import.meta.url));
const totals = { js: 0, data: 0, thumbnails: 0, wasm: 0, other: 0 };
const thumbnailCounts = { gallery: 0, evaluation: 0 };
const thumbnailLimit = 25_000_000;

async function walk(dir, prefix = "") {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const file = join(dir, entry.name);
    const relative = prefix + entry.name;
    if (entry.isDirectory()) {
      await walk(file, relative + "/");
      continue;
    }
    const { size } = await stat(file);
    const ext = extname(relative);
    if (/^(thumbs|evaluation-thumbs)\//.test(relative) && /\.(webp|png|jpe?g|avif)$/i.test(relative)) {
      totals.thumbnails += size;
      thumbnailCounts[relative.startsWith("thumbs/") ? "gallery" : "evaluation"]++;
    } else if ([".js", ".mjs"].includes(ext)) totals.js += size;
    else if (relative.startsWith("data/")) totals.data += size;
    else if (ext === ".wasm") totals.wasm += size;
    else totals.other += size;
  }
}
await walk(root);
console.log(JSON.stringify({
  directory: root,
  bytes: totals,
  total_bytes: Object.values(totals).reduce((a, b) => a + b, 0),
  thumbnail_counts: thumbnailCounts,
  thumbnail_limit_bytes: thumbnailLimit,
  over_thumbnail_limit: totals.thumbnails > thumbnailLimit,
}, null, 2));
if (totals.thumbnails > thumbnailLimit) console.warn("THUMBNAILS EXCEED 25 MB (decimal).");
if (!thumbnailCounts.gallery) console.warn("Gallery thumbs are absent. This report cannot verify the full thumbnail budget.");

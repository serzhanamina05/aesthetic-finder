import { chromium } from "playwright";
import { resolve } from "node:path";

export function launch() {
  return chromium.launch({
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || undefined,
    headless: true,
  });
}

export const target = process.env.PREVIEW_URL ?? "http://127.0.0.1:4173/aesthetic-finder/";
if (!new URL(target).pathname.endsWith("/aesthetic-finder/")) {
  throw new Error("PREVIEW_URL must end with /aesthetic-finder/.");
}

export async function useLocalModelFiles(context) {
  const directory = process.env.CLIP_TEST_ASSETS;
  if (!directory) return;
  const allowed = new Set([
    "config.json", "tokenizer_config.json", "tokenizer.json",
    "onnx/text_model_q4f16.onnx",
  ]);
  await context.route("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/**", async (route) => {
    const [, path] = new URL(route.request().url()).pathname.split(/\/resolve\/[^/]+\//);
    if (!allowed.has(path)) return route.continue();
    await route.fulfill({ path: resolve(directory, path), headers: { "Access-Control-Allow-Origin": "*" } });
  });
}

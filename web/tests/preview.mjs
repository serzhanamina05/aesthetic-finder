import assert from "node:assert/strict";
import { launch, target, useLocalModelFiles } from "./browser-support.mjs";

const browser = await launch();
try {
  for (const width of [1280, 390]) {
    const context = await browser.newContext({ viewport: { width, height: 900 } });
    try {
      await useLocalModelFiles(context);
      const page = await context.newPage();
      const errors = [];
      const missing = [];
      page.on("pageerror", (error) => errors.push(error.message));
      page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
      page.on("response", (response) => { if (response.status() === 404) missing.push(response.url()); });

      // Nearest-neighbour search always returns rows for a nonempty index.
      // Inject one explicit empty worker reply to exercise the UI branch.
      await page.addInitScript(() => {
        const NativeWorker = window.Worker;
        window.Worker = class extends NativeWorker {
          postMessage(message, ...rest) {
            if (message.query === "__empty_result_fixture__") {
              queueMicrotask(() => this.dispatchEvent(new MessageEvent("message", {
                data: { requestId: message.requestId, type: "results", rows: [] },
              })));
              return;
            }
            return super.postMessage(message, ...rest);
          }
        };
      });
      await page.goto(target);
      const gallery = page.getByRole("region", { name: "Image gallery" });
      const first = gallery.getByRole("button").first();
      await first.waitFor();
      const more = page.getByRole("button", { name: "Show more images" });
      if (await more.isVisible()) {
        const before = await gallery.locator("img").count();
        await more.click();
        assert((await gallery.locator("img").count()) > before, "Gallery pagination adds photos");
      }
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
      await page.keyboard.press("Tab");
      await first.focus();
      assert.equal(await first.evaluate((element) => getComputedStyle(element).outlineStyle), "solid");
      await page.keyboard.press("Enter");
      const detail = page.getByRole("dialog", { name: "Image details" });
      await detail.waitFor();
      assert(await detail.getByRole("button", { name: "Close" }).evaluate((element) => element === document.activeElement));
      await detail.getByRole("region", { name: "More like this" }).locator("img").first().waitFor();
      assert(await detail.locator(".credit a").first().isVisible());
      await page.keyboard.press("Escape");
      await detail.waitFor({ state: "hidden" });
      await page.waitForFunction(() => document.activeElement?.classList.contains("image-button"));
      assert(await first.evaluate((element) => element === document.activeElement));

      const input = page.getByRole("searchbox");
      await input.fill("  foggy   morning, muted green  ");
      await input.press("Enter");
      const results = page.getByRole("region", { name: "Search results" });
      await results.locator("img").first().waitFor({ timeout: 120000 });
      const count = await results.locator("img").count();
      assert(count > 0 && count <= 60);
      assert.match(page.url(), /#\/\?q=foggy\+morning/);
      await input.fill("__empty_result_fixture__");
      await input.press("Enter");
      await page.getByRole("heading", { name: "No matches" }).waitFor();
      await page.getByRole("link", { name: "Evaluation" }).click();
      await page.getByRole("table").waitFor();
      assert(await page.getByRole("heading", { name: "Caption retrieval misses" }).isVisible());
      assert.deepEqual(missing, [], "HTTP 404 responses");
      assert.deepEqual(errors, [], "Browser errors");
      console.log(`PASS ${width}px: detail, keyboard, real search, injected empty result, evaluation, zero console errors and 404s`);
    } finally {
      await context.close();
    }
  }
} finally {
  await browser.close();
}

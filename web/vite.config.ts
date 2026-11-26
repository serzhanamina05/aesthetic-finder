import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  worker: { format: "es" },
  optimizeDeps: { include: ["@huggingface/transformers"] },
  plugins: [react()],
});

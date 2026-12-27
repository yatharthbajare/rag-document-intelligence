import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// "vite build --mode demo" swaps the API client for one that runs in the browser.
export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [react()],
  resolve: {
    alias: {
      "#backend": fileURLToPath(
        new URL(mode === "demo" ? "src/app/demo.ts" : "src/app/api.ts", import.meta.url),
      ),
    },
  },
  build: { rollupOptions: { input: ["index.html", "app/index.html"] } },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
}));

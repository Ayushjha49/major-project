/// <reference types="vitest/config" />
// M12 dashboard build. Served by the M11 server at /ui/ (same origin as the API, ADR-050).
// `npm run dev` proxies the API to a server started with `scripts/serve.py` on 127.0.0.1:8000.
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const API = "http://127.0.0.1:8000";
const proxied = ["/health", "/queue", "/alerts", "/predictions", "/events", "/sessions", "/audit"];

export default defineConfig({
  base: "/ui/",
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: {
      ...Object.fromEntries(proxied.map((p) => [p, API])),
      "/ws": { target: API.replace("http", "ws"), ws: true },
    },
  },
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 300 },
  test: { environment: "happy-dom", include: ["src/**/*.test.{ts,tsx}"], pool: "threads", maxWorkers: 1 },
});

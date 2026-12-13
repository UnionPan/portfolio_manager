import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In dev, proxy /api to the FastAPI backend so the browser sees a single origin
// (no CORS dance). Override the target with VITE_API_TARGET if needed.
const API_TARGET = process.env.VITE_API_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig(({ mode }) => ({
  // The GitHub Pages demo is served from a repo subpath, so use relative URLs.
  base: mode === "demo" ? "./" : "/",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: API_TARGET, changeOrigin: true },
    },
  },
}));

import react from "@vitejs/plugin-react";
import type { Plugin as EsbuildPlugin } from "esbuild";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

// In dev, proxy /api to the FastAPI backend so the browser sees a single origin
// (no CORS dance). Override the target with VITE_API_TARGET if needed.
const API_TARGET = process.env.VITE_API_TARGET ?? "http://127.0.0.1:8000";
const DATALAYER_WORKER_TEXT_ID = "\0datalayer-service-worker-text";
const DATALAYER_WORKER_TEXT_NAMESPACE = "datalayer-worker-text";
const OBJECT_ASSIGN_COMPAT_ID = fileURLToPath(
  new URL("./src/vite-compat/objectAssign.ts", import.meta.url)
);
const SHALLOW_EQUAL_COMPAT_ID = fileURLToPath(
  new URL("./src/vite-compat/shallowEqual.ts", import.meta.url)
);
const WEBPACK_PUBLIC_PATH_ASSIGNMENT =
  /__webpack_public_path__\s*=\s*window\.__jupyter_widgets_assets_path__\s*\|\|\s*__webpack_public_path__;/g;
const WEBPACK_PUBLIC_PATH_REPLACEMENT =
  'globalThis.__webpack_public_path__ = window.__jupyter_widgets_assets_path__ || globalThis.__webpack_public_path__ || "";';

function isWidgetLibembed(id: string): boolean {
  return (
    id.includes("@datalayer/jupyter-react/lib/jupyter/ipywidgets/libembed.js") ||
    id.includes("@jupyter-widgets/html-manager/lib/libembed.js")
  );
}

function patchWidgetPublicPath(code: string): string {
  return code.replace(WEBPACK_PUBLIC_PATH_ASSIGNMENT, WEBPACK_PUBLIC_PATH_REPLACEMENT);
}

function datalayerViteCompat(): Plugin {
  return {
    name: "datalayer-vite-compat",
    enforce: "pre",
    resolveId(source, importer) {
      if (
        (source.endsWith("service-worker?text") || source.endsWith("service-worker.js?text")) &&
        importer?.includes("@datalayer/jupyter-react/lib/jupyter/lite/server/tokens.js")
      ) {
        return DATALAYER_WORKER_TEXT_ID;
      }
      return null;
    },
    load(id) {
      if (id === DATALAYER_WORKER_TEXT_ID || id.endsWith("service-worker.js?text")) {
        return 'export default "service-worker.js";';
      }
      return null;
    },
    transform(code, id) {
      if (isWidgetLibembed(id)) {
        return { code: patchWidgetPublicPath(code), map: null };
      }
      return null;
    },
  };
}

function datalayerEsbuildCompat(): EsbuildPlugin {
  return {
    name: "datalayer-esbuild-compat",
    setup(build) {
      build.onResolve({ filter: /service-worker(\.js)?\?text$/ }, () => ({
        path: "service-worker.js",
        namespace: DATALAYER_WORKER_TEXT_NAMESPACE,
      }));
      build.onLoad(
        { filter: /.*/, namespace: DATALAYER_WORKER_TEXT_NAMESPACE },
        () => ({
          contents: 'export default "service-worker.js";',
          loader: "js",
        })
      );
      build.onLoad({ filter: /libembed\.js$/ }, (args) => {
        if (!isWidgetLibembed(args.path)) {
          return undefined;
        }
        return {
          contents: patchWidgetPublicPath(readFileSync(args.path, "utf8")),
          loader: "js",
        };
      });
    },
  };
}

export default defineConfig(({ mode }) => ({
  // The GitHub Pages demo is served from a repo subpath, so use relative URLs.
  base: mode === "demo" ? "./" : "/",
  plugins: [react(), datalayerViteCompat()],
  optimizeDeps: {
    include: [
      "@datalayer/jupyter-react",
      "@datalayer/jupyter-react/core",
      "@datalayer/jupyter-react/notebook",
      "@primer/react",
      "@primer/react/experimental",
      "@styled-system/core",
      "react-compiler-runtime",
      "styled-components",
    ],
    esbuildOptions: {
      plugins: [datalayerEsbuildCompat()],
    },
  },
  resolve: {
    alias: [
      { find: /^object-assign$/, replacement: OBJECT_ASSIGN_COMPAT_ID },
      { find: /^shallowequal$/, replacement: SHALLOW_EQUAL_COMPAT_ID },
      { find: /^~(.+)/, replacement: "$1" },
    ],
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: API_TARGET, changeOrigin: true },
    },
  },
}));

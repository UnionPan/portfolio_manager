/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_JUPYTER_URL?: string;
  readonly VITE_JUPYTER_TOKEN?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

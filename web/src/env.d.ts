/// <reference types="vite/client" />
declare module '*.wgsl?raw' {
  const src: string;
  export default src;
}

declare const __ROSSE_BUILD_SOURCE__:
  | { readonly mode: 'development' }
  | { readonly mode: 'build'; readonly commit: string | null; readonly dirty: boolean | null };

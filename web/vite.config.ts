import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

function buildSource(): { commit: string | null; dirty: boolean | null } {
  const git = (...args: string[]) => execFileSync('git', args, {
    cwd: fileURLToPath(new URL('.', import.meta.url)),
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  }).trim();
  try {
    return { commit: git('rev-parse', 'HEAD'), dirty: git('status', '--porcelain').length > 0 };
  } catch {
    return { commit: null, dirty: null };
  }
}

export default defineConfig(({ command }) => ({
  define: {
    __ROSSE_BUILD_SOURCE__: JSON.stringify(
      command === 'build' ? { mode: 'build', ...buildSource() } : { mode: 'development' },
    ),
  },
  server: {
    port: 5178,
  },
  build: {
    target: 'es2022',
    sourcemap: true,
  },
}));

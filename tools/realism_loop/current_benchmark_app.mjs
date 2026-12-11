import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createServer } from 'node:http';
import os from 'node:os';
import path from 'node:path';

// The renderer package is `web/` in this repo unless a caller names another root, e.g. Rosse's
// `photoreal/` (GALAXY_WEB_ROOT or --web-root). Identity is taken from the git repo that holds the
// root, with the pathspec relative to its toplevel, so the default hashes exactly as before.
export function resolveWebRoot(repo, webRoot) {
  return path.resolve(repo, webRoot ?? process.env.GALAXY_WEB_ROOT ?? 'web');
}

function webCheckout(repo, webRoot) {
  if (webRoot === path.resolve(repo, 'web')) return { gitRoot: repo, spec: 'web' };
  const gitRoot = execFileSync('git', ['rev-parse', '--show-toplevel'], { cwd: webRoot, encoding: 'utf8' }).trim();
  const spec = path.relative(fs.realpathSync(gitRoot), fs.realpathSync(webRoot)) || '.';
  return { gitRoot, spec };
}

function sourceIdentity(repo, webRoot) {
  const { gitRoot, spec } = webCheckout(repo, webRoot);
  const git = (...args) => execFileSync('git', args, { cwd: gitRoot, encoding: 'utf8' });
  const files = new Set(git('ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', spec)
    .split('\0').filter(Boolean));
  const hash = createHash('sha256');
  for (const file of [...files].sort()) {
    const filename = path.join(gitRoot, file);
    hash.update(file).update('\0');
    hash.update(fs.existsSync(filename) ? createHash('sha256').update(fs.readFileSync(filename)).digest('hex') : 'deleted');
    hash.update('\0');
  }
  return {
    commit: git('rev-parse', 'HEAD').trim(),
    webDirty: Boolean(git('status', '--porcelain', '--', spec).trim()),
    webInputSha256: hash.digest('hex'),
    // Only a foreign root is named, so default identities stay byte-identical to older captures.
    ...(gitRoot === repo ? {} : { webRoot, webGitRoot: gitRoot }),
  };
}

const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.ico': 'image/x-icon',
};

export function readFrozenCameraCheckpoints(repo) {
  const contents = fs.readFileSync(path.join(repo, 'configs/realism_checkpoints_s1_s6.json'));
  const fileSha256 = createHash('sha256').update(contents).digest('hex');
  if (fileSha256 !== '170385278b81c6d31974d9b3db6faa030e5f043079909579e298dae290baa37f') {
    throw new Error(`Frozen checkpoints file differs from the registered suite: ${fileSha256}`);
  }
  return { spec: JSON.parse(contents), fileSha256 };
}

export async function startBenchmarkApp(repo, url, webRoot) {
  if (url != null) {
    return { url, source: { role: 'caller-supplied-url', url }, assertCurrent() {}, async close() {} };
  }

  const root = resolveWebRoot(repo, webRoot);
  const source = sourceIdentity(repo, root);
  const out = fs.mkdtempSync(path.join(os.tmpdir(), 'rosse-current-benchmark-'));
  let server;
  try {
    execFileSync('npm', ['--prefix', root, 'run', 'build', '--', '--outDir', out], {
      cwd: repo, stdio: ['ignore', 2, 2],
    });
    const assertCurrent = () => {
      if (JSON.stringify(sourceIdentity(repo, root)) !== JSON.stringify(source)) {
        throw new Error('Current worktree changed during the benchmark. Rerun against the new source.');
      }
    };
    assertCurrent();

    const files = new Map();
    for (const file of fs.readdirSync(out, { recursive: true, withFileTypes: true })) {
      if (!file.isFile()) continue;
      const filename = path.join(file.parentPath, file.name);
      const route = '/' + path.relative(out, filename).split(path.sep).map(encodeURIComponent).join('/');
      files.set(route, { data: fs.readFileSync(filename), type: TYPES[path.extname(file.name)] });
    }
    const index = files.get('/index.html');
    if (!index) throw new Error('Current renderer build is missing index.html');
    files.set('/', index);
    server = createServer((request, response) => {
      const asset = files.get(request.url?.split('?', 1)[0]);
      if (!asset) {
        response.writeHead(request.url === '/favicon.ico' ? 204 : 404).end();
        return;
      }
      response.writeHead(200, {
        'Content-Type': asset.type ?? 'application/octet-stream',
        'Cache-Control': 'no-store',
      }).end(asset.data);
    });
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', resolve);
    });
    return {
      url: `http://127.0.0.1:${server.address().port}/`,
      source: { role: 'current-worktree', ...source },
      assertCurrent,
      async close() {
        try {
          await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
        } finally {
          fs.rmSync(out, { recursive: true, force: true });
        }
      },
    };
  } catch (error) {
    if (server?.listening) server.close();
    fs.rmSync(out, { recursive: true, force: true });
    throw error;
  }
}

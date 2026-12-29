import { spawnSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const modelDir = resolve(root, '../../architecture');
const webcomponentOut = resolve(root, 'public/likec4-views.js');
const explorerOut = resolve(root, 'out/architecture');
const likec4Bin = resolve(root, 'node_modules/.bin/likec4');

const args = new Set(process.argv.slice(2));
const genOnly = args.has('--gen-only');
const explorerOnly = args.has('--explorer-only');

if (genOnly && explorerOnly) {
  throw new Error('Pass at most one of --gen-only or --explorer-only.');
}

const rawBase = process.env.NEXT_PUBLIC_BASE_PATH ?? '';
const basePath = rawBase.replace(/\/+$/, '');
const explorerBase = `${basePath}/architecture/`;

function runLikec4(cliArgs) {
  const result = spawnSync(likec4Bin, cliArgs, {
    cwd: root,
    stdio: 'inherit',
  });
  if (result.error) throw result.error;
  if (result.status !== 0) {
    process.exit(result.status ?? 1);
  }
}

if (!explorerOnly) {
  mkdirSync(dirname(webcomponentOut), { recursive: true });
  runLikec4(['gen', 'webcomponent', '-o', webcomponentOut, modelDir]);
}

if (!genOnly) {
  mkdirSync(explorerOut, { recursive: true });
  runLikec4([
    'build',
    '--base',
    explorerBase,
    '--use-hash-history',
    '--no-build-webcomponent',
    '--title',
    'Sprint 架构浏览器',
    '-o',
    explorerOut,
    modelDir,
  ]);
}

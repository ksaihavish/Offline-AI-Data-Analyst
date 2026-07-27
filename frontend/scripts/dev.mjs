/* Launch backend (uvicorn) + frontend (vite) together. No extra deps, no shell. */
import { spawn } from 'node:child_process';
import { platform } from 'node:os';
import { resolve } from 'node:path';

const isWin = platform() === 'win32';
const root = resolve(process.cwd(), '..');
const py = resolve(root, isWin ? '.venv/Scripts/python.exe' : '.venv/bin/python');
const viteJs = resolve('node_modules', 'vite', 'bin', 'vite.js');

const procs = [
  // No --reload: the reloader restarts mid-request when uploads land in
  // datasets/ (or cache writes in .cache/), which drops the connection
  // (ECONNRESET) and wipes the in-memory store. Restart manually after
  // backend edits; the frontend still hot-reloads via Vite.
  spawn(py, ['-m', 'uvicorn', 'backend.main:app', '--port', '8000'], {
    cwd: root,
    stdio: 'inherit',
  }),
  spawn(process.execPath, [viteJs, '--port', '5173'], { stdio: 'inherit' }),
];

const stop = () => procs.forEach((p) => p.kill());
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
procs.forEach((p) => p.on('exit', (code) => (stop(), process.exit(code ?? 0))));

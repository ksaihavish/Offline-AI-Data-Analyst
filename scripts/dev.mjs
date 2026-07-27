/*
 * `npm run dev` from the project root: launches the backend (uvicorn on :8000)
 * and the frontend (vite on :5173). No extra npm deps, no shell.
 *
 * Order matters: it frees port 8000, starts the backend, WAITS until it is
 * actually listening, then starts vite — so vite never proxies to a
 * not-yet-bound backend (no ECONNREFUSED noise at startup). Both children are
 * killed on exit so nothing is left holding the port.
 */
import { execFileSync, spawn } from 'node:child_process';
import net from 'node:net';
import { platform } from 'node:os';
import { resolve } from 'node:path';

const isWin = platform() === 'win32';
const root = process.cwd();
const py = resolve(root, isWin ? '.venv/Scripts/python.exe' : '.venv/bin/python');
const viteJs = resolve(root, 'frontend', 'node_modules', 'vite', 'bin', 'vite.js');

/** Force-kill whatever is listening on :8000 (a stray backend from a prior run). */
function freeBackendPort() {
  if (!isWin) {
    try {
      execFileSync('bash', ['-c', 'fuser -k 8000/tcp || true'], { stdio: 'ignore' });
    } catch {
      /* none */
    }
    return;
  }
  let out = '';
  try {
    out = execFileSync('cmd', ['/c', 'netstat -ano | findstr :8000 | findstr LISTENING'], {
      encoding: 'utf8',
    });
  } catch {
    return; // nothing listening
  }
  const pids = new Set(out.trim().split(/\r?\n/).map((l) => l.trim().split(/\s+/).pop()));
  for (const pid of pids) {
    if (!pid || pid === '0') continue;
    try {
      execFileSync('taskkill', ['/F', '/PID', pid], { stdio: 'ignore' });
    } catch {
      /* already gone / not killable */
    }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function portOpen(port) {
  return new Promise((resolve_) => {
    const sock = net.connect(port, '127.0.0.1');
    sock.on('connect', () => (sock.destroy(), resolve_(true)));
    sock.on('error', () => resolve_(false));
    sock.setTimeout(800, () => (sock.destroy(), resolve_(false)));
  });
}

async function waitForPort(port, tries = 100, delay = 200) {
  for (let i = 0; i < tries; i++) {
    if (await portOpen(port)) return true;
    await sleep(delay);
  }
  return false;
}

const procs = [];
let stopping = false;
function stop() {
  if (stopping) return;
  stopping = true;
  for (const p of procs) {
    try {
      p.kill();
    } catch {
      /* already gone */
    }
  }
}
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
process.on('exit', stop);

async function main() {
  freeBackendPort();

  const backend = spawn(py, ['-m', 'uvicorn', 'backend.main:app', '--port', '8000'], {
    cwd: root,
    stdio: 'inherit',
  });
  procs.push(backend);
  backend.on('exit', (code) => (stop(), process.exit(code ?? 0)));

  console.log('Waiting for the backend to come up on :8000 ...');
  await waitForPort(8000);

  const frontend = spawn(process.execPath, [viteJs, '--port', '5173'], {
    cwd: resolve(root, 'frontend'),
    stdio: 'inherit',
  });
  procs.push(frontend);
  frontend.on('exit', (code) => (stop(), process.exit(code ?? 0)));
}

main();

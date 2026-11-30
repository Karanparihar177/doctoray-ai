// Drop this file into your Node.js project and call summarizeAppointment(id) when a video call has ended
// (from an Express handler, a BullMQ/Agenda worker, a cron job, ...).
//
// It runs `python -m src` from PROJECT_DIR (the repo root). It prints ONE JSON object on stdout and exits with:
//   0 completed | 1 failed (see result.retryable) | 2 blocked by input guardrails
//   3 summary rejected by output guardrails (not stored) | 4 configuration error
const { spawn } = require('node:child_process');
const path = require('node:path');

const PROJECT_DIR = process.env.SUMMARIZER_DIR || path.resolve(__dirname, '..', '..'); // folder with the Python project
const PYTHON = process.env.SUMMARIZER_PYTHON || path.join(PROJECT_DIR, '.venv', 'bin', 'python');
const TIMEOUT_MS = 30 * 60 * 1000;
const MAX_CONCURRENT = 2; // each run uses CPU (ffmpeg) and memory: keep this small
let running = 0;
const waiting = [];

function runOnce(appointmentId) {
  return new Promise((resolve) => {
    const child = spawn(PYTHON, ['-m', 'src', String(appointmentId)], { cwd: PROJECT_DIR, env: process.env });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => child.kill('SIGKILL'), TIMEOUT_MS);
    child.stdout.on('data', (d) => (stdout += d));
    child.stderr.on('data', (d) => (stderr += d)); // JSON-lines logs; forward to your logger if you like
    child.on('error', (err) => { clearTimeout(timer); resolve({ status: 'failed', retryable: false, error: err.message }); });
    child.on('close', (code) => {
      clearTimeout(timer);
      try {
        resolve({ ...JSON.parse(stdout), exitCode: code });
      } catch {
        resolve({ status: 'failed', exitCode: code, retryable: false, error: stderr.slice(-500) || 'no output' });
      }
    });
  });
}

async function summarizeAppointment(appointmentId, { retries = 2 } = {}) {
  if (running >= MAX_CONCURRENT) await new Promise((r) => waiting.push(r));
  running += 1;
  try {
    for (let attempt = 0; ; attempt += 1) {
      const result = await runOnce(appointmentId);
      if (result.status !== 'failed' || !result.retryable || attempt >= retries) return result;
      await new Promise((r) => setTimeout(r, 30_000 * 2 ** attempt)); // back off, then retry transient failures
    }
  } finally {
    running -= 1;
    waiting.shift()?.();
  }
}

module.exports = { summarizeAppointment };

// Example:
//   const { summarizeAppointment } = require('./summarizer');
//   summarizeAppointment(42).then((r) => console.log(r.status, r.summary_saved, r.metrics?.cost_usd));

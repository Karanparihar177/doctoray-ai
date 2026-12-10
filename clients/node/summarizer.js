// Drop this file into your Node.js project (or worker container) and call:
//   - summarizeAppointment(appointmentId, { videoUrls, dryRun, retries })
//   - summarizeDocument(documentId, { source, dryRun, retries })
//
// In Docker (recommended): set SUMMARIZER_URL=http://doctoray-ai:8000 (and SUMMARIZER_API_KEY if configured).
// Locally (without Docker): leave SUMMARIZER_URL unset to spawn `python -m src` / `python -m src.cli.document`.
const { spawn } = require('node:child_process');
const path = require('node:path');

const SUMMARIZER_URL = (process.env.SUMMARIZER_URL || '').replace(/\/+$/, '');
const SUMMARIZER_API_KEY = process.env.SUMMARIZER_API_KEY || '';
const PROJECT_DIR = process.env.SUMMARIZER_DIR || path.resolve(__dirname, '..', '..');
const PYTHON = process.env.SUMMARIZER_PYTHON || path.join(PROJECT_DIR, '.venv', 'bin', 'python');
const TIMEOUT_MS = 30 * 60 * 1000;
const MAX_CONCURRENT = Number(process.env.MAX_CONCURRENT || 2);

let running = 0;
const waiting = [];

async function postJson(endpoint, body) {
  const headers = { 'Content-Type': 'application/json' };
  if (SUMMARIZER_API_KEY) headers['x-api-key'] = SUMMARIZER_API_KEY;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const resp = await fetch(`${SUMMARIZER_URL}${endpoint}`, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      return {
        status: 'failed',
        exitCode: data.exitCode ?? 1,
        retryable: resp.status === 429 || resp.status >= 500,
        error: data.detail || data.error || `HTTP ${resp.status}`,
      };
    }
    return data;
  } catch (err) {
    return { status: 'failed', exitCode: 1, retryable: true, error: err.message };
  } finally {
    clearTimeout(timer);
  }
}

function spawnOnce(args) {
  return new Promise((resolve) => {
    const child = spawn(PYTHON, args, { cwd: PROJECT_DIR, env: process.env });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => child.kill('SIGKILL'), TIMEOUT_MS);
    child.stdout.on('data', (d) => (stdout += d));
    child.stderr.on('data', (d) => (stderr += d));
    child.on('error', (err) => {
      clearTimeout(timer);
      resolve({ status: 'failed', retryable: false, error: err.message });
    });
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

async function withConcurrencyAndRetry(fn, retries) {
  if (running >= MAX_CONCURRENT) await new Promise((r) => waiting.push(r));
  running += 1;
  try {
    for (let attempt = 0; ; attempt += 1) {
      const result = await fn();
      if (result.status !== 'failed' || !result.retryable || attempt >= retries) return result;
      await new Promise((r) => setTimeout(r, 30_000 * 2 ** attempt));
    }
  } finally {
    running -= 1;
    waiting.shift()?.();
  }
}

async function summarizeAppointment(appointmentId, { videoUrls = null, dryRun = false, retries = 2 } = {}) {
  return withConcurrencyAndRetry(() => {
    if (SUMMARIZER_URL) {
      return postJson('/summarize', { appointment_id: appointmentId, video_urls: videoUrls, dry_run: dryRun });
    }
    const args = ['-m', 'src', String(appointmentId), ...(dryRun ? ['--dry-run'] : [])];
    return spawnOnce(args);
  }, retries);
}

async function summarizeDocument(documentId, { source = null, dryRun = false, retries = 2 } = {}) {
  return withConcurrencyAndRetry(() => {
    if (SUMMARIZER_URL) {
      return postJson('/summarize-document', { document_id: documentId, source, dry_run: dryRun });
    }
    const args = ['-m', 'src.cli.document', String(documentId)];
    if (source) args.push('--source', ...(Array.isArray(source) ? source : [source]));
    if (dryRun) args.push('--dry-run');
    return spawnOnce(args);
  }, retries);
}

module.exports = { summarizeAppointment, summarizeDocument };

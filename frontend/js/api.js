/**
 * Tiny client for the NovaShop FastAPI backend.
 * Same-origin requests by default; override window.NOVASHOP_API for cross-origin dev.
 */
const BASE = (typeof window !== 'undefined' && window.NOVASHOP_API) || '';

async function jsonFetch(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = '';
    try { detail = (await res.json()).detail || ''; } catch (_) { /* ignore */ }
    throw new Error(`Request failed (${res.status}): ${detail || res.statusText}`);
  }
  return res.json();
}

export async function fetchSuggestions() {
  const data = await jsonFetch('/api/suggestions');
  return data.items || [];
}

export async function sendMessage(message, sessionId) {
  return jsonFetch('/api/chat', {
    method: 'POST',
    body: JSON.stringify({ message, session_id: sessionId }),
  });
}

export async function fetchHealth() {
  return jsonFetch('/api/health');
}

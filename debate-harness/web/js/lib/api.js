/**
 * The debate server's API, on this page's own origin. Every call carries the header the server asks of its own
 * page (X-Debate: 1), and the server's token when it has one (DEBATE_TOKEN), kept only in this browser.
 */
const TOKEN_KEY = 'debate.token'

export const config = {
  token: () => { try { return localStorage.getItem(TOKEN_KEY) } catch { return null } },
  setToken: (t) => { try { t ? localStorage.setItem(TOKEN_KEY, t.trim()) : localStorage.removeItem(TOKEN_KEY) } catch { /* storage blocked */ } },
}

/** Fired when the server wants a token this browser doesn't have. */
export const NEEDS_TOKEN = 'debate:needs-token'

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status }
}

/** What the server said, in words: its `detail`, or each field it refused. */
function said(d) {
  if (typeof d === 'string') return d
  if (Array.isArray(d)) {
    const msgs = d.map((e) => e && e.msg ? String(e.msg).replace(/^Value error, /, '') : null).filter(Boolean)
    if (msgs.length) return msgs.join('; ')
  }
  return null
}

export function headers(extra = {}) {
  const h = { 'X-Debate': '1', ...extra }
  const t = config.token()
  if (t) h.Authorization = `Bearer ${t}`
  return h
}

/** Call the API: JSON in and out, or raw bytes in ({ raw: true }). */
export async function api(method, path, body, { raw = false, signal } = {}) {
  const init = { method, signal, headers: headers(body === undefined ? {} : { 'Content-Type': raw ? 'application/octet-stream' : 'application/json' }) }
  if (body !== undefined) init.body = raw ? body : JSON.stringify(body)
  let res
  try {
    res = await fetch(`/api${path}`, init)
  } catch (e) {
    if (signal?.aborted) throw e
    throw new ApiError(0, 'The debate server isn’t answering. Is it running?')
  }
  if (!res.ok) {
    let detail = null
    try { detail = said((await res.json()).detail) } catch { /* not JSON */ }
    if (res.status === 401) window.dispatchEvent(new Event(NEEDS_TOKEN))
    throw new ApiError(res.status, detail || `${res.status} ${res.statusText}`)
  }
  return (res.headers.get('content-type') || '').includes('json') ? res.json() : res
}

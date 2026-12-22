// The browser's half of arena/crypto.py. The two must agree byte for byte.
const S = crypto.subtle, enc = new TextEncoder();
export const ZERO = '0'.repeat(64);

export function canonical(v) {
  if (v === null || typeof v === 'boolean') return String(v);
  if (typeof v === 'number') { if (!Number.isSafeInteger(v)) throw new Error('numbers must be whole'); return String(v); }
  if (typeof v === 'string') { if (!v.isWellFormed?.() && /[\ud800-\udfff]/u.test(v)) throw new Error('broken text'); return JSON.stringify(v); }
  if (Array.isArray(v)) return '[' + v.map(canonical).join(',') + ']';
  return '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ':' + canonical(v[k])).join(',') + '}';
}

const hex = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('');
const unhex = (s) => Uint8Array.from(s.match(/../g) || [], (x) => parseInt(x, 16));
export const b64 = (b) => btoa(String.fromCharCode(...new Uint8Array(b))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
export const unb64 = (s) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));
const message = (label, v) => enc.encode(`arena/${label}\n${canonical(v)}`);
const sha = async (bytes) => new Uint8Array(await S.digest('SHA-256', bytes));
export const plainHash = async (text) => hex(await sha(enc.encode(text)));
export const digest = async (label, v) => hex(await sha(message(label, v)));
export const sign = async (key, label, v) => b64(await S.sign('Ed25519', key, message(label, v)));
export async function verify(pub, label, v, sig) {
  try {
    const key = await S.importKey('raw', unb64(pub), 'Ed25519', false, ['verify']);
    return await S.verify('Ed25519', key, unb64(sig), message(label, v));
  } catch { return false; }
}

const join = (tag, ...parts) => { const out = new Uint8Array(1 + parts.reduce((n, p) => n + p.length, 0)); out[0] = tag; let at = 1; for (const p of parts) { out.set(p, at); at += p.length; } return out; };
const leaf = (tx) => sha(join(0, enc.encode(canonical(tx))));
const node = (a, b) => sha(join(1, a, b));
export async function merkleRoot(txs) {
  let row = await Promise.all(txs.map(leaf));
  if (!row.length) return hex(await sha(new Uint8Array()));
  while (row.length > 1) { const next = []; for (let i = 0; i < row.length; i += 2) next.push(i + 1 < row.length ? await node(row[i], row[i + 1]) : row[i]); row = next; }
  return hex(row[0]);
}
export async function merkleCheck(tx, path, root) {
  let h = await leaf(tx);
  for (const s of path) h = s.side === 'left' ? await node(unhex(s.hash), h) : await node(h, unhex(s.hash));
  return hex(h) === root;
}

// ---- the key pair. It is made here. The browser keeps a copy it can use but not read out; the recovery file is the only other.
export async function newKey() {
  const pair = await S.generateKey('Ed25519', true, ['sign', 'verify']);
  const jwk = await S.exportKey('jwk', pair.privateKey);
  return { jwk: { kty: jwk.kty, crv: jwk.crv, d: jwk.d, x: jwk.x }, pub: jwk.x, key: await lockedKey(jwk) };
}
export const lockedKey = (jwk) => S.importKey('jwk', { kty: 'OKP', crv: 'Ed25519', d: jwk.d, x: jwk.x }, 'Ed25519', false, ['sign']);
export const randomId = () => hex(crypto.getRandomValues(new Uint8Array(16)));

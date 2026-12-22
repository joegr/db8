/**
 * Accounts, when the server has them (GET /api/auth/config): signing up and in with an email and password, as on
 * Scythe, and the bearer token that gives, kept in this browser (api.js sends it). Without accounts there is no one
 * to sign in, and nothing here does anything.
 */
import { api, config } from './api.js'

export const auth = { config: { accounts: false }, me: null }

/** What the server offers. Asked once, as the page starts. */
export async function loadConfig() {
  try { auth.config = await api('GET', '/auth/config') } catch { auth.config = { accounts: false } }
  return auth.config
}

/** Who this browser is signed in as, or null. */
export async function whoAmI() {
  if (!auth.config.accounts || !config.token()) return (auth.me = null)
  try { auth.me = await api('GET', '/auth/me') } catch { auth.me = null }
  return auth.me
}

function keep(r) {
  config.setToken(r.token)
  auth.me = r.user
  window.dispatchEvent(new Event(SIGNED_IN))
  return r.user
}

export const SIGNED_IN = 'debate:signed-in'

export const signIn = async (email, password) => keep(await api('POST', '/auth/login', { email, password }))

export const signUp = async ({ handle, email, password, invite = '' }) =>
  keep(await api('POST', '/auth/register', { handle, email, password, invite }))

export async function signOut() {
  await api('POST', '/auth/logout').catch(() => {})       // always ends here, even if the token had expired
  config.setToken(null)
  auth.me = null
  window.dispatchEvent(new Event(SIGNED_IN))
}

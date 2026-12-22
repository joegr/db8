/** The app: hash routes, as Scythe's are (#/, #/rounds, #/debates/<id>), each page drawn into <main>. */
import { config, NEEDS_TOKEN } from './lib/api.js'
import { auth, loadConfig, SIGNED_IN, signOut, whoAmI } from './lib/auth.js'
import { clear, h } from './lib/dom.js'
import { homePage } from './pages/home.js'
import { roundPage } from './pages/round.js'
import { roundsPage } from './pages/rounds.js'
import { signInPage } from './pages/signin.js'

const app = document.getElementById('app')
const routes = [
  [/^#?\/?$/, 'home', (root) => homePage(root)],
  [/^#\/rounds$/, 'rounds', (root) => roundsPage(root)],
  [/^#\/debates\/([\w-]+)$/, null, (root, signal, id) => roundPage(root, id, signal)],
  [/^#\/sign-in$/, 'sign-in', (root) => signInPage(root, { then: afterSignIn })],
]
let afterSignIn = '#/'

let leaving = null

async function route() {
  leaving?.abort()
  const here = new AbortController()
  leaving = here
  const hash = location.hash || '#/'
  if (auth.config.accounts && !auth.me && hash !== '#/sign-in') {     // with accounts, everything else needs one
    afterSignIn = hash
    location.hash = '#/sign-in'
    return
  }
  const [, nav, page] = routes.find(([re]) => re.test(hash)) || []
  document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('active', a.dataset.nav === nav))
  if (!page) { clear(app).className = 'page'; app.append(h('p', {}, 'No such page. ', h('a', { href: '#/' }, 'Start a round.'))); return }
  const args = hash.match(routes.find(([re]) => re.test(hash))[0]).slice(1)
  try {
    await page(app, here.signal, ...args)
  } catch (e) {
    if (here.signal.aborted) return
    clear(app).className = 'page'
    app.append(h('p.error', {}, e.message || String(e)))
  }
}

// Who is signed in, in the header, with a way out.
const who = document.getElementById('who')
function drawWho() {
  clear(who)
  if (!auth.config.accounts) return
  if (auth.me) who.append(h('span.muted.small', {}, auth.me.handle), h('button.link', { onclick: async () => { await signOut(); location.hash = '#/sign-in' } }, 'Sign out'))
  else who.append(h('a', { href: '#/sign-in', dataset: { nav: 'sign-in' } }, 'Sign in'))
}
window.addEventListener(SIGNED_IN, drawWho)

// A server started with DEBATE_TOKEN asks for it once; it stays in this browser. With accounts, a refused token means
// the sign-in ended: sign in again, and come back here.
window.addEventListener(NEEDS_TOKEN, () => {
  if (auth.config.accounts) {
    config.setToken(null)
    auth.me = null
    drawWho()
    if (location.hash !== '#/sign-in') { afterSignIn = location.hash || '#/'; location.hash = '#/sign-in' }
    return
  }
  if (document.getElementById('token')) return
  const input = h('input', { type: 'text', id: 'token', placeholder: 'the server’s DEBATE_TOKEN', autocomplete: 'off' })
  const box = h('form.page.gap', { onsubmit: (e) => { e.preventDefault(); config.setToken(input.value); box.remove(); route() } },
    h('p', {}, 'This server needs its token.'), input, h('button.action', {}, 'Use it'))
  app.before(box)
})

window.addEventListener('hashchange', route)
await loadConfig()
if (auth.config.arena) Object.assign(document.getElementById('arena'), { href: auth.config.arena, hidden: false })
await whoAmI()
drawWho()
route()

/** The app: hash routes, as Scythe's are (#/, #/rounds, #/debates/<id>), each page drawn into <main>. */
import { config, NEEDS_TOKEN } from './lib/api.js'
import { clear, h } from './lib/dom.js'
import { homePage } from './pages/home.js'
import { roundPage } from './pages/round.js'
import { roundsPage } from './pages/rounds.js'

const app = document.getElementById('app')
const routes = [
  [/^#?\/?$/, 'home', (root) => homePage(root)],
  [/^#\/rounds$/, 'rounds', (root) => roundsPage(root)],
  [/^#\/debates\/([\w-]+)$/, null, (root, signal, id) => roundPage(root, id, signal)],
]
let leaving = null

async function route() {
  leaving?.abort()
  const here = new AbortController()
  leaving = here
  const hash = location.hash || '#/'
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

// A server started with DEBATE_TOKEN asks for it once; it stays in this browser.
window.addEventListener(NEEDS_TOKEN, () => {
  if (document.getElementById('token')) return
  const input = h('input', { type: 'text', id: 'token', placeholder: 'the server’s DEBATE_TOKEN', autocomplete: 'off' })
  const box = h('form.page.gap', { onsubmit: (e) => { e.preventDefault(); config.setToken(input.value); box.remove(); route() } },
    h('p', {}, 'This server needs its token.'), input, h('button.action', {}, 'Use it'))
  app.before(box)
})

window.addEventListener('hashchange', route)
route()

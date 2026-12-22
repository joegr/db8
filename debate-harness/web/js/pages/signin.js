/** Signing in, or making an account: an email and a password (and a handle, and an invite when the server asks). */
import { auth, signIn, signUp } from '../lib/auth.js'
import { clear, h } from '../lib/dom.js'

export function signInPage(root, { then = '#/' } = {}) {
  clear(root).className = 'page stack'
  let making = false
  const handle = h('input', { type: 'text', autocomplete: 'username', maxlength: 30, pattern: '[a-z0-9][a-z0-9-]{1,28}[a-z0-9]',
    title: '3–30 lowercase letters, digits or dashes, not starting or ending with a dash' })
  const email = h('input', { type: 'email', autocomplete: 'email', required: true, maxlength: 254 })
  const password = h('input', { type: 'password', autocomplete: 'current-password', required: true, maxlength: 512 })
  const invite = h('input', { type: 'text', autocomplete: 'off', maxlength: 64 })
  const errorBox = h('p.error', { hidden: true })
  const go = h('button.action', { type: 'submit' })
  const toggle = h('button.link', { type: 'button', onclick: () => { making = !making; draw() } })
  const handleField = h('label.field', {}, h('span', {}, 'Handle'), handle, h('small', {}, 'The name others see on your rounds.'))
  const inviteField = h('label.field', {}, h('span', {}, 'Invite code'), invite,
    h('small', {}, 'This server is open by invitation: ask whoever runs it for a code.'))
  const title = h('h1')

  const draw = () => {
    title.textContent = making ? 'Make an account' : 'Sign in'
    go.textContent = making ? 'Make my account' : 'Sign in'
    toggle.textContent = making ? 'I have an account: sign in' : 'New here? Make an account'
    handleField.hidden = !making
    handle.required = making
    inviteField.hidden = !making || auth.config.signup !== 'invite'
    password.autocomplete = making ? 'new-password' : 'current-password'
    errorBox.hidden = true
  }

  const form = h('form.gap', {
    onsubmit: async (ev) => {
      ev.preventDefault()
      errorBox.hidden = true
      go.disabled = true
      try {
        if (making) await signUp({ handle: handle.value.trim().toLowerCase(), email: email.value.trim(), password: password.value, invite: invite.value.trim() })
        else await signIn(email.value.trim(), password.value)
        location.hash = then === '#/sign-in' ? '#/' : then
      } catch (e) {
        errorBox.textContent = e.message
        errorBox.hidden = false
        go.disabled = false
      }
    },
  }, handleField, h('label.field', {}, h('span', {}, 'Email'), email), h('label.field', {}, h('span', {}, 'Password'), password,
    h('small', {}, 'At least 8 characters, not a common one.')),
  inviteField, errorBox, h('div.row', {}, go, toggle))
  draw()
  root.append(h('section.gap', {}, title, form))
  email.focus()
}

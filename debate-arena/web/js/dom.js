// Pages are built from elements, never from HTML text, so nothing anyone writes can become markup.
export function h(tag, props, ...kids) {
  const [name, ...classes] = tag.split('.');
  const el = document.createElement(name || 'div');
  if (classes.length) el.className = classes.join(' ');
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== 'list' && k !== 'form') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...kids.flat(Infinity).filter((x) => x != null && x !== false));
  return el;
}
let timer;
export function say(text) {
  const box = document.getElementById('say');
  box.textContent = text;
  clearTimeout(timer);
  timer = setTimeout(() => { box.textContent = ''; }, 5000);
}
// A button that runs something once at a time and says what went wrong.
export function button(text, run, kind = 'link') {
  const b = h(`button.${kind}`, { type: 'button' }, text);
  b.onclick = async () => { b.disabled = true; try { await run(b); } catch (e) { say(e.message); } finally { if (b.isConnected) b.disabled = false; } };
  return b;
}
export const link = (text, href, kind = '') => h('a' + (kind && '.' + kind), { href }, text);
export function select(label, options, value, change) {
  const s = h('select.field', { onchange: () => change?.(s.value) }, options.map(([v, t]) => h('option', { value: v, selected: v === value }, t)));
  return { el: h('label', {}, label, s), get value() { return s.value; } };
}
export const plural = (n, one, many = one + 's') => `${n.toLocaleString()} ${n === 1 ? one : many}`;
export const modelName = (id) => id.replace(/^computer:/, '');
export const person = (p) => (p === 'open' ? 'nobody yet' : p.startsWith('computer:') ? `${modelName(p)} (computer)` : p);
export const SIDE = { pro: 'Pro', con: 'Con' };
export const when = (at) => new Date(at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
export const day = (at) => new Date(at).toLocaleDateString([], { dateStyle: 'medium' });

// Card text with its marks. Offsets are UTF-16 units, which is how JavaScript counts too.
export function marked(text, spans) {
  const cuts = [...new Set([0, text.length, ...spans.flatMap((s) => [s.start_char, s.end_char])])].sort((a, b) => a - b);
  return cuts.slice(1).map((b, i) => {
    const a = cuts[i], styles = [...new Set(spans.filter((s) => s.start_char <= a && s.end_char >= b).map((s) => s.style))];
    return styles.length ? h(`mark.${styles.join('.')}`, {}, text.slice(a, b)) : text.slice(a, b);
  });
}
export function card(c, ...actions) {
  const analytic = c.kind === 'analytic';
  return h('article.card', { id: `card-${c.id}` },
    h('h3', {}, link(analytic ? 'Analytic: an argument, not evidence' : c.tag, `#/cards/${c.id}`)),
    h('p.small', {}, analytic ? c.cite : [h('strong', {}, c.cite.split(',')[0]), c.cite.slice(c.cite.split(',')[0].length), c.block && ` · ${c.block}`]),
    h(`p.body${c.spans.length ? '.cardtext' : ''}`, { 'data-card': c.id }, marked(c.text, c.spans)),
    h('div.row.small', {}, h('span.soft', {}, `#${c.id}`), c.use && h('span.soft', {}, `read in ${c.use.rounds} rounds, won ${c.use.won}`),
      c.status && c.status !== 'public' && h('span', {}, c.status === 'pending' ? 'Offered to the library, waiting for approval' : 'Only you can see this card'), actions));
}
export function resultRow(r, showTopic = true) {
  const won = r.winner === r.side;
  const how = { ballot: r.judge === 'computer' ? 'on the ballot' : 'on a person’s ballot (unrated)', resigned: 'by resignation', time: 'on time' }[r.decided];
  return h('li', {}, showTopic && h('p', {}, link(r.motion, `#/topics/${r.topic}`)),
    h('p', {}, won ? h('strong', {}, r.human) : r.human, ` (${SIDE[r.side]}) ${won ? 'beat' : 'lost to'} `, won ? r.computer : h('strong', {}, r.computer), ` ${how}`,
      r.points && `, ${r.points[r.side]}–${r.points[r.side === 'pro' ? 'con' : 'pro']}`),
    h('p.small.soft', {}, day(r.at), ' · ', link(`block ${r.height}`, `#/chain/${r.height}`)));
}

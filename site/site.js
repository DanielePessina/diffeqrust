// The small things on every page: copy, versions of a block, light or dark, `/` for search, and where you are on the page.
const all = (what, where = document) => [...where.querySelectorAll(what)]
const make = (tag, text, more = {}) => Object.assign(document.createElement(tag), { textContent: text, ...more })

// A button that copies each program. `b` are the numbers that can be dragged, so the text has their present values.
function addCopy(pre) {
  const button = make('button', 'Copy', { className: 'copy', type: 'button' })
  button.onclick = async () => {
    await navigator.clipboard.writeText(pre.querySelector('code').textContent)
    button.textContent = 'Copied'
    setTimeout(() => (button.textContent = 'Copy'), 1500)
  }
  const box = make('div', '', { className: 'box' })
  if (pre.dataset.tab) box.dataset.tab = pre.dataset.tab
  delete pre.dataset.tab
  pre.before(box)
  box.append(pre, button)
}

// Neighbours with a `data-tab` are versions of one thing. The choice stays for the next page.
function addTabs(first) {
  const versions = [first]
  while (versions.at(-1).nextElementSibling?.dataset.tab) versions.push(versions.at(-1).nextElementSibling)
  const names = versions.map(v => v.dataset.tab)
  const bar = make('div', '', { className: 'tabs' })
  bar.setAttribute('role', 'group')
  const show = name => {
    versions.forEach(v => (v.hidden = v.dataset.tab !== name))
    all('button', bar).forEach(b => b.setAttribute('aria-pressed', b.textContent === name))
  }
  for (const name of names) bar.append(make('button', name, { type: 'button', onclick: () => { show(name); localStorage[names] = name } }))
  first.before(bar)
  show(names.includes(localStorage[names]) ? localStorage[names] : names[0])
}

all('pre.code').forEach(addCopy)
all('[data-tab]').filter(v => !v.previousElementSibling?.dataset.tab).forEach(addTabs)

document.querySelector('.theme').onclick = () => {
  const root = document.documentElement
  localStorage.theme = root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
}

addEventListener('keydown', e => {
  if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey || e.target.closest('input, textarea, [contenteditable]')) return
  e.preventDefault()
  document.querySelector('.find').click()
})

// Marks the heading that the reader has reached.
const links = new Map(all('.here a').map(a => [decodeURIComponent(a.hash.slice(1)), a]))
const headings = all('main h2[id]').filter(h => links.has(h.id))
function mark() {
  const atEnd = innerHeight + scrollY >= document.body.scrollHeight - 2
  const now = atEnd ? headings.at(-1) : headings.findLast(h => h.getBoundingClientRect().top < 120)
  links.forEach((a, id) => a.toggleAttribute('aria-current', id === now?.id))
}
if (headings.length) { addEventListener('scroll', mark, { passive: true }); mark() }

// Which method? The same advice as in the table below it.
const form = document.querySelector('.chooser')
if (form) {
  const advise = () => {
    const { stiff, dae, size, rtol } = Object.fromEntries(new FormData(form))
    const tight = rtol === '1e-9'
    const [method, why] =
      dae === 'yes' ? ['BDF', 'It keeps the equation true in every step, and was the fastest on both models of this kind.']
      : stiff === 'no' ? ['Tsit5', 'A step only evaluates your equations, so it costs little.']
      : stiff === 'yes' && size === 'small' && tight ? ['Rodas5P', 'It needs no iterations in a step, which suits small stiff models at a tight tolerance.']
      : ['BDF', stiff === 'unknown' ? 'It solves models of both kinds. Then time Tsit5 too, which is faster if the model is not stiff.' : 'It was the fastest on most stiff models that we timed.']
    form.querySelector('output').replaceChildren(make('code', `model.solve(t, solver=${method}(${tight ? 'rtol=1e-9, atol=1e-12' : ''}))`), make('span', why))
  }
  form.oninput = advise
  form.onsubmit = e => e.preventDefault()
  advise()
}

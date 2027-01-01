// The plots. Their numbers come from diffeqrust itself: assets/live.wasm is site/live, compiled for the browser.
const figures = [...document.querySelectorAll('[data-plot]')]
if (figures.length) {
  const { instance } = await WebAssembly.instantiateStreaming(fetch(new URL('live.wasm', import.meta.url)))
  const rust = instance.exports

  // What a function of site/live gave, as an array. Its first number says how many follow.
  function take(given) {
    const at = rust.numbers(given)
    const count = new Float64Array(rust.memory.buffer, at, 1)[0]
    const numbers = new Float64Array(rust.memory.buffer, at + 8, count).slice()
    rust.drop_numbers(given)
    return numbers
  }
  const HOURS = 48, SAVED = 193
  const tanks = ({ k2, first, second, at }) => take(rust.tanks(k2, first, second, at))
  const usual = { k2: 0.1, first: 100, second: 50, at: 24 }

  const line = (ys, x, y) => Array.from(ys, (v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('')
  const curve = (d, kind) => `<path class="curve ${kind}" d="${d}"/>`
  function size(svg, height) {
    const width = svg.clientWidth
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`)
    svg.style.height = `${height}px`
    return width
  }

  // The large plot: the curve, the amounts that are added, and below it a fine line for each time at which the solver evaluated the model.
  function drawTanks(figure, values) {
    const svg = figure.querySelector('svg'), height = 330, width = size(svg, height)
    const numbers = tanks(values), saved = numbers.slice(0, SAVED), looked = numbers.slice(SAVED)
    const left = 34, right = width - 12, floor = height - 56, top = 30
    const highest = Math.max(20, ...saved), gap = [5, 10, 20, 50].find(g => highest / g <= 5) ?? 100
    const x = t => left + (right - left) * t / HOURS, y = v => floor - (floor - top) * v / (highest * 1.05)
    let out = ''
    for (let v = 0; v <= highest; v += gap) out += `<line class="grid" x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`
    for (const [t, amount] of [[0, values.first], [values.at, values.second]]) {
      if (!amount) continue
      const late = x(t) > right - 90
      out += `<line class="jump" x1="${x(t)}" x2="${x(t)}" y1="${floor}" y2="8"/><text class="jump" x="${x(t) + (late ? -7 : 7)}" y="17" text-anchor="${late ? 'end' : 'start'}">${amount} ${t ? `at ${t} h` : 'at the start'}</text>`
    }
    const path = line(saved, i => x(i / 4), y)
    out += `<path class="below" d="${path}L${x(HOURS)} ${floor}L${left} ${floor}Z"/>` + curve(path, 'blue')
    out += `<path class="looked" d="${Array.from(looked, t => `M${x(t).toFixed(1)} ${floor + 6}v8`).join('')}"/>`
    for (const t of [0, 12, 24, 36, 48]) out += `<text x="${x(t)}" y="${floor + 31}" text-anchor="${t === 48 ? 'end' : t ? 'middle' : 'start'}">${t}${t === 48 ? ' h' : ''}</text>`
    out += `<text x="${left}" y="${height - 4}">Fine lines: where the solver evaluates the model</text>`
    svg.innerHTML = out + '<g class="reader" visibility="hidden"><line y1="8"/><circle r="4.5"/><text></text></g>'

    // The value at the pointer.
    const reader = svg.querySelector('.reader')
    svg.onpointermove = e => {
      const at = Math.min(SAVED - 1, Math.max(0, Math.round((e.clientX - svg.getBoundingClientRect().left - left) / (right - left) * (SAVED - 1))))
      const [px, py, label] = [x(at / 4), y(saved[at]), reader.querySelector('text')]
      reader.setAttribute('visibility', 'visible')
      for (const [name, v] of Object.entries({ x1: px, x2: px, y2: floor })) reader.querySelector('line').setAttribute(name, v)
      reader.querySelector('circle').setAttribute('cx', px)
      reader.querySelector('circle').setAttribute('cy', py)
      const late = px > right - 110
      label.textContent = `${saved[at].toFixed(1)} at ${at / 4} h`
      label.setAttribute('x', px + (late ? -10 : 10))
      label.setAttribute('y', Math.max(44, py - 10))
      label.setAttribute('text-anchor', late ? 'end' : 'start')
    }
    svg.onpointerleave = () => reader.setAttribute('visibility', 'hidden')
  }

  // The three small ones: only the shape.
  function drawSmall(figure, curves, low, high, words) {
    const svg = figure.querySelector('svg'), height = 150, width = size(svg, height)
    const y = v => height - 24 - (height - 32) * (v - low) / (high - low)
    svg.innerHTML = `<line class="ground" x1="0" x2="${width}" y1="${y(0)}" y2="${y(0)}"/>`
      + curves.map(([ys, kind]) => curve(line(ys, i => width * i / (ys.length - 1), y), kind)).join('')
      + words.map(([text, part, v, kind]) => `<text class="${kind}" x="${width * part}" y="${y(v)}" text-anchor="${part === 1 ? 'end' : 'start'}">${text}</text>`).join('')
  }
  const every = (numbers, step, from) => numbers.filter((_, i) => i % step === from)
  const small = {
    stiff(figure) {
      const y = take(rust.robertson())
      drawSmall(figure, [[every(y, 3, 0), 'blue'], [every(y, 3, 2), 'orange']], 0, 1.05, [['A', 0, 0.86, 'blue'], ['C', 1, 0.8, 'orange'], ['1 ms', 0, -0.17, ''], ['28 h', 1, -0.17, '']])
    },
    many(figure) {
      const solves = Array.from({ length: 40 }, (_, i) => [tanks({ ...usual, k2: 0.03 + 0.012 * i }).slice(0, SAVED), 'faint'])
      drawSmall(figure, solves, 0, 95, [['0 h', 0, -15, ''], ['48 h', 1, -15, '']])
    },
    derivative(figure) {
      const [less, more] = [0.0999, 0.1001].map(k2 => tanks({ ...usual, k2 }).slice(0, SAVED))
      drawSmall(figure, [[more.map((v, i) => (v - less[i]) / 0.0002), 'green']], -400, 60, [['change of lower with k2', 0.3, 18, 'green'], ['0 h', 0, -470, ''], ['48 h', 1, -470, '']])
    },
  }

  const knobs = [...document.querySelectorAll('[data-knob]')]
  const values = () => ({ ...usual, ...Object.fromEntries(knobs.map(k => [k.dataset.knob, +k.textContent])) })
  const draw = figure => figure.dataset.plot === 'tanks' ? drawTanks(figure, 'knobs' in figure.dataset ? values() : usual) : small[figure.dataset.plot](figure)

  // A number in the program that can be dragged to either side, or changed with the arrow keys.
  for (const knob of knobs) {
    const [min, max, step] = ['min', 'max', 'step'].map(name => +knob.dataset[name])
    const digits = (knob.dataset.step.split('.')[1] ?? '').length
    const set = v => {
      knob.textContent = +Math.min(max, Math.max(min, Math.round(v / step) * step)).toFixed(digits)
      knob.setAttribute('aria-valuenow', knob.textContent)
      figures.filter(f => 'knobs' in f.dataset).forEach(draw)
    }
    knob.tabIndex = 0
    for (const [name, v] of Object.entries({ role: 'slider', 'aria-valuemin': min, 'aria-valuemax': max, 'aria-valuenow': knob.textContent })) knob.setAttribute(name, v)
    let from = null
    knob.onpointerdown = e => { from = [e.clientX, +knob.textContent]; knob.setPointerCapture(e.pointerId); knob.focus(); e.preventDefault() }
    knob.onpointermove = e => { if (from) set(from[1] + (e.clientX - from[0]) / 200 * (max - min)) }
    knob.onpointerup = knob.onpointercancel = () => (from = null)
    knob.onkeydown = e => {
      const by = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key]
      if (by) { set(+knob.textContent + by * step); e.preventDefault() }
    }
  }
  const sizes = new ResizeObserver(entries => entries.forEach(e => draw(e.target)))
  figures.forEach(f => sizes.observe(f))
}

// One instanced draw call: 8,000 cubes that morph between shapes on the GPU as the page scrolls.
const COUNT = 20 ** 3
const TAU = Math.PI * 2
const MAX_DPR = 1.5
const MIN_QUALITY = 0.5
const SLOW_FRAME = 1000 / 40
const FOCAL = 2.4
const NEAR = 1
const FAR = 40
const DEPTH_SCALE = (FAR + NEAR) / (NEAR - FAR)
const DEPTH_SHIFT = 2 * FAR * NEAR / (NEAR - FAR)
const NARROW = matchMedia('(max-width: 760px)')
const STILL = matchMedia('(prefers-reduced-motion: reduce)')

// A Menger sponge keeps the 20 of 27 sub-cubes that have at most one centred axis.
const KEPT = [...Array(27).keys()]
  .map(i => [i % 3 - 1, (i / 3 | 0) % 3 - 1, (i / 9 | 0) - 1])
  .filter(p => p.filter(v => v === 0).length < 2)

const sponge = i => {
  const cells = [KEPT[i / 400 | 0], KEPT[(i / 20 | 0) % 20], KEPT[i % 20]]
  return [0, 1, 2].map(axis => cells.reduce((sum, c, depth) => sum + c[axis] * 2 / 3 ** (depth + 1), 0))
}
const strata = i => [(i % 40 - 19.5) * 0.06, ((i / 1600 | 0) - 2) * 0.42, ((i / 40 | 0) % 40 - 19.5) * 0.06]
const wave = i => [(i % 100 - 49.5) * 0.034, 0, ((i / 100 | 0) - 39.5) * 0.034]
const ring = i => {
  const around = (i / 50 | 0) / 160 * TAU
  const tube = i % 50 / 50 * TAU
  const r = 1.05 + 0.36 * Math.cos(tube)
  return [r * Math.cos(around), 0.36 * Math.sin(tube), r * Math.sin(around)]
}

// One row per page section, in order. The shader has effects tied to shapes 0 (sponge) and 2 (wave).
const SHAPES = [
  { at: sponge, size: 2 / 27 * 0.94, pitch: 0.615 },
  { at: strata, size: 0.05, pitch: 0.42 },
  { at: wave, size: 0.028, pitch: 0.6 },
  { at: ring, size: 0.034, pitch: 0.75 },
]
const STAGES = [...SHAPES, SHAPES[0]]

const VERTEX = `#version 300 es
in vec3 corner, normal, p0, p1, p2, p3;
in float seed;
uniform float stage, time, intro, aspect, zoom;
uniform vec2 turn, offset, pointer;
uniform float sizes[5];
out vec3 color;

vec3 shape(int i) {
  if (i == 1) return p1;
  if (i == 2) return p2 + vec3(0, .16 * sin(p2.x * 3. + time) + .12 * sin(p2.z * 4. - time * .7 + p2.x), 0);
  if (i == 3) return p3;
  return p0;
}
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }
vec3 view(vec3 v) { v.xz = rot(turn.x) * v.xz; v.yz = rot(turn.y) * v.yz; return v; }

void main() {
  int from = min(int(stage), 3);
  float t = smoothstep(0., 1., clamp((stage - float(from)) * 1.6 - seed * .6, 0., 1.));
  float flight = sin(t * 3.14159);
  vec3 a = shape(from), b = shape(from + 1);
  vec3 p = mix(a, b, t);
  p.xz = rot(flight * (.5 + seed)) * p.xz * (1. + flight * .35);

  float arrive = smoothstep(0., 1., clamp(intro * 1.6 - seed * .6, 0., 1.));
  vec3 drift = vec3(sin(seed * 91.), cos(seed * 57.), sin(seed * 23.));
  p += drift * (1. - arrive) * 4.;

  float spin = (flight + 1. - arrive) * 4. * (seed - .5);
  vec3 c = corner, n = normal;
  c.xy = rot(spin) * c.xy; n.xy = rot(spin) * n.xy;
  c *= mix(sizes[from], sizes[from + 1], t) * arrive;

  vec3 center = view(p);
  center.z -= zoom;
  vec2 away = center.xy * ${FOCAL} / -center.z + offset * vec2(aspect, 1.) - pointer * vec2(aspect, 1.);
  float push = exp(-dot(away, away) * 14.);
  center += vec3(normalize(away + 1e-4) * .12, .3) * push;

  vec3 v = center + view(c);
  gl_Position = vec4(v.x * ${FOCAL} / aspect, v.y * ${FOCAL}, ${DEPTH_SCALE} * v.z + ${DEPTH_SHIFT}, -v.z);
  gl_Position.xy += offset * gl_Position.w;

  vec3 lit = view(n);
  float isSponge = from == 0 ? 1. - t : from == 3 ? t : 0.;
  float isWave = from == 1 ? t : from == 2 ? 1. - t : 0.;
  float open = mix(1., smoothstep(.1, 1., max(abs(p.x), max(abs(p.y), abs(p.z)))), isSponge);
  color = mix(vec3(.012, .27, .24), vec3(.44, .78, .67), max(dot(lit, normalize(vec3(-.7, .35, .6))), 0.));
  color = mix(color, vec3(.86, .97, .91), pow(max(lit.y, 0.), 2.) * .75);
  color = mix(color, vec3(1), smoothstep(.12, .26, p.y) * isWave * .7);
  color = mix(vec3(.008, .176, .173), color, mix(.25, 1., open) * smoothstep(-zoom - 2.4, -zoom + .6, v.z));
  color += push * .12;
}`

const FRAGMENT = `#version 300 es
precision mediump float;
in vec3 color;
out vec4 pixel;
void main() { pixel = vec4(color, 1); }`

const canvas = document.querySelector('canvas')
const gl = canvas.getContext('webgl2')
if (gl) start()

function start() {
  const program = link()
  gl.useProgram(program)
  gl.enable(gl.DEPTH_TEST)

  const { corners, normals } = cube()
  attribute('corner', corners, 3, 0)
  attribute('normal', normals, 3, 0)
  SHAPES.forEach(({ at }, i) => attribute(`p${i}`, Array.from({ length: COUNT }, (_, n) => at(n)).flat(), 3, 1))
  attribute('seed', Array.from({ length: COUNT }, Math.random), 1, 1)

  const uniform = name => gl.getUniformLocation(program, name)
  const u = Object.fromEntries(
    ['stage', 'time', 'intro', 'aspect', 'zoom', 'turn', 'offset', 'pointer'].map(name => [name, uniform(name)]))
  gl.uniform1fv(uniform('sizes'), STAGES.map(s => s.size))

  const sections = [...document.querySelectorAll('section')].slice(1)
  const pointer = { x: 9, y: 9, toX: 9, toY: 9 }
  let stage = 0, target = 0, time = 0, last = 0, pace = 1000 / 60, quality = 1, frame = 0

  // Each section adds one stage as its top rises from 90% to 40% of the viewport height.
  const readScroll = () => {
    target = sections.reduce((sum, el) =>
      sum + Math.min(1, Math.max(0, 0.9 - el.getBoundingClientRect().top / innerHeight) / 0.5), 0)
  }
  const resize = () => {
    const dpr = Math.min(devicePixelRatio, MAX_DPR) * quality
    canvas.width = innerWidth * dpr
    canvas.height = innerHeight * dpr
    gl.viewport(0, 0, canvas.width, canvas.height)
  }
  const draw = () => {
    const from = Math.min(stage | 0, SHAPES.length - 1)
    const pitch = STAGES[from].pitch + (STAGES[from + 1].pitch - STAGES[from].pitch) * (stage - from)
    const narrow = NARROW.matches
    const aspect = innerWidth / innerHeight
    canvas.style.opacity = narrow ? 1 - 0.75 * Math.min(stage, 1) : 1
    gl.uniform1f(u.stage, stage)
    gl.uniform1f(u.time, time)
    gl.uniform1f(u.intro, STILL.matches ? 1 : Math.min(time / 2.2, 1))
    gl.uniform1f(u.aspect, aspect)
    gl.uniform1f(u.zoom, narrow ? Math.max(6.5, 4.6 / aspect) : Math.max(6, 10 / aspect))
    gl.uniform2f(u.turn, Math.PI / 4 + time * 0.12, pitch)
    gl.uniform2f(u.offset, narrow ? 0 : 0.46, narrow ? 0.38 * (1 - Math.min(stage, 1)) : 0)
    gl.uniform2f(u.pointer, pointer.x, pointer.y)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, COUNT)
  }
  const tick = now => {
    const dt = Math.min(now - (last || now), 100)
    last = now
    time += dt / 1000
    const ease = 1 - Math.exp(-dt / 140)
    stage += (target - stage) * ease
    pointer.x += (pointer.toX - pointer.x) * ease
    pointer.y += (pointer.toY - pointer.y) * ease

    pace += (dt - pace) * 0.03
    if (pace > SLOW_FRAME && quality > MIN_QUALITY) {
      quality = Math.max(MIN_QUALITY, quality * 0.8)
      pace = 1000 / 60
      resize()
    }
    draw()
    frame = requestAnimationFrame(tick)
  }
  // Reduced motion gets a still image per section. A hidden tab gets no frames.
  const refresh = () => {
    cancelAnimationFrame(frame)
    last = 0
    readScroll()
    if (document.hidden) return
    if (!STILL.matches) return void (frame = requestAnimationFrame(tick))
    stage = Math.round(target)
    draw()
  }

  addEventListener('scroll', () => STILL.matches ? refresh() : readScroll(), { passive: true })
  addEventListener('resize', () => { resize(); refresh() })
  document.addEventListener('visibilitychange', refresh)
  STILL.addEventListener('change', refresh)
  addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse') return
    pointer.toX = e.clientX / innerWidth * 2 - 1
    pointer.toY = 1 - e.clientY / innerHeight * 2
  }, { passive: true })

  resize()
  refresh()

  function attribute(name, data, size, divisor) {
    const at = gl.getAttribLocation(program, name)
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW)
    gl.enableVertexAttribArray(at)
    gl.vertexAttribPointer(at, size, gl.FLOAT, false, 0, 0)
    gl.vertexAttribDivisor(at, divisor)
  }
}

function link() {
  const program = gl.createProgram()
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type)
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program, shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program))
  return program
}

function cube() {
  const corners = [], normals = []
  for (const axis of [0, 1, 2]) for (const side of [-1, 1])
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) {
      const corner = [], normal = [0, 0, 0]
      corner[axis] = side / 2
      corner[(axis + 1) % 3] = a / 2
      corner[(axis + 2) % 3] = b / 2
      normal[axis] = side
      corners.push(...corner)
      normals.push(...normal)
    }
  return { corners, normals }
}

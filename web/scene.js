// The 3D racket and ball behind the training story (story.js). Everything is built from formulas,
// so there are no model or image files. `draw(p, wait)` paints the scene for position p, where the
// whole number is the chapter: 2.5 is halfway through chapter 2. `wait` goes from 0 to 1 while the scene waits at one p
// for the code guide, and turns things gently. The same numbers always give the same picture.
import * as THREE from "https://unpkg.com/three@0.170.0/build/three.module.min.js";
import { RALLY, BOUNCES, ERRORS } from "./story.js";

const { PI, sin, cos, sqrt, abs, min, max, exp, floor } = Math;
const clamp = (x) => min(1, max(0, x));
const ease = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

// A path through poses: [p, numbers] pairs, with a smooth move from each one to the next.
const track = (keys) => (p) => {
  const i = keys.findIndex(([at]) => at > p);
  if (i === 0) return keys[0][1];
  if (i < 0) return keys[keys.length - 1][1];
  return mix(keys[i - 1][1], keys[i][1], ease(keys[i - 1][0], keys[i][0], p));
};

// ---------- Racket: origin at the middle of the head, 6 units long, like the real proportions ----------
const A = 1.3, B = 1.55, GAP = 0.15, BUTT = 4.35;

class Along extends THREE.Curve {
  constructor(at) { super(); this.at = at; }
  getPoint(t) { return new THREE.Vector3(...this.at(t)); }
}
const tube = (at, steps, r, sides, closed = false) => new THREE.TubeGeometry(new Along(at), steps, r, sides, closed);

function merge(list) {
  const out = new THREE.BufferGeometry(), index = [];
  let start = 0;
  for (const g of list) { for (const i of g.index.array) index.push(i + start); start += g.attributes.position.count; }
  for (const name of ["position", "normal"]) {
    const data = new Float32Array(start * 3);
    let at = 0;
    for (const g of list) { data.set(g.attributes[name].array, at); at += g.attributes[name].array.length; }
    out.setAttribute(name, new THREE.BufferAttribute(data, 3));
  }
  return out.setIndex(index);
}

function gripTexture() {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = c.height = 256;
  g.fillStyle = "#9a9fa1"; g.fillRect(0, 0, 256, 256);
  g.strokeStyle = "#2c3133"; g.lineWidth = 7;
  for (let y = -64; y < 320; y += 42.67) { g.beginPath(); g.moveTo(0, y + 42.67); g.lineTo(256, y); g.stroke(); }
  for (let i = 0; i < 2600; i++) { g.fillStyle = i % 2 ? "rgb(0 0 0 / .14)" : "rgb(255 255 255 / .1)"; g.fillRect((i * 97) % 256, (i * 61.7) % 256, 2, 2); }
  return new THREE.CanvasTexture(c);
}

function racketParts() {
  const oval = (t) => { const a = t * 2 * PI, y = B * cos(a); return [A * sin(a) * (1 + 0.035 * cos(a)), y, 0]; };
  const arm = (side) => {
    const path = new THREE.CatmullRomCurve3([[0.9, -1.12], [0.66, -1.62], [0.36, -2.2], [0.13, -2.62], [0.1, -2.95]].map(([x, y]) => new THREE.Vector3(side * x, y, 0)));
    return new THREE.TubeGeometry(path, 40, 0.085, 12);
  };
  const strings = [];
  for (let i = -8; i <= 8; i++) {
    const x = i * GAP, h = B * sqrt(max(0, 1 - (x / A) ** 2));
    strings.push(tube((t) => { const y = -h + 2 * h * t; return [x, y, 0.016 * cos(PI * (y / GAP + i))]; }, 110, 0.0125, 5));
  }
  for (let j = -9; j <= 9; j++) {
    const y = j * GAP, w = A * sqrt(max(0, 1 - (y / B) ** 2));
    strings.push(tube((t) => { const x = -w + 2 * w * t; return [x, y, -0.016 * cos(PI * (x / GAP + j))]; }, 90, 0.0125, 5));
  }
  const shaft = new THREE.CylinderGeometry(0.17, 0.19, 0.36, 16); shaft.translate(0, -2.84, 0);
  return {
    frame: merge([tube(oval, 180, 0.095, 14, true), arm(1), arm(-1), shaft]),
    stripe: tube((t) => { const [x, y] = oval(0.27 + t * 0.12); return [x * 1.062, y * 1.062, 0]; }, 40, 0.036, 8),
    strings: merge(strings),
    grip: new THREE.CylinderGeometry(0.185, 0.195, 1.32, 8).translate(0, -3.62, 0),
    butt: new THREE.CylinderGeometry(0.2, 0.245, 0.14, 8).translate(0, -4.3, 0),
  };
}

function makeRacket(parts, shared, color, accent) {
  const racket = new THREE.Group();
  const paint = new THREE.MeshPhysicalMaterial({ color, roughness: 0.32, metalness: 0.25, clearcoat: 1, clearcoatRoughness: 0.12 });
  const add = (shape, material, deep = 1) => { const m = new THREE.Mesh(shape, material); m.scale.z = deep; racket.add(m); return m; };
  add(parts.frame, paint, 1.65);
  const flash = new THREE.MeshPhysicalMaterial({ color: accent, roughness: 0.3, clearcoat: 1 });
  add(parts.stripe, flash, 2.6);
  add(parts.stripe, flash, 2.6).rotation.y = PI;
  add(parts.strings, shared.string);
  add(parts.grip, shared.grip, 1.12);
  add(parts.butt, shared.butt, 1.12);
  return racket;
}

// ---------- Ball ----------
// The seam of a tennis ball is one closed curve on the sphere.
const seam = (t) => [0.72 * cos(t) + 0.28 * cos(3 * t), 0.72 * sin(t) - 0.28 * sin(3 * t), 2 * sqrt(0.72 * 0.28) * sin(2 * t)];

function seamTexture(back, line, width = 1024) {
  const c = document.createElement("canvas"), g = c.getContext("2d"), W = (c.width = width), H = (c.height = width / 2);
  g.fillStyle = back; g.fillRect(0, 0, W, H);
  g.fillStyle = line;
  for (let i = 0; i < 1600; i++) {
    const [x, y, z] = seam((i / 1600) * 2 * PI), tilt = Math.acos(y), u = ((Math.atan2(z, -x) / (2 * PI)) + 1) % 1, r = 0.04;
    for (const wrap of [-1, 0, 1]) { g.beginPath(); g.ellipse((u + wrap) * W, (tilt / PI) * H, (r / max(0.1, sin(tilt)) / (2 * PI)) * W, (r / PI) * H, 0, 0, 2 * PI); g.fill(); }
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.RepeatWrapping; t.anisotropy = 8;
  return t;
}

// Felt: one solid sphere plus thin shells around it. Each shell keeps only the tips of taller fibers.
function makeBall() {
  const LAYERS = 14, shape = new THREE.InstancedBufferGeometry().copy(new THREE.SphereGeometry(1, 96, 64));
  shape.instanceCount = LAYERS;
  shape.setAttribute("layer", new THREE.InstancedBufferAttribute(Float32Array.from({ length: LAYERS }, (_, i) => i / (LAYERS - 1)), 1));
  const material = new THREE.ShaderMaterial({
    uniforms: { seam: { value: seamTexture("#000", "#fff", 2048) }, felt: { value: new THREE.Color("#d9ec2b") }, line: { value: new THREE.Color("#f4f5e6") } },
    vertexShader: `
      attribute float layer; varying float vLayer; varying vec3 vP, vN; varying vec2 vUv;
      void main() {
        vLayer = layer; vP = position; vUv = uv; vN = normalize(normalMatrix * normal);
        vec3 p = position * (1.0 + layer * 0.05); 
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }`,
    fragmentShader: `
      uniform sampler2D seam; uniform vec3 felt, line; varying float vLayer; varying vec3 vP, vN; varying vec2 vUv;
      float hash(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
      float noise(vec3 p) {
        vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
        return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
                   mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
      }
      void main() {
        float s = smoothstep(0.3, 0.7, texture2D(seam, vUv).r);
        vec3 q = vP + 0.03 * vec3(noise(vP * 14.0), noise(vP * 14.0 + 9.0), noise(vP * 14.0 + 21.0));
        float fiber = noise(q * 78.0) * 0.75 + noise(q * 30.0) * 0.35;
        if (vLayer > 0.0 && (s > 0.4 || fiber < 0.28 + vLayer * 0.62)) discard;
        vec3 n = normalize(vN);
        float key = clamp((dot(n, normalize(vec3(0.45, 0.8, 0.65))) + 0.3) / 1.3, 0.0, 1.0);
        float light = 0.26 + 0.1 * n.y + 0.86 * key * key + 0.2 * pow(1.0 - clamp(n.z, 0.0, 1.0), 3.0);
        vec3 color = mix(felt * mix(0.62, 1.06, vLayer) * (0.86 + 0.24 * noise(vP * 9.0)), line * 0.9, s);
        gl_FragColor = vec4(color * light, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  const ball = new THREE.Mesh(shape, material);
  ball.frustumCulled = false;
  return ball;
}

function shadowTexture() {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = c.height = 128;
  const fade = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  fade.addColorStop(0, "rgb(0 0 0 / .8)"); fade.addColorStop(0.5, "rgb(0 0 0 / .32)"); fade.addColorStop(1, "rgb(0 0 0 / 0)");
  g.fillStyle = fade; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

// Soft studio lights for the lacquer to reflect.
function studio(renderer) {
  const room = new THREE.Scene(), panel = (w, h, x, y, z, power) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(power), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
  };
  room.background = new THREE.Color(0.09, 0.1, 0.12);
  panel(7, 3, 0, 8, 3, 11); panel(1.6, 9, -8, 1, 3, 9); panel(2.5, 7, 8, 2, -1, 6); panel(8, 1.2, 0, -6, 6, 1.6);
  const maker = new THREE.PMREMGenerator(renderer), map = maker.fromScene(room, 0.025).texture;
  maker.dispose();
  return map;
}

// ---------- Where everything is at each moment ----------
// Which side of the screen the action is on: 1 right, -1 left, 0 the whole width.
const SIDE = track([[0.85, [1]], [1.15, [-1]], [1.88, [-1]], [2.12, [1]], [2.88, [1]], [3.14, [-1]], [3.86, [-1]], [4.16, [1]], [4.88, [1]], [5.08, [0]], [5.92, [0]], [6.14, [-1]]]);
// Racket poses: x, y, z, then rotation x, y, z, then size.
const FIRST = track([
  [-0.35, [0.5, -7, 0, 0.3, -2.2, 0.7, 0.86]], [0.24, [0.05, 0.95, 0, -0.15, -0.6, -0.42, 0.86]], [0.85, [0.15, 1, 0, -0.1, 0.5, -0.28, 0.86]],
  [1.15, [2.5, 9, -2, -0.6, 2, -1.2, 0.7]], [1.5, [2.5, 9, -2, -0.6, 2, -1.2, 0.7]], [1.501, [2.6, -9, 0, 0, -1, -0.4, 0.5]], [1.88, [2.6, -9, 0, 0, -1, -0.4, 0.5]], [2.13, [1.95, 0.15, 0, 0, -0.95, -0.22, 0.52]], [2.88, [1.95, 0.15, 0, 0, -0.95, -0.22, 0.52]],
  [3.9, [0, 0, 0, 0, 0, 0, 0.6]], [4.3, [0, -0.05, 0, 0, 0, 0, 1.55]], [4.88, [0, 0, 0, -0.12, -0.34, 0.05, 1.68]],
  [5.12, [2, -11, 0, -0.5, -1.4, 0.6, 1.4]], [6, [-4, -9, -1.5, -1.5, 0, 1, 0.8]], [6.4, [-1.1, -1.62, -1.3, -1.5, 0, 0.95, 0.72]],
]);
const SECOND = track([[1.88, [-2.6, -9, 0, 0, 1, 0.4, 0.5]], [2.13, [-1.95, 0.15, 0, 0, 0.95, 0.22, 0.52]], [2.88, [-1.95, 0.15, 0, 0, 0.95, 0.22, 0.52]], [3.1, [-1, -4, 0, 0, 0.2, 0, 0.6]], [3.6, [-1, -9, 0, 0, 0.2, 0, 0.6]]]);
// Ball: x, y, z, size.
const BALL = track([
  [-0.35, [-7, 5, 0, 0.6]], [0.24, [1.35, -1.55, 1.2, 0.6]], [0.85, [1.05, -1.4, 1.2, 0.64]], [1.05, [0, 0, 0, 0.1]], [1.86, [0, 0, 0, 0.1]], [2, [0, 0, 0, 0.8]],
  [RALLY[0], [1.62, 0.2, 0.25, 0.27]], [RALLY[1], [-5, -2, 0.25, 0.27]], [3.0, [-3, -5, 1.6, 0.4]], [3.3, [1.3, -1.75, 1.5, 0.46]], [3.86, [1.45, -1.75, 1.5, 0.46]],
  [4.25, [1.35, 2.15, 1, 0.38]], [4.85, [1.45, 2, 1, 0.38]],
]);
const LOOK = track([[5.95, [0, 0]], [6.3, [2.3, -0.75]]]);      // camera height, and the height it looks at
const FLOOR = -1.75;

export function makeScene(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "high-performance" });
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene(), stage = new THREE.Group(), camera = new THREE.PerspectiveCamera(35, 1, 0.1, 60);
  scene.add(stage);
  scene.environment = studio(renderer);
  const sun = new THREE.DirectionalLight("#fff", 2.2);
  sun.position.set(3, 6, 5);
  scene.add(sun);

  const shared = {
    string: new THREE.MeshStandardMaterial({ color: "#f3efe2", roughness: 0.45 }),
    grip: new THREE.MeshStandardMaterial({ map: gripTexture(), roughness: 0.9, flatShading: true, color: "#8d9294" }),
    butt: new THREE.MeshStandardMaterial({ color: "#1b2022", roughness: 0.6 }),
  };
  // The fan: scoreboard black, chalk white, then the three surfaces.
  const parts = racketParts();
  const rackets = [["#10171a", "#f4f5e6"], ["#eceee6", "#10171a"], ["#c4562c", "#f4f5e6"], ["#4f8f2b", "#f4f5e6"], ["#3f7fe0", "#f4f5e6"]].map(([c, a]) => makeRacket(parts, shared, c, a));
  stage.add(...rackets);

  const ball = makeBall();
  stage.add(ball);

  // One small ball for every 1,000 training points. They gather into one big ball.
  const COUNT = 1643, swarm = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 18, 12),
    new THREE.MeshStandardMaterial({ map: seamTexture("#d5e83a", "#fbfbf0", 256), roughness: 1, envMapIntensity: 0.55, toneMapped: false }), COUNT);
  swarm.material.map.colorSpace = THREE.SRGBColorSpace;
  swarm.frustumCulled = false;
  stage.add(swarm);
  const spots = Array.from({ length: COUNT }, (_, i) => {
    const y = 1 - (2 * (i + 0.5)) / COUNT, r = sqrt(1 - y * y), a = i * PI * (3 - sqrt(5)), rnd = (k) => { const v = sin(i * 12.9898 + k * 78.233) * 43758.5453; return v - floor(v); };
    return { home: [r * cos(a), y, r * sin(a)], from: [(rnd(1) - 0.5) * 17, 4.5 + rnd(2) * 9, (rnd(3) - 0.5) * 8], wait: rnd(4) * 0.22, deep: 0.94 + rnd(5) * 0.12 };
  });

  // Attention: a dot where a shot (row) looks at itself or an earlier one (column).
  const dots = [];
  const dotShape = new THREE.SphereGeometry(0.066, 20, 14), dotPaint = new THREE.MeshStandardMaterial({ color: "#e4f046", emissive: "#a9b81f", emissiveIntensity: 0.7, roughness: 0.5, toneMapped: false });
  for (let row = 0; row < 5; row++) for (let col = 0; col <= row; col++) {
    const dot = new THREE.Mesh(dotShape, dotPaint);
    dot.position.set((col - 2) * 3 * GAP, (2 - row) * 3 * GAP, 0.05);
    dots.push({ dot, row, col });
    rackets[0].add(dot);
  }

  // The path of the bouncing ball, the floor, and a painted line.
  const white = new THREE.MeshBasicMaterial({ color: "#fff", toneMapped: false });
  const crumbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.022, 8, 6), white, 240);
  crumbs.frustumCulled = false;
  stage.add(crumbs);
  const base = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.03), white);
  stage.add(base);
  // The corner of a court: one line towards the camera, one away to the left. The ball lands on the first.
  const chalk = new THREE.Group(), TILT = 0.2, FROM_CORNER = 1.7;
  const lineTo = (length, x, z) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(x ? length : 0.34, x ? 0.34 : length), white); m.rotation.x = -PI / 2; m.position.set(x * length / 2, 0, z * length / 2); chalk.add(m); };
  lineTo(11, 0, 1); lineTo(16, -1, 0);
  chalk.children[1].position.set(-8 + 0.17, 0, 0.17);
  chalk.rotation.y = -TILT;
  stage.add(chalk);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: shadowTexture(), transparent: true, depthWrite: false }));
  const mark = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: shadow.material.map, transparent: true, depthWrite: false }));
  shadow.rotation.x = -PI / 2; mark.rotation.set(-PI / 2, 0, -0.1);
  stage.add(shadow, mark);

  let half = 5, wide = true, short = false;
  const place = (object, [x, y, z, rx, ry, rz, s]) => { object.position.set(x, y, z); object.rotation.set(rx, ry, rz); object.scale.setScalar(s); };
  const at = new THREE.Matrix4(), spin = new THREE.Quaternion(), where = new THREE.Vector3(), size = new THREE.Vector3(), turn = new THREE.Euler();

  // Height of the training bounces, `q` bounces in. The drop before the first one comes from off screen.
  const TOP = 3.35 / (ERRORS[0] - 2.84);
  const bounce = (q) => {
    if (q < 0) return 5.5 * (1 - (1 + q / 0.6) ** 2);
    const k = min(ERRORS.length - 1, floor(q)), f = min(1, q - k);
    return 4 * f * (1 - f) * (ERRORS[k] - 2.84) * TOP;
  };

  function draw(p, wait = 0) {
    const [side] = SIDE(p);
    stage.position.set(wide ? side * half * 0.47 : 0, wide ? 0 : short ? 1.8 : 1.5, 0);
    stage.scale.setScalar(wide ? min(1, half / 4.6) : short ? 0.42 : 0.54);
    const [high, aim] = LOOK(p);
    camera.position.set(0, high, 10);
    camera.lookAt(0, aim, 0);

    // Rackets
    const poses = [FIRST(p), SECOND(p), ...[2, 3, 4].map(() => [0, -9, 0, 0, 0, 0, 0.6])];
    if (p > 2 && p < 3) { const sway = 0.55 * sin(wait * 2 * PI); poses[0][4] += sway; poses[1][4] -= sway; }
    const q = ((p - RALLY[0]) / (RALLY[1] - RALLY[0])) * 5;               // how many shots into the rally
    if (p > 2 && p < 3) for (const who of [0, 1]) {
      for (let k = who; k < 5; k += 2) {
        const hit = exp(-(((q - k) * 3) ** 2)), way = who ? -1 : 1;
        poses[who][4] += way * -0.75 * hit; poses[who][0] -= way * 0.35 * hit; poses[who][5] += way * 0.45 * hit;
      }
    }
    const fan = ease(2.9, 3.18, p) * (1 - ease(3.86, 4.14, p)), open = ease(3.12, 3.55, p);
    rackets.forEach((racket, i) => {
      const a = (0.72 - i * 0.36) * open + 0.12 * sin((p - 3) * 2), s = 0.68, L = (BUTT - 0.4) * s;
      const spread = [-sin(a) * L, -2.45 + cos(a) * L, -i * 0.3, 0, 0.18 * (p - 3.4), a, s];
      const pose = i === 0 || fan < 1 ? mix(poses[i], spread, fan) : spread;
      place(racket, pose);
      racket.visible = pose[1] > -8.8 && pose[1] < 8.4;
    });
    for (const { dot, row, col } of dots) dot.scale.setScalar(ease(4.24 + row * 0.085 + col * 0.012, 4.3 + row * 0.085 + col * 0.012, p) * (1 - ease(4.92, 5.02, p)) + 1e-4);

    // Swarm
    const gather = p - 0.98, leave = ease(1.86, 2.0, p);
    swarm.visible = p > 0.95 && p < 2.02;
    if (swarm.visible) {
      const yaw = p * 2.6, R = 2.05 * (1 - leave) + 0.6 * leave;
      spots.forEach(({ home, from, wait, deep }, i) => {
        const t = ease(wait, wait + 0.34, gather), c = cos(yaw), s = sin(yaw), r = R * deep;
        where.set((home[0] * c - home[2] * s) * r * t + from[0] * (1 - t), home[1] * r * t + from[1] * (1 - t), (home[0] * s + home[2] * c) * r * t + from[2] * (1 - t));
        spin.setFromEuler(turn.set(i + p * 5, i * 2.1, p * 3));
        at.compose(where, spin, size.setScalar(0.068 * (1 - 0.6 * leave)));
        swarm.setMatrixAt(i, at);
      });
      swarm.instanceMatrix.needsUpdate = true;
    }

    // Ball
    let [x, y, z, r] = BALL(p), ground = null, squash = 0;
    const span = (half * 0.9) / stage.scale.x, b = ((p - BOUNCES[0]) / (BOUNCES[1] - BOUNCES[0])) * ERRORS.length;
    if (q >= 0 && p < 3 && p > 2) {
      const k = min(4, floor(q)), f = min(1.6, q - k), from = k % 2 ? -1 : 1, last = k === 4;
      x = from * 1.62 * (1 - 2 * f * (last ? 1.5 : 1)); y = 0.2 + (last ? -1.4 * f : 3.2 * f * (1 - f)); z = 0.25; r = 0.27;
    } else if (p > 4.96 && p < 6.02) {
      x = -span + (2 * span * b) / ERRORS.length; r = wide ? 0.27 : 0.24; y = FLOOR + r + bounce(b); z = 0; ground = FLOOR;
      const off = b < 0 ? 1 : abs(b - Math.round(b)); squash = off < 0.05 && b > -0.02 ? 1 - off / 0.05 : 0;
    } else if (p >= 6.02) {
      const f = clamp((p - 6.05) / 0.3), g = clamp((p - 6.35) / 0.3); r = 0.52; ground = FLOOR;
      if (g === 0) { x = -4 * (1 - f); z = -1.5 * (1 - f); y = FLOOR + r + 6 * (1 - f * f); }
      else { x = 1.35 * (1 - (1 - g) ** 2); z = 0.5 * g; y = FLOOR + r + 3.4 * g * (1 - g) * (1 - g * 0.6); }
      squash = max(0, 1 - abs(p - 6.35) / 0.02);
    }
    ball.position.set(x, y - squash * r * 0.14, z);
    ball.scale.set(r * (1 + 0.1 * squash), r * (1 - 0.16 * squash), r * (1 + 0.1 * squash));
    ball.rotation.set(0.5 + p * 3.1, p * 4.3 + wait * 2 * PI, 0.4 - x * 0.9);
    ball.visible = r > 0.12;

    // Floor
    const training = p > 5.0 && p < 6.0, landing = ease(6.0, 6.2, p);
    crumbs.visible = base.visible = training;
    if (training) {
      const grown = ease(5.02, 5.14, p) * (1 - ease(5.92, 6, p));
      base.position.set(0, FLOOR - 0.02, 0); base.scale.set(2 * (span + 0.5) * grown, 1, 1);
      const gone = floor(240 * ease(5.88, 5.98, p));                        // the trail is swept up from the left
      crumbs.count = max(0, min(240, floor(b * 24)) - gone);
      for (let n = 0, i = gone; n < crumbs.count; n++, i++) crumbs.setMatrixAt(n, at.makeTranslation(-span + (2 * span * i) / 240, FLOOR + r + bounce(i / 24), -0.05));
      crumbs.instanceMatrix.needsUpdate = true;
    }
    chalk.visible = landing > 0.05; chalk.position.set(FROM_CORNER * sin(TILT), FLOOR, -FROM_CORNER * cos(TILT)); chalk.scale.set(max(1e-3, landing), 1, max(1e-3, landing));
    shadow.visible = ground !== null;
    if (shadow.visible) {
      const up = max(0, y - r - ground), s = r * (2.5 + up * 0.8);
      shadow.position.set(x + up * 0.12, ground + 0.012, z); shadow.scale.set(s, s * (training ? 0.5 : 1), 1); shadow.material.opacity = 0.85 / (1 + up * 1.4);
    }
    mark.visible = p > 6.35; mark.position.set(0.12, FLOOR + 0.008, 0.02); mark.scale.set(1.15, 0.62, 1); mark.material.opacity = 0.6;
    renderer.render(scene, camera);
  }

  return {
    draw,
    resize(w, h) {
      renderer.setPixelRatio(min(2, window.devicePixelRatio || 1));
      renderer.setSize(w, h, false);
      camera.aspect = w / h; camera.updateProjectionMatrix();
      half = 10 * Math.tan((35 * PI) / 360) * camera.aspect; wide = w > 760; short = h < 740;
    },
    dispose() { renderer.dispose(); },
  };
}

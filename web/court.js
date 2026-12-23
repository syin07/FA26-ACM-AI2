// Draws the court, the rally so far, and the zones you can click for the next shot.
// Everything is in metres: the server's baseline is x = 0, the net is x = 11.885, and
// y = 0 is the centre line. On narrow screens the court is turned so the server is at the bottom.
//
// The data only records direction in thirds of the court (plus depth, on returns), so the
// landing spots drawn here are approximate.
import { parseShot } from "./shots.js";
import { grain } from "./texture.js";
import { hasPhoto, makeAvatar } from "./avatars.js";

const LENGTH = 23.77, NET = LENGTH / 2, HALF_WIDTH = 4.115, ALLEY = 5.485, SERVICE = 6.4;
const LANE = (2 * HALF_WIDTH) / 3;
const BEHIND = 3, BESIDE = 0.6;

// x and y of a spot on one half, given its distance from the net. Direction 1 is always the
// side of a right-hander's forehand, so it's on opposite edges for the two players.
const spot = (half, fromNet, across) =>
  half === "receiver" ? [NET + fromNet, -across] : [NET - fromNet, across];

const across = (dir) => ({ 1: LANE, 2: 0, 3: -LANE })[dir] ?? 0;

// facing: 1 when serving from the deuce side, -1 from the ad side, which mirrors the serve.
function landing(shot, hitter, i, facing) {
  const half = hitter === "server" ? "receiver" : "server";
  const wobble = [((i * 7) % 5 - 2) * 0.2, ((i * 3) % 4 - 1.5) * 0.3];     // keeps repeated shots apart
  if (shot.miss === "n") return spot(half, -0.25, across(shot.dir) * 0.6 + wobble[0]);
  if (shot.kind === "serve") {
    const y = { 4: 3.4, 5: 2.05, 6: 0.65 }[shot.dir] ?? 2.05;
    if (shot.miss === "w") return spot(half, 5, facing * (shot.dir === "6" ? -0.6 : HALF_WIDTH + 0.6));
    return spot(half, shot.miss ? SERVICE + 0.9 : 5.1, facing * y);
  }
  const wide = shot.miss === "w" || shot.miss === "x", long = shot.miss === "d" || shot.miss === "x";
  const usual = "uy".includes(shot.stroke) ? 2.4 : "lm".includes(shot.stroke) ? 10.2 : 8.4;
  const fromNet = long ? 12.9 : ({ 7: 4.2, 8: 7.8, 9: 10.4 }[shot.depth] ?? usual) + wobble[1];
  const side = shot.dir === "3" ? -1 : 1;
  return spot(half, fromNet, wide ? side * (HALF_WIDTH + 0.7) : across(shot.dir) + wobble[0]);
}

// Where the next player meets the ball that landed at [x, y].
function contact([x, y], stroke) {
  const side = x > NET ? 1 : -1, fromNet = Math.abs(x - NET);
  const reach = "vzopjkhi".includes(stroke) ? Math.min(fromNet, 3.4) : fromNet < 5 ? fromNet + 2 : 12.5;
  return [NET + side * reach, y * 1.12];
}

export function trace(shots, facing) {
  let from = [-0.3, 0.9 * facing], strokes = 0, last = null;
  return shots.map((token, i) => {
    const shot = parseShot(token), hitter = strokes % 2 === 0 ? "server" : "receiver";
    if (last) from = contact(last, shot.stroke);
    const to = landing(shot, hitter, i, facing);
    const fault = shot.kind === "serve" && shot.result === "error";
    if (!fault) { strokes += 1; last = to; }
    return { token, shot, hitter, from, to, fault };
  });
}

// Where the two players stand: whoever hits next has moved to the ball, the other is where they last hit it.
export function stances(shots, facing) {
  const path = trace(shots, facing), last = path.filter((p) => !p.fault).at(-1);
  const waiting = { server: [-0.15, 0.9 * facing], receiver: [LENGTH + 0.15, 3 * facing] };
  if (!last) return waiting;
  const next = last.hitter === "server" ? "receiver" : "server";
  const [x, y] = last.shot.result === "in" ? contact(last.to, "f") : waiting[next];
  const inside = (x) => Math.max(-0.15, Math.min(LENGTH + 0.15, x));          // keeps rackets off the painted names
  return { ...waiting, [last.hitter]: [inside(last.from[0]), last.from[1]], [next]: [inside(x), y] };
}

// The clickable areas for the next shot: thirds of the service box, thirds of the court,
// or thirds by three depths for a return that stays in play.
export function zones(phase, hitter, withDepth, facing) {
  const half = hitter === "server" ? "receiver" : "server";
  const box = (dir, depth, near, far, a, b) => {
    const [x1, y1] = spot(half, near, a), [x2, y2] = spot(half, far, b);
    // Where the percentage goes: the middle, unless a painted line runs through it.
    const whole = near === 0 && far === NET, onCentreLine = depth === "7" && dir === "2";
    const at = spot(half, whole ? 10.5 : (near + far) / 2, (a + b) / 2 + (onCentreLine ? 0.75 : 0));
    return { id: dir + (depth || ""), dir, depth, at, x: Math.min(x1, x2), y: Math.min(y1, y2),
             w: Math.abs(x1 - x2), h: Math.abs(y1 - y2) };
  };
  if (phase !== "rally") {
    const w = HALF_WIDTH / 3;
    return [["4", 2], ["5", 1], ["6", 0]].map(([dir, k]) => box(dir, null, 0, SERVICE, facing * k * w, facing * (k + 1) * w));
  }
  const lanes = [["1", LANE / 2], ["2", -LANE / 2], ["3", -HALF_WIDTH]];
  const depths = withDepth ? [["7", 0, SERVICE], ["8", SERVICE, 9.14], ["9", 9.14, NET]] : [[null, 0, NET]];
  return lanes.flatMap(([dir, a]) => depths.map(([d, near, far]) => box(dir, d, near, far, a, a + LANE)));
}

// The strings of a racket whose head is centred 1.45 along its length.
const STRINGS = [-4, -3, -2, -1, 0, 1, 2, 3, 4].map((i) => {
  const x = 0.11 * i, y = 0.085 * i, h = 0.4 * Math.sqrt(1 - (x / 0.54) ** 2), w = 0.54 * Math.sqrt(1 - (y / 0.4) ** 2);
  return `M${1.45 + x} ${-h} V${h} M${1.45 - w} ${y} H${1.45 + w}`;
}).join(" ");

export function makeCourt(html) {
  const Avatar = makeAvatar(html);
  return function Court({ shots, ghost, cells, tall, facing, surface, names, faces, moods, lefties, onPick, onHover }) {
    const at = ([x, y]) => (tall ? [y, LENGTH - x] : [x, y]);
    const line = (x1, y1, x2, y2, name = "line") => {
      const [a, b] = at([x1, y1]), [c, d] = at([x2, y2]);
      return html`<line class=${name} x1=${a} y1=${b} x2=${c} y2=${d} />`;
    };
    const rect = (x, y, w, h) => {
      const [a, b] = at([x, y]), [c, d] = at([x + w, y + h]);
      return { x: Math.min(a, c), y: Math.min(b, d), width: Math.abs(a - c), height: Math.abs(b - d) };
    };
    const flight = ({ from, to }) => {
      const [a, b] = at(from), [c, d] = at(to);
      const bend = 0.05, mx = (a + c) / 2 - (d - b) * bend, my = (b + d) / 2 + (c - a) * bend;
      return `M${a} ${b} Q${mx} ${my} ${c} ${d}`;
    };
    const frame = rect(-BEHIND, -ALLEY - BESIDE, LENGTH + 2 * BEHIND, 2 * (ALLEY + BESIDE));
    const path = trace(ghost ? [...shots, ghost] : shots, facing);
    const percentage = (x, y, text, size) => {
      const [a, b] = at([x, y]);
      return html`<text x=${a} y=${b} style=${{ fontSize: size + "px" }}>${text}</text>`;
    };
    // A player's name, painted along the ground behind their baseline. Long names get smaller letters.
    const painted = (x, name) => {
      const [a, b] = at([x, 1.6]), size = Math.min(1.5, 8.4 / (name.length * 0.86));
      return html`<text class="painted" x=${a} y=${b} style=${{ fontSize: size + "px" }}
                        transform=${tall ? null : `rotate(${x < 0 ? -90 : 90} ${a} ${b})`}>${name.toUpperCase()}</text>`;
    };
    // Their avatar stands beside the name, always upright. Outlines get a dark tile so they read as a picture.
    const portrait = (x, role) => {
      const [a, b] = at([x, -4.6]), photo = hasPhoto(faces[role]), size = photo ? 3.3 : 2.7;
      return html`${!photo && html`<rect class="tile" x=${a - size / 2} y=${b - size / 2} width=${size} height=${size} />`}
        <${Avatar} name=${faces[role]} mood=${moods[role]} place=${{ x: a - size / 2, y: b - size / 2, width: size, height: size }} />`;
    };
    // Grass is mown in lengthwise stripes, alternately light and dark.
    const stripe = (2 * ALLEY) / 8;
    const stripes = surface === "<grass>" ? [0, 2, 4, 6].map((i) => rect(0, -ALLEY + i * stripe, LENGTH, stripe)) : [];
    // A racket, seen from above, held out on the player's forehand side.
    const stand = stances(shots, facing);
    const racket = (role) => {
      const [a, b] = at(stand[role]);
      const out = (role === "server" ? 1 : -1) * (lefties[role] ? -1 : 1), back = role === "server" ? 1 : -1;
      const [c, d] = at([0, 0]), [e, f] = at([back * 0.3, out]);              // pointing out and a little forward
      return html`
        <g class=${"racket " + role} style=${{ transform: `translate(${a}px, ${b}px) rotate(${Math.atan2(f - d, e - c)}rad) scale(1.25)` }}>
          <ellipse class="shade" cx="1.55" cy="0.12" rx="0.56" ry="0.42" />
          <path class="strings" d=${STRINGS} />
          <path class="throat" d="M0.62 0 L0.98 -0.22 M0.62 0 L0.98 0.22" />
          <ellipse class="head" cx="1.45" cy="0" rx="0.54" ry="0.4" />
          <path class="flash" d="M1.2 -0.355 A0.54 0.4 0 0 1 1.7 -0.355 M1.2 0.355 A0.54 0.4 0 0 0 1.7 0.355" />
          <path class="grip" d="M0 0 H0.62" /><path class="wrap" d="M0.1 -0.08 l0.06 0.16 M0.24 -0.08 l0.06 0.16 M0.38 -0.08 l0.06 0.16" />
        </g>`;
    };
    // Clay keeps a mark wherever the ball skids.
    const skid = ({ from, to }, i) => {
      const [a, b] = at(from), [c, d] = at(to), angle = (Math.atan2(d - b, c - a) * 180) / Math.PI;
      return html`<ellipse key=${i} class="skid" rx="0.75" ry="0.2" transform=${`translate(${c} ${d}) rotate(${angle}) translate(0.6 0)`} />`;
    };
    // The net hangs in a slight curve, so its shadow bows out from the tape.
    const [n1, n2, bow] = [[NET, -ALLEY - 0.4], [NET, ALLEY + 0.4], [NET + 0.95, 0]].map((p) => at(p).join(" "));
    const worn = [0.2, LENGTH - 0.2].map((x) => rect(x - 1.5, -3.6, 3, 7.2));
    const pick = (cell) => ({
      onClick: () => onPick(cell),
      onKeyDown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(cell); } },
      onMouseEnter: () => onHover(cell), onMouseLeave: () => onHover(null),
      onFocus: () => onHover(cell), onBlur: () => onHover(null),
    });

    return html`
      <svg class="court" viewBox=${`${frame.x} ${frame.y} ${frame.width} ${frame.height}`}
           role="group" aria-label="Tennis court. Choose where the next shot lands.">
        <defs>
          <pattern id="grain" patternUnits="userSpaceOnUse" width="11" height="11" patternTransform=${tall ? "rotate(90)" : null}>
            <image href=${grain(surface)} width="11" height="11" preserveAspectRatio="none" />
          </pattern>
          <radialGradient id="felt" cx="0.38" cy="0.32" r="0.75">
            <stop offset="0" stopColor="#f3fb86" /><stop offset="0.6" stopColor="#e4f046" /><stop offset="1" stopColor="#c3d02c" />
          </radialGradient>
          <radialGradient id="wear"><stop offset="0" stopColor="var(--worn)" stopOpacity="0.55" /><stop offset="1" stopColor="var(--worn)" stopOpacity="0" /></radialGradient>
        </defs>
        <rect class="surface" ...${rect(0, -ALLEY, LENGTH, 2 * ALLEY)} />
        ${stripes.map((band, i) => html`<rect key=${i} class="mown" ...${band} />`)}
        <rect ...${rect(0, -ALLEY, LENGTH, 2 * ALLEY)} fill="url(#grain)" />
        ${surface !== "<hard>" && worn.map((r, i) => html`<ellipse key=${i} fill="url(#wear)" cx=${r.x + r.width / 2} cy=${r.y + r.height / 2} rx=${r.width / 2} ry=${r.height / 2} />`)}
        ${line(0, -ALLEY, LENGTH, -ALLEY)}${line(0, ALLEY, LENGTH, ALLEY)}
        ${line(0, -HALF_WIDTH, LENGTH, -HALF_WIDTH)}${line(0, HALF_WIDTH, LENGTH, HALF_WIDTH)}
        ${line(0, -ALLEY, 0, ALLEY)}${line(LENGTH, -ALLEY, LENGTH, ALLEY)}
        ${line(NET - SERVICE, -HALF_WIDTH, NET - SERVICE, HALF_WIDTH)}
        ${line(NET + SERVICE, -HALF_WIDTH, NET + SERVICE, HALF_WIDTH)}
        ${line(NET - SERVICE, 0, NET + SERVICE, 0)}
        <path class="netting" d=${`M${n1} Q${bow} ${n2} Z`} />
        ${line(NET, -ALLEY - 0.4, NET, ALLEY + 0.4, "net")}${line(NET - 0.16, 0, NET + 0.16, 0, "strap")}
        ${line(NET, -ALLEY - 0.5, NET, -ALLEY - 0.3, "post")}${line(NET, ALLEY + 0.3, NET, ALLEY + 0.5, "post")}
        ${painted(-1.6, names.server)}${painted(LENGTH + 1.6, names.receiver)}
        ${portrait(-1.6, "server")}${portrait(LENGTH + 1.6, "receiver")}

        ${cells.map((cell) => {
          const r = rect(cell.x + 0.05, cell.y + 0.05, cell.w - 0.1, cell.h - 0.1);
          return html`
            <g key=${cell.id} class=${"zone" + (cell.share == null ? " empty" : "")} role="button"
               tabIndex=${cell.share == null ? -1 : 0} aria-disabled=${cell.share == null}
               aria-label=${cell.share == null ? "Not available" : `${cell.text}, ${cell.label}`}
               ...${cell.share == null ? {} : pick(cell)}>
              <rect ...${r} style=${{ fillOpacity: 0.06 + 0.5 * (cell.share || 0) / (cell.top || 1) }} />
            </g>`;
        })}

        <g aria-hidden="true">
          ${surface === "<clay>" && path.filter((p) => p.shot.miss !== "n").map(skid)}
          ${racket("server")}${racket("receiver")}
        </g>
        <g class="rally" aria-hidden="true">
          ${path.map((p, i) => {
            const age = path.length - 1 - i, isGhost = ghost && age === 0;
            const [x, y] = at(p.to);
            return html`
              <g key=${i + p.token} class=${`${p.hitter}${isGhost ? " ghost" : ""}${age === 0 && !isGhost ? " newest" : ""}`}
                 style=${{ opacity: p.fault ? 0.45 : Math.max(0.16, 1 - age * 0.28) }}>
                <path d=${flight(p)} pathLength="1" />
                <circle cx=${x} cy=${y} r="0.45" />
                ${p.hitter === "server" && html`<path class="seam" d=${`M${x - 0.24} ${y - 0.37} q0.2 0.37 0 0.74 M${x + 0.24} ${y - 0.37} q-0.2 0.37 0 0.74`} />`}
                <text x=${x} y=${y}>${i + 1}</text>
              </g>`;
          })}
        </g>
        ${cells.map((cell) => html`<g key=${cell.id} aria-hidden="true">
          ${percentage(...cell.at, cell.label, tall && cell.h < 2 ? 0.52 : 0.84)}</g>`)}
      </svg>`;
  };
}

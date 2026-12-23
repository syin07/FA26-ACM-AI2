// The language of the model: what each shot token means, and the rules of a point.
// This is the browser's version of describe() in tokenize_tennis.py and build_rows() in
// tokenize_players.py.

export const STROKES = {
  f: "forehand", b: "backhand", r: "forehand slice", s: "backhand slice",
  v: "forehand volley", z: "backhand volley", o: "overhead", p: "backhand overhead",
  u: "forehand drop shot", y: "backhand drop shot", l: "forehand lob", m: "backhand lob",
  h: "forehand half-volley", i: "backhand half-volley", j: "forehand swinging volley",
  k: "backhand swinging volley", t: "trick shot", q: "unknown stroke",
};
const SERVE_TO = { 4: "out wide", 5: "at the body", 6: "down the T" };
// The codes always mean a right-hander's sides, so the words swap when a left-hander is receiving the ball.
const RALLY_TO = { 1: "to the forehand side", 2: "down the middle", 3: "to the backhand side" };
const RALLY_TO_LEFTY = { 1: RALLY_TO[3], 2: RALLY_TO[2], 3: RALLY_TO[1] };
const DEPTHS = { 7: "short", 8: "deep", 9: "very deep" };
const MISSES = { n: "into the net", w: "wide", d: "long", x: "wide and long", g: "foot fault" };

// Read one token, e.g. "f3d@" -> forehand, direction 3, missed long, error.
// Returns null for the few tokens that don't describe a playable shot.
//   result: "in" (rally goes on), "winner" (or ace), "error" (or fault)
export function parseShot(token) {
  const serve = /^(c*)([0456])(.*)$/.exec(token);
  const shot = { token, kind: serve ? "serve" : "rally", stroke: null, dir: null, depth: null,
                 miss: null, result: "in", forced: false, approach: false, lets: 0 };
  let rest;
  if (serve) {
    shot.lets = serve[1].length;
    shot.dir = serve[2] === "0" ? null : serve[2];
    rest = serve[3];
  } else {
    if (!(token[0] in STROKES)) return null;
    shot.stroke = token[0];
    rest = token.slice(1);
  }
  let mark = null;
  for (const ch of rest) {
    if ("123".includes(ch) && !serve) {
      if (shot.dir) return null;
      shot.dir = ch;
    } else if ("789".includes(ch) && !serve) {
      if (shot.depth) return null;
      shot.depth = ch;
    } else if ("nwdxeg".includes(ch)) {
      shot.miss = ch;
    } else if ("*#@".includes(ch)) {
      if (mark) return null;
      mark = ch;
    } else if (ch === "+") {
      shot.approach = true;
    } else if (!"0-=;^!".includes(ch)) {      // court position, net cord, stop volley, shank: ignored
      return null;
    }
  }
  if (serve) {
    if (shot.miss) { if (mark) return null; shot.result = "error"; }
    else if (mark === "@") return null;
    else if (mark) shot.result = "winner";    // * is an ace, # a serve the receiver couldn't return
    return shot;
  }
  if (mark === "*") { if (shot.miss) return null; shot.result = "winner"; }
  else if (mark) { shot.result = "error"; shot.forced = mark === "#"; }
  else if (shot.miss) return null;
  return shot;
}

const capital = (s) => s[0].toUpperCase() + s.slice(1);

// Plain English for one token. toLefty: is the player on the other side left-handed?
export function describe(token, toLefty = false) {
  const s = parseShot(token);
  if (!s) return token;
  if (s.kind === "serve") {
    const where = SERVE_TO[s.dir] ? " " + SERVE_TO[s.dir] : "";
    const name = s.result === "winner" ? (token.endsWith("#") ? "Unreturned serve" : "Ace") : "Serve";
    const fault = s.result === "error" ? `, fault${MISSES[s.miss] ? " " + MISSES[s.miss] : ""}` : "";
    return (s.lets ? "Let, then serve" + where : name + where) + (s.approach ? ", coming to the net" : "") + fault;
  }
  const extras = [];
  if (s.approach) extras.push("coming to the net");
  if (s.depth) extras.push(DEPTHS[s.depth]);
  if (s.result === "winner") extras.push("winner");
  if (s.result === "error") extras.push(MISSES[s.miss] ? `missed ${MISSES[s.miss]}` : "missed");
  return capital(STROKES[s.stroke]) + (s.dir ? " " + (toLefty ? RALLY_TO_LEFTY : RALLY_TO)[s.dir] : "") + extras.map((e) => ", " + e).join("");
}

// Follow the rules of tennis through a list of shots. Says who hits next, or who won.
//   phase: "first serve", "second serve", "rally" or "over"
export function pointState(shots) {
  let phase = "first serve", strokes = 0;
  for (const token of shots) {
    const s = parseShot(token);
    const hitter = strokes % 2 === 0 ? "server" : "receiver";
    if (s.kind === "serve") {
      if (s.result === "winner") return { phase: "over", hitter: null, winner: "server", strokes: 1 };
      if (s.result === "error") {
        if (phase === "second serve") return { phase: "over", hitter: null, winner: "receiver", strokes: 0 };
        phase = "second serve";
        continue;
      }
      phase = "rally";
      strokes = 1;
      continue;
    }
    strokes += 1;
    if (s.result === "winner") return { phase: "over", hitter: null, winner: hitter, strokes };
    if (s.result === "error") {
      return { phase: "over", hitter: null, winner: hitter === "server" ? "receiver" : "server", strokes };
    }
  }
  return { phase, hitter: strokes % 2 === 0 ? "server" : "receiver", winner: null, strokes };
}

// Who is playing and where. Players are "player:Full Name", or <righty> / <lefty> for an average one.
export const DEFAULT_SETTING = {
  tour: "<men>", surface: "<hard>", side: "<deuce>", server: "<righty>", receiver: "<righty>",
};

// One name for "this rally in this setting", used to look up its scores.
export const keyOf = (setting, shots) =>
  [setting.tour, setting.surface, setting.side, setting.server, setting.receiver, ...shots].join(" ");

// What the model actually reads: the setting, <pt>, the shots, and <2nd> after a missed first serve.
export function modelTokens(setting, shots) {
  const out = [setting.tour, setting.surface, setting.side, setting.server, setting.receiver, "<pt>"];
  shots.forEach((token, i) => {
    out.push(token);
    if (i === 0 && parseShot(token).kind === "serve" && parseShot(token).result === "error") out.push("<2nd>");
  });
  return out;
}

// Codes used by the simulator: what each vocabulary entry does to the point.
export const SKIP = 0, SERVE_IN = 1, ACE = 2, FAULT = 3, RALLY_IN = 4, WINNER = 5, ERROR = 6;

// parseShot for a vocabulary entry; null for context tokens such as <clay> or player:Iga Swiatek.
export const readVocab = (token) => (/^(<|player:)/.test(token) ? null : parseShot(token));

export function effects(vocab) {
  return Uint8Array.from(vocab, (token) => {
    const s = readVocab(token);
    if (!s) return SKIP;
    const base = s.kind === "serve" ? SERVE_IN : RALLY_IN;
    return base + { in: 0, winner: 1, error: 2 }[s.result];
  });
}

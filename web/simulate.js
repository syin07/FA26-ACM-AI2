// Turns the model's next-shot scores into probabilities, and into a chance of winning the
// point by letting the model play the rest of the rally many times (a Monte Carlo simulation).
import { effects, modelTokens, pointState, SERVE_IN, ACE, FAULT, RALLY_IN, WINNER, ERROR } from "./shots.js";

const LONGEST = 36;      // stop a simulated rally after this many shots and call it even (1 in 10,000 real points)

// Small seeded random number generator, so the same rally always gets the same answer.
export function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Simulator {
  constructor(model) {
    this.model = model;
    this.ids = new Map(model.vocab.map((token, i) => [token, i]));
    this.effect = effects(model.vocab);
    this.second = this.ids.get("<2nd>");
  }

  toIds(setting, shots) {
    return modelTokens(setting, shots).map((token) => this.ids.get(token));
  }

  // Softmax over the shots that are legal now: serves before the rally, strokes during it.
  probabilities(logits, serving) {
    const lo = serving ? SERVE_IN : RALLY_IN, hi = serving ? FAULT : ERROR;
    const p = new Float32Array(logits.length);
    let best = -Infinity, total = 0;
    for (let i = 0; i < p.length; i++) {
      if (this.effect[i] >= lo && this.effect[i] <= hi && logits[i] > best) best = logits[i];
    }
    for (let i = 0; i < p.length; i++) {
      if (this.effect[i] >= lo && this.effect[i] <= hi) total += p[i] = Math.exp(logits[i] - best);
    }
    for (let i = 0; i < p.length; i++) p[i] /= total;
    return p;
  }

  // Probability of every possible next shot.
  next(setting, shots) {
    return this.probabilities(this.model.read(this.toIds(setting, shots)), pointState(shots).phase !== "rally");
  }

  // Share out n rallies among the next shots in proportion to p. Evenly spaced picks from
  // one random start give each shot its fair share, with less luck than n separate draws.
  split(p, n, random) {
    const picks = [];
    let edge = 0, at = random();
    for (let i = 0; i < p.length; i++) {
      edge += p[i] * n;
      let count = 0;
      while (at < edge && at < n) { count++; at++; }
      if (count) picks.push([i, count]);
    }
    return picks;
  }

  // Play n rallies to the end from this position; returns how many the server wins.
  // Rallies that start with the same shots share the work: the tree below visits each
  // different opening once, and the KV cache still holds everything before it.
  playOut(setting, shots, n, random) {
    const state = pointState(shots);
    if (state.phase === "over") return state.winner === "server" ? n : 0;
    const ids = this.toIds(setting, shots);
    const start = this.probabilities(this.model.read(ids), state.phase !== "rally");
    return this.branch(start, n, ids.length, state.phase, state.strokes, random);
  }

  branch(p, n, pos, phase, strokes, random) {
    let wins = 0;
    const serverHits = strokes % 2 === 0;
    for (const [id, count] of this.split(p, n, random)) {
      const e = this.effect[id];
      if (e === ACE) wins += count;
      else if (e === WINNER) wins += serverHits ? count : 0;
      else if (e === ERROR) wins += serverHits ? 0 : count;
      else if (e === FAULT) {
        if (phase === "second serve") continue;                          // double fault
        this.model.step(id, pos, false);
        const logits = this.model.step(this.second, pos + 1);
        wins += this.branch(this.probabilities(logits, true), count, pos + 2, "second serve", 0, random);
      } else if (strokes >= LONGEST) wins += count / 2;
      else {
        const logits = this.model.step(id, pos);
        wins += this.branch(this.probabilities(logits, false), count, pos + 1, "rally", strokes + 1, random);
      }
    }
    return wins;
  }
}

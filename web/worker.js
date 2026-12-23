// Runs the model off the main thread, so the page stays responsive while it thinks.
//
// The page sends { id, jobs }: positions to score, most urgent first. A position is a setting
// (who is playing and where) plus the shots so far. For each one the worker
// answers with the next-shot probabilities, then keeps improving the win chance in batches.
// Every rally gets 200 simulated finishes first, then the rest up to 1,000.
// A newer message replaces the old list; finished answers are remembered.
import { Transformer } from "./transformer.js";
import { Simulator, seeded } from "./simulate.js";
import { keyOf } from "./shots.js";

const ROUNDS = [200, 1000], BATCH = 100;      // a quick estimate for every rally first, then the full count
const known = new Map();      // position -> { next, wins, played }
let sim = null, latest = 0;

// Step aside for a moment so newer messages get in. (setTimeout would work too, but browsers slow it down.)
const channel = new MessageChannel();
channel.port1.start();
const pause = () => new Promise((resolve) => {
  channel.port1.addEventListener("message", resolve, { once: true });
  channel.port2.postMessage(null);
});

async function load() {
  const fetchFile = async (path) => {
    // "no-cache": ask the server each time whether the file changed, so a retrained model is never
    // mixed with a saved copy of the old one. Unchanged files still aren't downloaded again.
    const res = await fetch(new URL(path, import.meta.url), { cache: "no-cache" });
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    return res;
  };
  const [info, weights] = await Promise.all([
    fetchFile("model/model.json").then((r) => r.json()),
    fetchFile("model/weights.bin").then((r) => r.arrayBuffer()),
  ]);
  sim = new Simulator(new Transformer(info, new Float32Array(weights)));
  postMessage({ type: "ready", vocab: info.vocab, players: info.players });
}

const loading = load().catch((err) => postMessage({ type: "error", message: String(err.message || err) }));

onmessage = async ({ data: { id, jobs } }) => {
  latest = id;
  await loading;
  if (!sim) return;
  for (const [{ setting, shots }, target] of ROUNDS.flatMap((n) => jobs.map((job) => [job, n]))) {
    const key = keyOf(setting, shots);
    let entry = known.get(key);
    if (!entry) {
      entry = { next: sim.next(setting, shots), wins: 0, played: 0 };
      known.set(key, entry);
      postMessage({ type: "score", key, ...entry });
    }
    while (entry.played < target) {
      await pause();
      if (latest !== id) return;
      entry.wins += sim.playOut(setting, shots, BATCH, seeded(entry.played + 1));
      entry.played += BATCH;
      postMessage({ type: "score", key, ...entry });
    }
  }
};

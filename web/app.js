// The page: a rally you build shot by shot, with the transformer reacting to every change.
// React without a build step: `html` is JSX written as a template string (the htm library).
import htm from "https://unpkg.com/htm@3.1.1/dist/htm.module.js";
import { STROKES, DEFAULT_SETTING, describe, keyOf, pointState, readVocab } from "./shots.js";
import { makeCourt, zones } from "./court.js";
import { grain } from "./texture.js";
import { makeAvatar } from "./avatars.js";
import { findPlayers } from "./search.js";
import { makeStory } from "./story.js";

const { useState, useEffect, useMemo, useRef } = React;
const html = htm.bind(React.createElement);
const Court = makeCourt(html);
const Avatar = makeAvatar(html);
const Story = makeStory(html);

// Real points from the 2025 Wimbledon final (Match Charting Project), as recorded.
const final = (server, receiver, side) => ({
  tour: "<men>", surface: "<grass>", side, server: "player:" + server, receiver: "player:" + receiver,
});
const REAL_POINTS = [
  { name: "Sinner's smash", note: "Point 71 of the 2025 Wimbledon final, as it was played", shots: ["4", "f27", "f+3", "m2", "o1*"],
    setting: final("Jannik Sinner", "Carlos Alcaraz", "<deuce>") },
  { name: "Alcaraz's drop shot", note: "Point 63 of the 2025 Wimbledon final, as it was played", shots: ["4x", "4", "f27", "b1", "r3", "u1*"],
    setting: final("Carlos Alcaraz", "Jannik Sinner", "<deuce>") },
  { name: "Sinner's stop volley", note: "Point 231 of the 2025 Wimbledon final, as it was played", shots: ["6", "f28", "f2", "f2", "r2", "f+1", "f3", "z^3*"],
    setting: final("Carlos Alcaraz", "Jannik Sinner", "<ad>") },
];
const CHOICES = {
  tour: [["<men>", "Men"], ["<women>", "Women"]],
  surface: [["<hard>", "Hard"], ["<clay>", "Clay"], ["<grass>", "Grass"]],
  side: [["<deuce>", "Deuce"], ["<ad>", "Ad"]],
};
const TOUR_OF = { m: "<men>", w: "<women>" };
const RESULTS = {
  serve: [["in", "In"], ["winner", "Ace"], ["error", "Fault"]],
  rally: [["in", "In play"], ["winner", "Winner"], ["error", "Miss"]],
};
const MAX_SHOTS = 30;
const MAX_FOUND = 6;          // search results shown at once
const FULL_COUNT = 1000;      // simulated rallies per position (see worker.js)

const percent = (p) => (p > 0 && p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const other = (player) => (player === "server" ? "receiver" : "server");
const capital = (s) => s[0].toUpperCase() + s.slice(1);

// "player:Carlos Alcaraz" -> "Carlos Alcaraz" (or "Alcaraz"); null for an average player.
const fullName = (token) => (token.startsWith("player:") ? token.slice(7) : null);
const lastName = (token) => fullName(token)?.split(" ").slice(1).join(" ") || fullName(token);

// Connects the page to worker.js. Returns the vocabulary and every score received so far.
function useModel(jobs) {
  const [model, setModel] = useState({ vocab: null, players: [], error: null, scores: {} });
  const worker = useRef(null), id = useRef(0);
  useEffect(() => {
    worker.current = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
    const failed = (message) => setModel((m) => ({ ...m, error: message }));
    worker.current.onerror = (e) => failed(e.message || "The model could not start.");
    worker.current.onmessage = ({ data }) => {
      if (data.type === "error") failed(data.message);
      else if (data.type === "ready") setModel((m) => ({ ...m, vocab: data.vocab.map(readVocab), players: data.players }));
      // Win chances keep improving, but the next-shot probabilities never change. Keeping the first copy
      // stops every update from looking like a new position (which would restart the timer in App).
      else setModel((m) => ({ ...m, scores: { ...m.scores, [data.key]: { ...data, next: m.scores[data.key]?.next ?? data.next } } }));
    };
    return () => worker.current.terminate();
  }, []);
  const wanted = jobs.map((job) => keyOf(job.setting, job.shots)).join("|");
  useEffect(() => { worker.current.postMessage({ id: ++id.current, jobs }); }, [wanted]);
  return model;
}

function useWidth(ref) {
  const [width, setWidth] = useState(1000);
  React.useLayoutEffect(() => {      // measured before the first paint, so the page doesn't jump
    setWidth(ref.current.clientWidth);
    const watch = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    watch.observe(ref.current);
    return () => watch.disconnect();
  }, []);
  return width;
}

function App() {
  const [setting, setSetting] = useState(DEFAULT_SETTING);      // who is playing and where
  const [shots, setShots] = useState([]);
  const [past, setPast] = useState([]);            // earlier rallies, for Undo
  const [editing, setEditing] = useState(null);    // index of the shot being changed, or null
  const [swap, setSwap] = useState(null);          // { index, before, after }: the last changed shot
  const [shift, setShift] = useState(null);        // { before, shots }: the setting before its last change
  const [stroke, setStroke] = useState(null);
  const [result, setResult] = useState("in");
  const [hovered, setHovered] = useState(null);
  const [auto, setAuto] = useState(null);          // "one" or "all" while the model is playing
  const [note, setNote] = useState("");
  const courtBox = useRef(null);
  const tall = useWidth(courtBox) < 560;

  const cursor = editing ?? shots.length;
  const before = useMemo(() => shots.slice(0, cursor), [shots, cursor]);
  const state = pointState(before);
  const whole = pointState(shots);

  // The rally up to its last undecided moment: a finished point has a winner, not a chance.
  const open = useMemo(() => (whole.phase === "over" ? shots.slice(0, -1) : shots), [shots]);

  // Ask the model about the position on screen first, then every earlier moment of the rally.
  const jobs = useMemo(() => {
    const list = [before, shots].map((s) => ({ setting, shots: s }));
    if (shift) list.push({ setting: shift.before, shots: open });
    if (swap) list.push(...[swap.after, swap.before].map((s) => ({ setting, shots: s.slice(0, swap.index + 1) })));
    for (let i = shots.length - 1; i >= 0; i--) list.push({ setting, shots: shots.slice(0, i) });
    const seen = new Set();
    return list.filter((job) => {
      const key = keyOf(job.setting, job.shots);
      return pointState(job.shots).phase !== "over" && !seen.has(key) && seen.add(key);
    });
  }, [setting, before, shots, swap, shift]);
  const { vocab, players, error, scores } = useModel(jobs);

  // The two players, as the page talks about them.
  const known = useMemo(() => new Map(players.map((p) => ["player:" + p.name, p])), [players]);
  const lefty = (role) => (known.get(setting[role])?.hand ?? setting[role]) === "<lefty>";
  const people = {
    server: { short: lastName(setting.server) || "Server", full: fullName(setting.server) || "Server", the: lastName(setting.server) || "the server" },
    receiver: { short: lastName(setting.receiver) || "Receiver", full: fullName(setting.receiver) || "Receiver", the: lastName(setting.receiver) || "the receiver" },
  };
  const say = (token, hitter) => describe(token, lefty(other(hitter)));
  const model = (list) => scores[keyOf(setting, list)]?.next;

  const chance = (list, where = setting) => {
    const s = pointState(list);
    if (s.phase === "over") return { server: s.winner === "server" ? 1 : 0, played: null };
    const score = scores[keyOf(where, list)];
    return score && score.played ? { server: score.wins / score.played, played: score.played } : null;
  };

  // Everything the model thinks could come next, most likely first.
  const next = model(before);
  const options = useMemo(() => {
    if (!next || !vocab || state.phase === "over") return [];
    return vocab.map((shot, i) => ({ shot, p: next[i] })).filter((o) => o.shot && o.p > 0).sort((a, b) => b.p - a.p);
  }, [next, vocab, state.phase]);
  const total = (list) => list.reduce((sum, o) => sum + o.p, 0);

  const serving = state.phase !== "rally", facing = setting.side === "<deuce>" ? 1 : -1;
  const inResult = options.filter((o) => o.shot.result === result);
  const matching = stroke ? inResult.filter((o) => o.shot.stroke === stroke) : inResult;
  const strokes = Object.keys(STROKES)
    .map((s) => ({ s, p: total(inResult.filter((o) => o.shot.stroke === s)) }))
    .filter((x) => x.p > 0 && x.s !== "q").sort((a, b) => b.p - a.p);

  // How the matching shots spread over the court.
  const cells = useMemo(() => {
    if (state.phase === "over" || !options.length) return [];
    const list = zones(state.phase, state.hitter, state.strokes === 1 && result === "in", facing).map((z) => {
      const hits = matching.filter((o) => o.shot.dir === z.dir && (!z.depth || o.shot.depth === z.depth));
      return { ...z, p: total(hits), token: hits[0]?.shot.token };
    });
    const all = total(list), top = Math.max(...list.map((z) => z.p)) / all;
    return list.map((z) => ({ ...z, top, share: z.token ? z.p / all : null, text: z.token && say(z.token, state.hitter),
                              label: z.token ? percent(z.p / all) : "" }));
  }, [options, stroke, result, state.phase, state.hitter, state.strokes, setting]);

  const remember = () => setPast((p) => [...p, { shots, swap, note, setting, shift }]);
  const change = (list) => {
    remember();
    setShots(list);
    setNote("");
    setShift(null);
    setEditing(null);
    setStroke(null);
    setResult("in");
    setHovered(null);
  };
  const play = (token) => {
    if (editing === null) return change([...shots, token]);
    // Changing an earlier shot: what followed can't have happened, so it's dropped.
    if (token !== shots[editing]) setSwap({ index: editing, before: shots, after: [...before, token] });
    change([...before, token]);
  };
  const undo = () => {
    const last = past[past.length - 1];
    setPast(past.slice(0, -1));
    setShots(last.shots); setSwap(last.swap); setNote(last.note); setSetting(last.setting); setShift(last.shift);
    setEditing(null); setStroke(null); setResult("in");
  };
  const start = (list, text, where = setting) => { change(list); setSwap(null); setNote(text); setAuto(null); setSetting(where); };
  // Same rally, different player, surface, tour or side.
  const move = (patch) => {
    const to = { ...setting, ...patch };
    // A new tour can't keep the old players, so they become average ones, unless the patch names someone.
    if (patch.tour && patch.tour !== setting.tour) {
      for (const role of ["server", "receiver"]) to[role] = patch[role] ?? (lefty(role) ? "<lefty>" : "<righty>");
    }
    if (keyOf(to, []) === keyOf(setting, [])) return;
    remember();
    setSetting(to); setShift({ before: setting }); setNote(""); setAuto(null); setEditing(null);
  };
  // Put someone in a role. Picking the other player swaps the two.
  const choose = (role, token) => {
    const tour = TOUR_OF[known.get(token)?.tour] ?? setting.tour;
    const swapped = token.startsWith("player:") && token === setting[other(role)];
    move(swapped ? { server: setting.receiver, receiver: setting.server } : { tour, [role]: token });
  };
  const edit = (i) => { setAuto(null); setEditing(editing === i ? null : i); setStroke(null); setResult("in"); };

  // The page takes on the color of the surface (see DESIGN.md).
  useEffect(() => {
    document.documentElement.dataset.surface = setting.surface.slice(1, -1);
    document.documentElement.style.setProperty("--grain", `url(${grain(setting.surface)})`);
  }, [setting.surface]);

  // Let the model choose: pick one shot at random, weighted by its probabilities.
  useEffect(() => {
    if (!auto || !options.length || editing !== null) return;
    if (shots.length >= MAX_SHOTS) return setAuto(null);
    const timer = setTimeout(() => {
      let r = Math.random() * total(options), k = 0;
      while (k < options.length - 1 && (r -= options[k].p) > 0) k++;
      change([...shots, options[k].shot.token]);
      if (auto === "one") setAuto(null);
    }, auto === "one" ? 0 : 750);
    return () => clearTimeout(timer);
  }, [auto, options, editing]);
  useEffect(() => { if (whole.phase === "over") setAuto(null); }, [whole.phase]);

  if (error) {
    return html`<main class="problem"><h1>The model didn't load</h1>
      <p>${error}</p>
      <p>Open this page through a local server (run <code>python3 -m http.server 8000</code> inside <code>web/</code>),
         and check that <code>web/model/</code> exists. If it doesn't, run <code>python export_web.py</code>.</p></main>`;
  }

  const now = chance(before);
  const live = editing === null ? now : chance(shots);
  const mood = (role) => (whole.phase !== "over" || editing !== null ? "" : whole.winner === role ? "won" : "lost");
  const moods = { server: mood("server"), receiver: mood("receiver") };
  const who = state.phase === "over" ? null : state.hitter;
  const turn = whole.phase === "over" && editing === null ? `${people[whole.winner].short} wins the point`
    : editing !== null ? `Shot ${editing + 1}: what if ${people[who].the} had done something else?`
    : state.phase === "second serve" ? `Second serve${fullName(setting.server) ? ` for ${people.server.the}` : ""}`
    : state.phase === "first serve" ? `Where does ${people.server.the} aim?`
    : `Shot ${shots.length + 1}: ${people[who].the} to hit`;
  const hint = hovered ? `${hovered.text}: ${hovered.label} of these shots`
    : cells.length ? (serving ? "Pick a part of the service box. " : "Pick where the shot lands. ") + "Darker means the model finds it more likely."
    : whole.phase === "over" ? "" : vocab ? "Thinking…" : "Loading the model…";

  return html`
    <div class="wrap">
      <header>
        <h1>Rally Builder</h1>
        <div>
          <p>Build a tennis point one shot at a time. After each shot, a transformer trained on 1.6 million real points
            works out what usually comes next and who usually wins.</p>
          <p class="starts">Start from an <span class="keep"><button class="link" onClick=${() => start([], "")}>empty court</button>,</span> or
            from the 2025 Wimbledon final: ${REAL_POINTS.map((r, i) => html`<${React.Fragment} key=${r.name}>
            ${i === REAL_POINTS.length - 1 ? " or " : " "}<span class="keep"><button class="link" onClick=${() => start(r.shots, r.note, r.setting)}>${r.name}</button>${[",", "", "."][i]}</span></${React.Fragment}>`)}</p>
        </div>
      </header>

      <${Search} setting=${setting} players=${players} onChoose=${choose} />
      <${Scoreboard} setting=${setting} players=${players} shots=${shots} state=${whole} live=${live} chance=${chance} moods=${moods} onChoose=${choose} />
      <${Conditions} setting=${setting} onMove=${move} />

      <main>
        <section class="play" aria-label="Court">
          <div class="turn">
            <h2 aria-live="polite">${turn}</h2>
            ${editing !== null && html`<button class="link" onClick=${() => setEditing(null)}>Keep the original</button>`}
            ${note && editing === null && html`<p>${note}</p>`}
          </div>
          ${state.phase === "over" ? html`<div class="choices"><p>Pick any shot below to change it and see how the rest of the point might have gone.</p></div>` : html`
          <div class="choices">
            <div class="options" role="group" aria-label="How the shot ends">
              ${RESULTS[serving ? "serve" : "rally"].map(([value, name]) => html`
                <button key=${value} aria-pressed=${result === value} disabled=${!options.length}
                        onClick=${() => { setResult(value); setStroke(null); }}>
                  ${name}<small>${options.length ? percent(total(options.filter((o) => o.shot.result === value))) : ""}</small>
                </button>`)}
            </div>
            ${!serving && options.length > 0 && html`
              <label class="stroke">Stroke
                <select value=${stroke || ""} onChange=${(e) => setStroke(e.target.value || null)}>
                  <option value="">Any (most likely)</option>
                  ${strokes.map(({ s, p }) => html`<option key=${s} value=${s}>${capital(STROKES[s])}, ${percent(p / total(inResult))}</option>`)}
                </select>
              </label>`}
          </div>`}
          <div ref=${courtBox}>
            <${Court} shots=${before} ghost=${editing !== null ? shots[editing] : null} cells=${cells} tall=${tall}
                      facing=${facing} surface=${setting.surface} names=${{ server: people.server.short, receiver: people.receiver.short }}
                      faces=${{ server: fullName(setting.server), receiver: fullName(setting.receiver) }} moods=${moods}
                      lefties=${{ server: lefty("server"), receiver: lefty("receiver") }}
                      onPick=${(cell) => play(cell.token)} onHover=${setHovered} />
          </div>
          <div class="actions">
            <p class="hint">${hint}</p>
            <button class="hit" disabled=${!options.length || editing !== null || auto} onClick=${() => setAuto("one")}>Let the model hit</button>
            ${auto === "all"
              ? html`<button onClick=${() => setAuto(null)}>Stop</button>`
              : html`<button disabled=${!options.length || editing !== null} onClick=${() => setAuto("all")}>Let it finish the point</button>`}
            <button disabled=${!past.length} onClick=${undo}>Undo</button>
            <button class=${whole.phase === "over" ? "hit" : ""} disabled=${!shots.length} onClick=${() => start([], "")}>New point</button>
          </div>
        </section>

        <aside>
          ${shift && html`
            <${NewSetting} from=${shift.before} to=${setting} was=${chance(open, shift.before)} is=${chance(open)}
                           over=${whole.phase === "over"} onRestore=${undo} />`}
          ${swap && !shift && shots.slice(0, swap.index + 1).join(" ") === swap.after.join(" ") && html`
            <${WhatIf} swap=${swap} chance=${chance} people=${people} say=${say} onRestore=${() => { change(swap.before); setSwap(null); }} />`}
          ${state.phase === "over" && html`<${KeyMoments} shots=${shots} chance=${chance} model=${model} vocab=${vocab} say=${say} people=${people} onEdit=${edit} />`}
          <${NextShots} options=${options} loaded=${!!vocab} over=${state.phase === "over"} who=${who} people=${people} say=${say} onPlay=${play} />
        </aside>

        <${PlayByPlay} shots=${shots} editing=${editing} model=${model} vocab=${vocab} say=${say} people=${people} onEdit=${edit} />
      </main>
      <a class="down" href="#story">How it works
        <svg viewBox="0 0 16 22" aria-hidden="true"><path d="M8 1 V20 M1.5 13.5 L8 20 L14.5 13.5" /></svg></a>
    </div>

    <${Story} />

    <footer>
      <div class="wrap">
        <div>
          <h2>How far to trust it</h2>
          <p>We stopped 5,000 real rallies partway, all from matches since July 2025 that it never trained on, and asked it who
            would win. When it said 60 to 70%, the server won 65% of the time. It beats always guessing the average, but only just matches a
            simple table of what usually follows the last shot. It also underrates some top servers: Sinner won 73% of service
            points in those matches, and it expects 65%.</p>
        </div>
        <div>
          <h2>What it can't see</h2>
          <p>The score, and how the match has gone so far. Players with few charted matches count as an average right- or
            left-hander. Shots are recorded by thirds of the court, so landing spots are approximate.</p>
        </div>
        <p class="credit">Shot data from the <a href="https://github.com/JeffSackmann/tennis_MatchChartingProject">Match Charting Project</a> by
          Jeff Sackmann and volunteers, <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>, non-commercial use only.
          Player photos from Wikimedia Commons, cut out by us: <a href="credits.html">who took each one</a>.
          Model adapted from the <a href="https://modernaicourse.org/">CMU 10-202</a> homeworks. It runs entirely in your browser.</p>
      </div>
    </footer>`;
}

// Type a name, then make that player the server or the receiver. Searches both tours.
function Search({ setting, players, onChoose }) {
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const box = useRef(null), input = useRef(null);
  const found = useMemo(() => findPlayers(players, text), [players, text]);
  const shown = found.slice(0, MAX_FOUND), typed = text.trim() !== "";
  const status = !typed ? "" : !found.length ? `No player called "${text.trim()}" in the data.`
    : found.length > MAX_FOUND ? `Showing ${MAX_FOUND} of ${found.length}. Keep typing to narrow it down.`
    : `${found.length} ${found.length === 1 ? "player" : "players"} found`;
  useEffect(() => {
    const away = (e) => { if (!box.current.contains(e.target)) setOpen(false); };
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, []);

  const pick = (role, player) => {
    onChoose(role, "player:" + player.name);
    setText(""); setOpen(false);
    document.querySelector(`.board .${role} select`)?.focus();    // where the new name now shows
  };
  // Arrow keys move between the buttons: up and down through players, left and right between roles.
  const keys = (e) => {
    if (e.key === "Escape") { e.preventDefault(); setOpen(false); input.current.focus(); if (!open) setText(""); return; }
    const buttons = [...box.current.querySelectorAll(".found button")], at = buttons.indexOf(document.activeElement);
    if (!buttons.length) return;
    const to = at < 0 ? { ArrowDown: 0, Enter: 0 }[e.key]
      : { ArrowDown: at + 2, ArrowUp: at - 2, ArrowRight: at % 2 ? at : at + 1, ArrowLeft: at % 2 ? at - 1 : at }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    if (to < 0) input.current.focus(); else buttons[to]?.focus();
  };
  return html`
    <section class="search" role="search" aria-label="Find a player" ref=${box} onKeyDown=${keys}
             onBlur=${(e) => { if (e.relatedTarget && !box.current.contains(e.relatedTarget)) setOpen(false); }}>
      <label><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M13 13 L18.5 18.5 M14.5 8.5 A6 6 0 1 1 2.5 8.5 A6 6 0 1 1 14.5 8.5" /></svg>
        <span class="unseen">Find a player</span>
        <input ref=${input} type="search" value=${text} autoComplete="off" autoCorrect="off" spellCheck="false" enterKeyHint="search"
               placeholder=${players.length ? `Search ${players.length} players` : "Search players"}
               onFocus=${() => setOpen(true)} onChange=${(e) => { setText(e.target.value); setOpen(true); }} />
      </label>
      <div class="found" hidden=${!open || !typed || !players.length}>
        <ul>${shown.map((p) => html`
          <li key=${p.name}>
            <${Avatar} name=${p.name} />
            <span><b>${p.name}</b>${TOUR_OF[p.tour] !== setting.tour && html` <small>Switches to ${p.tour === "m" ? "men" : "women"}'s tour</small>`}</span>
            ${["server", "receiver"].map((role) => html`
              <button key=${role} aria-pressed=${setting[role] === "player:" + p.name} aria-label=${`${p.name}, ${role}`}
                      onClick=${() => pick(role, p)}>${capital(role)}</button>`)}
          </li>`)}</ul>
        <p role="status">${status}</p>
      </div>
    </section>`;
}

// Who is playing, and who is winning after every shot. The names are menus.
function Scoreboard({ setting, players, shots, state, live, chance, moods, onChoose }) {
  const slide = useRef(null);
  useEffect(() => { slide.current?.scrollTo({ left: slide.current.scrollWidth, behavior: "smooth" }); }, [shots.length]);
  const tour = players.filter((p) => TOUR_OF[p.tour] === setting.tour);
  const sorted = [...tour].sort((a, b) => lastName("player:" + a.name).localeCompare(lastName("player:" + b.name)));
  const option = (p) => html`<option key=${p.name} value=${"player:" + p.name}>${p.name}</option>`;
  const over = state.phase === "over";
  const after = shots.map((_, i) => chance(shots.slice(0, i + 1)));
  // Rounded once, for the server; the receiver gets the rest, so each column adds up to 100.
  const points = (c, role) => (role === "server" ? Math.round(c.server * 100) : 100 - Math.round(c.server * 100));
  const row = (role) => html`
    <tr class=${role}>
      <th class="player" scope="row">
        <label><i class=${role === "server" ? "mark" : "mark none"} aria-hidden="true"></i><span class="role">${capital(role)}</span>
          <${Avatar} name=${fullName(setting[role])} mood=${moods[role]} />
          <select value=${setting[role]} onChange=${(e) => onChoose(role, e.target.value)}>
            <optgroup label=${`Average ${role}`}>
              <option value="<righty>">Any right-hander</option><option value="<lefty>">Any left-hander</option>
            </optgroup>
            <optgroup label="Most matches in the data">${tour.slice(0, 12).map(option)}</optgroup>
            <optgroup label="Everyone else, A to Z">${sorted.filter((p) => !tour.slice(0, 12).includes(p)).map(option)}</optgroup>
          </select>
        </label>
      </th>
      ${after.map((c, i) => html`<td key=${i} class=${"after" + (c && points(c, role) > 50 ? " ahead" : "")}>${c ? points(c, role) : ""}</td>`)}
      ${shots.length ? html`<td class="rest"></td>` : role === "server" && html`<td class="waiting" rowSpan="2">Every shot adds a column here, with each player's chance after it.</td>`}
      <td class="now">${over ? (state.winner === role ? "Won" : "Lost") : live ? `${points(live, role)}%` : ""}</td>
    </tr>`;
  return html`
    <section class="board" aria-label="Scoreboard">
      <div class="slide" ref=${slide}>
        <table>
          <thead><tr>
            <th class="player" scope="col"><span class="unseen">Player</span></th>
            ${shots.map((_, i) => html`<th key=${i} scope="col"><span class="unseen">After shot </span>${i + 1}</th>`)}
            <th class=${shots.length ? "rest" : "waiting"}></th>
            <th class="now" scope="col">${over ? "Result" : "To win"}</th>
          </tr></thead>
          <tbody>${row("server")}${row("receiver")}</tbody>
        </table>
      </div>
    </section>
    <p class="source">${over ? (state.strokes ? `Over in ${state.strokes} ${state.strokes === 1 ? "shot" : "shots"}${shots.length > state.strokes ? ", after a missed first serve" : ""}.` : "Double fault.")
      : live ? `Chance of winning the point, from ${live.played.toLocaleString("en-US")} rallies the model played out from here.` : "Playing it out…"}</p>`;
}

// Everything else the model is told about the point.
function Conditions({ setting, onMove }) {
  const group = (field, title) => html`
    <div class="group"><span id=${"label-" + field}>${title}</span>
      <div class="options" role="group" aria-labelledby=${"label-" + field}>
        ${CHOICES[field].map(([value, name]) => html`
          <button key=${value} aria-pressed=${setting[field] === value} onClick=${() => onMove({ [field]: value })}>${name}</button>`)}
      </div>
    </div>`;
  return html`
    <section class="conditions" aria-label="Conditions">
      ${group("surface", "Surface")}${group("side", "Serving from")}${group("tour", "Tour")}
      <button onClick=${() => onMove({ server: setting.receiver, receiver: setting.server })}>Swap server and receiver</button>
    </section>`;
}

// What changing a player, the surface, the side or the tour did to the same rally.
function NewSetting({ from, to, was, is, over, onRestore }) {
  const word = (s, field) => fullName(s[field]) || { "<righty>": "Any right-hander", "<lefty>": "Any left-hander" }[s[field]]
    || CHOICES[field].find(([value]) => value === s[field])[1];
  const changed = Object.keys(from).filter((field) => from[field] !== to[field]);
  const swapped = changed.includes("server") && from.server === to.receiver && from.receiver === to.server;
  let verdict = "Comparing…";
  if (was && is) {
    const [a, b] = [was, is].map((c) => Math.round(c.server * 100));
    verdict = html`${over ? "Before the last shot, the" : "The"} server's chance goes from <b>${a}%</b> to <b>${b}%</b>.${Math.abs(a - b) < 4 ? " That's too close to call." : ""}`;
  }
  return html`
    <section class="compare">
      <h3>Same rally, new setting</h3>
      ${swapped ? html`<p>The players swapped roles.</p>` : changed.map((field) => html`
        <p key=${field}><s>${word(from, field)}</s> ${word(to, field)}</p>`)}
      <p class="verdict" aria-live="polite">${verdict}</p>
      ${over && html`<p>The shots and the result stay the same. Press New point to play a fresh one.</p>`}
      <button class="link" onClick=${onRestore}>Change it back</button>
    </section>`;
}

function WhatIf({ swap, chance, people, say, onRestore }) {
  const was = chance(swap.before.slice(0, swap.index + 1)), is = chance(swap.after);
  const hitter = pointState(swap.after.slice(0, swap.index)).hitter;
  let verdict = "Comparing…";
  if (was && is) {
    const mine = (c) => Math.round((hitter === "server" ? c.server : 1 - c.server) * 100);
    const gap = mine(is) - mine(was);
    verdict = html`${capital(people[hitter].the)}'s chance goes from <b>${mine(was)}%</b> to <b>${mine(is)}%</b>.
      ${Math.abs(gap) < 4 ? " That's too close to call." : gap > 0 ? " The model likes it better." : " The model likes it less."}`;
  }
  return html`
    <section class="compare">
      <h3>What if, on shot ${swap.index + 1}</h3>
      <p><s>${say(swap.before[swap.index], hitter)}</s><br />${say(swap.after[swap.index], hitter)}</p>
      <p class="verdict" aria-live="polite">${verdict}</p>
      <button class="link" onClick=${onRestore}>Put the original back</button>
    </section>`;
}

function NextShots({ options, loaded, over, who, people, say, onPlay }) {
  if (over) return null;
  const top = options.slice(0, 6), most = top[0]?.p || 1;
  return html`
    <section class="next">
      <h3>What ${people[who].the} usually does here</h3>
      <ol>
        ${top.map(({ shot, p }) => html`
          <li key=${shot.token}>
            <button onClick=${() => onPlay(shot.token)} title=${`Shot code ${shot.token}`}>
              <b>${percent(p)}</b><span>${say(shot.token, who)}</span>
              <i style=${{ width: `${(100 * p) / most}%` }}></i>
            </button>
          </li>`)}
      </ol>
      ${!top.length && html`<p>${loaded ? "Thinking…" : "Loading the model. The first visit downloads 6 MB."}</p>`}
    </section>`;
}

// Once a point is over: the shots most worth changing.
function KeyMoments({ shots, chance, model, vocab, say, people, onEdit }) {
  const facts = shots.map((token, i) => {
    const was = chance(shots.slice(0, i)), is = chance(shots.slice(0, i + 1));
    const next = model(shots.slice(0, i));
    const id = vocab ? vocab.findIndex((s) => s && s.token === token) : -1;
    const settled = [was, is].every((c) => c && (c.played === null || c.played >= FULL_COUNT));
    return settled && next && id >= 0 ? { i, token, swing: Math.abs(is.server - was.server), expected: next[id], was, is } : null;
  });
  if (facts.length < 2) return null;
  if (facts.includes(null)) return html`<section class="moments"><h3>Shots worth changing</h3><p>Working it out. Long rallies take about 10 seconds.</p></section>`;
  const swing = facts.slice(0, -1).reduce((a, b) => (b.swing > a.swing ? b : a));     // the last shot always swings most
  const surprise = facts.reduce((a, b) => (b.expected < a.expected ? b : a));
  const row = (f, title, text) => html`
    <li><button onClick=${() => onEdit(f.i)}>
      <b>${title}: shot ${f.i + 1}</b><span>${say(f.token, pointState(shots.slice(0, f.i)).hitter)}</span><small>${text}</small>
    </button></li>`;
  return html`
    <section class="moments">
      <h3>Shots worth changing</h3>
      <ul>
        ${swing.swing >= 0.04 && row(swing, "Biggest swing before the end", `Took ${people.server.the} from ${percent(swing.was.server)} to ${percent(swing.is.server)}.`)}
        ${row(surprise, "Biggest surprise", `The model gave it ${surprise.expected < 0.01 ? "less than 1%" : `only ${percent(surprise.expected)}`}.`)}
      </ul>
    </section>`;
}

// The rally in words. Choosing a row changes that shot.
function PlayByPlay({ shots, editing, model, vocab, say, people, onEdit }) {
  if (!shots.length) return null;
  return html`
    <section class="log" aria-label="The rally so far">
      <div><h3>Shot by shot</h3><p>Choose a shot to change it.</p></div>
      <ol>
        ${shots.map((token, i) => {
          const hitter = pointState(shots.slice(0, i)).hitter;
          const given = model(shots.slice(0, i));
          const id = vocab ? vocab.findIndex((s) => s && s.token === token) : -1;
          return html`
            <li key=${i}>
              <button aria-pressed=${editing === i} onClick=${() => onEdit(i)} aria-label=${`Change shot ${i + 1}: ${say(token, hitter)}`}>
                <span class=${"ball " + hitter}>${i + 1}</span><b>${people[hitter].short}</b>
                <span class="what">${say(token, hitter)}</span><code title="How the shot is written in the data">${token}</code>
                <small>${given && id >= 0 ? `${percent(given[id])} likely` : ""}</small>
              </button>
            </li>`;
        })}
      </ol>
    </section>`;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);

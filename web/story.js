// "How it learned tennis": the training story below the rally builder. A 3D racket and ball are pinned
// to the screen while the text scrolls past, and the scroll position decides where they are.
// The numbers come from results/player_results.json and the training data, not from the animation.
import { describe } from "./shots.js";

// How to read one code, a character at a time.
const PARTS = [["f", "Forehand", "b is a backhand, s a backhand slice"], ["2", "Down the middle", "1 and 3 are the two sides"], ["7", "Short", "8 is deep, 9 is very deep"]];
const POINT = ["4", "f27", "f+3", "m2", "o1*"];              // point 71 of the 2025 Wimbledon final
// Error on validation matches after every 250 rounds of training ("history" in player_results.json).
export const ERRORS = [3.0047, 2.9286, 2.9046, 2.8854, 2.871, 2.8706, 2.8605, 2.856, 2.8541, 2.8507];
// When the rally and the bounces play: chapter number plus how far into it.
export const RALLY = [2.16, 2.78], BOUNCES = [5.14, 5.86];
const CHAPTERS = 8, BANDS = 7;
// The code guide is an extra chapter of text while the scene waits: from chapter 2.15 to 3 it stands still at 2.155.
// `sceneAt` turns a text position into a scene position, and `waiting` says how far through that wait we are.
const HOLD = [2.15, 3], STAY = 2.155, RESUME = 3.16;
const waiting = (at) => Math.min(1, Math.max(0, (at - HOLD[0]) / (HOLD[1] - HOLD[0])));
const sceneAt = (at) => at < HOLD[0] ? at : at < HOLD[1] ? HOLD[0] + (STAY - HOLD[0]) * waiting(at)
  : at < RESUME ? STAY + (RESUME - 1 - STAY) * (at - HOLD[1]) / (RESUME - HOLD[1]) : at - 1;
const STILL = [0.6, 1.6, 2.98, 3.77, 4.6, 5.88, 6.86, 7.7];      // one pose per chapter, for people who turned motion off
const FACES = ["Roger Federer", "Iga Swiatek", "Novak Djokovic", "Serena Williams", "Rafael Nadal", "Coco Gauff", "Carlos Alcaraz", "Naomi Osaka",
  "Jannik Sinner", "Aryna Sabalenka", "Andy Murray", "Venus Williams", "Ben Shelton", "Maria Sharapova", "Pete Sampras", "Steffi Graf"];

export function makeStory(html) {
  const { useEffect, useRef, memo } = React;
  return memo(function Story() {
    const root = useRef(null);
    useEffect(() => run(root.current), []);
    const beat = (name, body) => html`<div class=${"beat " + name}><div class="copy">${body}</div></div>`;
    return html`
      <section class="story" id="story" ref=${root} aria-label="How it learned tennis">
        <div class="paint" aria-hidden="true"></div>
        <div class="stage" aria-hidden="true"><canvas></canvas></div>
        ${beat("title", html`
          <h2>How it learned tennis</h2>
          <p class="lines"><span>1.6 million points.</span> <span>8.4 million shots.</span> <span>One guess at a time.</span></p>`)}
        ${beat("right", html`
          <h2>It read 10,290 matches</h2>
          <p>They come from the <a href="https://github.com/JeffSackmann/tennis_MatchChartingProject">Match Charting Project</a>, where
            about 200 volunteers watch matches and write down every shot.</p>
          <p>We used both of its datasets: 6,905 men's matches and 3,385 women's, all played before 2025.</p>
          <p class="aside picture">Each small ball is 1,000 points.</p>`)}
        ${beat("guide", html`
          <h2>Every shot became a word</h2>
          <p>The volunteers write each shot as a short code. To read one, take it a character at a time.</p>
          <p class="code" aria-hidden="true">${PARTS.map(([part]) => html`<span key=${part}>${part}</span>`)}</p>
          <ol>${PARTS.map(([part, name, others]) => html`<li key=${part}><code>${part}</code><span><b>${name}</b><small>${others}</small></span></li>`)}</ol>
          <p class="aside">A <code>*</code> at the end is a winner. Serves are 4, 5 or 6: out wide, at the body or down the T.</p>`)}
        ${beat("words", html`
          <h2>A rally reads like a sentence</h2>
          <p>We cut each point into its shots, and the model reads them in order. This point is from the 2025 Wimbledon final.</p>
          <ol>${POINT.map((token) => html`<li key=${token}><code>${token}</code> ${describe(token)}</li>`)}</ol>`)}
        ${beat("right players", html`
          <h2>Then it met the players</h2>
          <p>Each of the 404 players has a card with 26 habits, like where they serve, how often they miss and how often they win at the net.</p>
          <p>Every point starts with who is serving, who is receiving, the tour, the surface and the side.</p>
          <div class="faces" aria-hidden="true"><div>${FACES.map((name) => html`<img key=${name} src=${`faces/${name.replaceAll(" ", "_")}.webp`} alt="" width="64" height="64" loading="lazy" />`)}</div></div>`)}
        ${beat("look", html`
          <h2>It looks back before it guesses</h2>
          <p>The model is a transformer, adapted from the <a href="https://modernaicourse.org/">CMU 10-202</a> homeworks. Each shot weighs itself and
            the shots before it, and never the ones after. <span class="picture">Every dot is one of those looks.</span></p>
          <p class="aside">4 layers, 4 attention heads in each, 1.5 million numbers to learn.</p>`)}
        ${beat("right training", html`
          <h2>It guessed, missed and adjusted</h2>
          <p>In each round it guessed the shots in 1,024 points, saw the real ones, and nudged its numbers.
            All 2,500 rounds took about 11 minutes on a MacBook Air.</p>
          <p class="count" aria-hidden="true"><b></b> <span></span></p>
          <p class="aside"><span class="picture">Each bounce is 250 rounds. Its height is the error on matches it wasn't training on, measured up from 2.84. </span>
            The error ended at 2.85. Blind guessing would score 7.8.</p>`)}
        ${beat("right", html`
          <h2>Then we tested it on new matches</h2>
          <p>We kept back everything since July 2025: 200,827 points that it never trained on.</p>
          <p>When it gave the server a 60 to 70% chance, the server won 65% of the time.</p>
          <a class="again" href="#root">Build a rally</a>`)}
      </section>`;
  });
}

function run(root) {
  const canvas = root.querySelector("canvas"), paint = root.querySelector(".paint"), beats = [...root.querySelectorAll(".beat")];
  const copies = beats.map((b) => b.firstElementChild), lines = [...root.querySelectorAll(".lines span")], shots = [...root.querySelectorAll(".words li")];
  const parts = [...root.querySelectorAll(".guide li")], letters = [...root.querySelectorAll(".code span")];
  const faces = root.querySelector(".faces div"), number = root.querySelector(".count b"), label = root.querySelector(".count span");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  let scene = null, near = false, frame = 0, shown = null, before = 0, gone = false;

  // Scroll position in chapters, measured at the middle of the screen.
  const position = () => {
    const middle = innerHeight / 2, i = beats.findIndex((b) => b.getBoundingClientRect().bottom > middle);
    const box = beats[i < 0 ? CHAPTERS - 1 : i].getBoundingClientRect();
    return Math.min(CHAPTERS, (i < 0 ? CHAPTERS - 1 : i) + (middle - box.top) / box.height);
  };

  // The court is painted over the page in bands, each a little behind the one above.
  function roll() {
    const box = root.getBoundingClientRect(), t = calm.matches ? 1 : (innerHeight - box.top) / innerHeight;
    if (t >= 1) { paint.style.clipPath = "none"; return; }
    const edge = [], slant = 9;
    for (let i = 0; i < BANDS; i++) {
      const go = Math.min(1, Math.max(0, (t - 0.04 - i * 0.09) / 0.42)), x = 100 * go * go * (3 - 2 * go);
      const top = (100 * i) / BANDS, end = (100 * (i + 1)) / BANDS, rise = (y) => (y === 100 ? 100 : y - (slant * x) / 100);
      edge.push(`${x}% ${rise(top)}%`, `${x}% ${rise(end)}%`);
    }
    paint.style.clipPath = `polygon(0% 0%, ${edge.join(", ")}, 0% 100%)`;
  }

  // Text and picture trade sides between chapters, so each text fades out before the racket crosses over.
  const flat = () => root.classList.contains("flat"), ramp = (a, b, p) => Math.min(1, Math.max(0, (p - a) / (b - a)));
  function tell(at) {
    const p = sceneAt(at), part = Math.min(2, Math.floor(waiting(at) * 4.6));
    copies.forEach((copy, i) => { copy.style.opacity = flat() || calm.matches ? "" : (i ? ramp(i + 0.02, i + 0.12, at) : 1) * (i < CHAPTERS - 1 ? 1 - ramp(i + 0.79, i + 0.89, at) : 1); });
    parts.forEach((li, i) => { li.classList.toggle("lit", i <= part); li.classList.toggle("now", i === part); letters[i].classList.toggle("now", i === part); });
    lines.forEach((line, i) => line.classList.toggle("lit", p > 0.24 + i * 0.13));
    const shot = ((p - RALLY[0]) / (RALLY[1] - RALLY[0])) * 5;
    shots.forEach((li, i) => { li.classList.toggle("lit", shot >= i); li.classList.toggle("now", shot >= i && (shot < i + 1 || i === 4)); });
    faces.style.transform = `translateX(${-Math.min(1, Math.max(0, p - 3)) * 62}%)`;
    const done = Math.min(ERRORS.length, Math.max(0, Math.floor(((p - BOUNCES[0]) / (BOUNCES[1] - BOUNCES[0])) * ERRORS.length + 0.5)));
    number.textContent = done ? ERRORS[done - 1].toFixed(2) : "7.81";
    label.textContent = done ? `error after ${(done * 250).toLocaleString("en-US")} rounds` : "error from blind guessing";
  }

  function step(time) {
    frame = 0;
    if (!near) { shown = null; return; }
    roll();
    // Glide towards the scroll position, so a mouse wheel's jumps look smooth. With reduced motion, show still poses.
    const goal = calm.matches ? STILL[Math.min(CHAPTERS - 1, Math.max(0, Math.floor(position())))] : position(), pull = 1 - Math.exp(-Math.min(60, time - before || 16) / 95);
    before = time;
    shown = shown === null || calm.matches ? goal : shown + (goal - shown) * pull;
    const settled = Math.abs(goal - shown) < 0.0004;
    if (settled) shown = goal;
    tell(shown);
    scene?.draw(sceneAt(shown), waiting(shown));
    if (!settled) wake();
  }
  const wake = () => { if (!frame && near) { frame = requestAnimationFrame(step); } };
  const fit = () => { scene?.resize(canvas.clientWidth, canvas.clientHeight); wake(); };

  // The 3D library is only fetched when someone scrolls near the story.
  const load = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    load.disconnect();
    import("./scene.js").then(({ makeScene }) => { if (gone) return; scene = makeScene(canvas); fit(); scene.draw(sceneAt(shown ?? 0), waiting(shown ?? 0)); })
      .catch((error) => { console.warn("The 3D scene couldn't start, so the story is text only.", error); root.classList.add("flat"); copies.forEach((copy) => { copy.style.opacity = ""; }); });
  }, { rootMargin: "1200px" });
  const watch = new IntersectionObserver(([entry]) => { near = entry.isIntersecting; before = 0; wake(); }, { rootMargin: "60px" });
  const size = new ResizeObserver(fit);
  load.observe(root); watch.observe(root); size.observe(canvas);
  addEventListener("scroll", wake, { passive: true });
  return () => { gone = true; load.disconnect(); watch.disconnect(); size.disconnect(); removeEventListener("scroll", wake); cancelAnimationFrame(frame); scene?.dispose(); };
}

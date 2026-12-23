// A player's avatar: their head, cut out of a photo by cut_faces.py (credits.html says who took it).
// Anyone without a photo gets a plain white outline.
import { FACES } from "./faces.js";

const OUTLINE = "M32 36 C32 19 68 19 68 36 L67 50 C66 61 57 70 50 70 C43 70 34 61 33 50 Z";
const SHOULDERS = "M7 100 C8 83 21 78 37 73 L63 73 C79 78 92 83 93 100 Z";

export const hasPhoto = (name) => FACES.has(name);

export function makeAvatar(html) {
  // mood: "won", "lost" or "" while the point is still going. `place` positions it inside another drawing.
  return function Avatar({ name, mood = "", place = {} }) {
    const frame = { viewBox: "0 0 100 100", className: `avatar ${mood}`, "aria-hidden": true, ...place };
    return hasPhoto(name)
      ? html`<svg ...${frame}><image key=${name} className="photo" href=${`faces/${name.replaceAll(" ", "_")}.webp`} x="4" y="4" width="92" height="92" /></svg>`
      : html`<svg ...${frame} className=${`avatar outline ${mood}`}><g className="plain">
          <path className="arm" d="M84 104 V62" /><path d=${SHOULDERS} />
          <g className="face"><path d="M42 58 V76 H58 V58 Z" /><path d=${OUTLINE} /></g>
        </g></svg>`;
  };
}

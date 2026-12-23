// Draws the grain of each playing surface: brushed clay, painted acrylic, or cut grass.
// The grain is black and white specks with see-through gaps, so the page's own color shows
// underneath. It repeats without seams, and it's drawn here so there are no image files.
import { seeded } from "./simulate.js";

const SIZE = 384;

// Smooth random bumps, `across` by `down` of them, that wrap around at the edges.
function bumps(random, across, down) {
  const grid = Float32Array.from({ length: across * down }, () => random() * 2 - 1);
  const ease = (t) => t * t * (3 - 2 * t);
  return (x, y) => {
    const u = (x / SIZE) * across, v = (y / SIZE) * down;
    const i = Math.floor(u), j = Math.floor(v), s = ease(u - i), t = ease(v - j);
    const at = (a, b) => grid[((b % down) * across) + (a % across)];
    const top = at(i, j) * (1 - s) + at(i + 1, j) * s, bottom = at(i, j + 1) * (1 - s) + at(i + 1, j + 1) * s;
    return top * (1 - t) + bottom * t;
  };
}

// Each layer is [bumps across, bumps down, weight]. Few across and many down makes long streaks.
const GRAIN = {
  "<clay>": { strength: 0.17, specks: 0.75, layers: [[7, 7, 0.16], [7, 60, 0.16], [120, 120, 0.6]] },   // swept lengthwise with a drag net
  "<hard>": { strength: 0.12, specks: 0.8, layers: [[5, 5, 0.18], [150, 150, 0.5]] },                    // sand mixed into the paint
  "<grass>": { strength: 0.24, specks: 0.35, layers: [[8, 8, 0.12], [50, 190, 0.7], [170, 120, 0.45]] }, // short blades
};

const made = {};
export function grain(surface) {
  if (made[surface]) return made[surface];
  const { strength, specks, layers } = GRAIN[surface], random = seeded(7);
  const fields = layers.map(([across, down, weight]) => [bumps(random, across, down), weight]);
  const canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
  const ink = canvas.getContext("2d"), image = ink.createImageData(SIZE, SIZE);
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const bump = fields.reduce((sum, [field, weight]) => sum + weight * field(x, y), specks * (random() * 2 - 1));
      const k = 4 * (y * SIZE + x);
      image.data.fill(bump > 0 ? 255 : 0, k, k + 3);
      image.data[k + 3] = 255 * Math.min(0.3, Math.abs(bump) * strength);
    }
  }
  ink.putImageData(image, 0, 0);
  return (made[surface] = canvas.toDataURL());
}

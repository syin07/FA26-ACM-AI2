// Finds players by name for the search bar. Accents, hyphens, apostrophes and word order don't matter,
// so "Muchová", "auger-aliassime", "o'connell" and "zheng qinwen" all work.
const words = (text) => text.normalize("NFKD").replace(/[\u0300-\u036f'’.]/g, "").toLowerCase().split(/[^a-z]+/).filter(Boolean);

export function findPlayers(players, text) {
  const typed = words(text), joined = typed.join("");
  if (!joined) return [];
  const score = ({ name }) => {
    const parts = words(name), last = parts.slice(1).join(" "), all = typed.join(" ");
    if (last === all) return 0;                                                         // exactly the last name, like "li"
    if (last.startsWith(all)) return 1;                                                 // last name starts like this
    if (typed.every((t) => parts.some((part) => part.startsWith(t)))) return 2;         // every word starts some name
    return joined.length > 2 && parts.join("").includes(joined) ? 3 : null;             // anywhere, like "deminaur"
  };
  // Best kind of match first, then the players with the most matches in the data.
  return players.map((player) => ({ player, score: score(player) })).filter((m) => m.score !== null)
    .sort((a, b) => a.score - b.score || b.player.matches - a.player.matches).map((m) => m.player);
}

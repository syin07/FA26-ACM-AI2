# Rally Builder: design

Reading this as: an interactive tennis demo for students at a project showcase, in a painted-court
and scoreboard style. Dial: ENERGY 2 / RHYTHM 2 / MOTION 2.

**The idea: the page is the court.** Pick clay and the whole page turns to clay. Nothing on it could
be moved to a page about anything else.

| Decision | Reason |
|---|---|
| The page is the color of the ground around the court, and changes with the surface | Surface is an input to the model, so changing it should be impossible to miss |
| One fixed look per surface, no separate dark mode | The color already carries information; a dark theme would erase it |
| Three colors at a time: the surface, white, and scoreboard black | White is the painted lines, black is the scoreboard. A tennis court has no others |
| Yellow is the ball: the server's shots, the zone under the cursor, and the button that hits the next shot | One accent, always meaning "ball in play" |
| Square corners everywhere, circles only for shots | Courts are drawn in straight lines; the only round thing is the ball |
| The two players are the two rows of a scoreboard, and every shot adds a column | It's how tennis already shows who is ahead, and it replaces a settings form, a result card and a chart |
| Search sits on top of the scoreboard, in scoreboard black. The name menus stay | Menus are good for browsing, search is faster when you know who you want. Each result can become the server or the receiver in one press |
| The server has a solid yellow ball, the receiver an outlined one | A ball beside the server's name is the real scoreboard convention. Solid or outlined works without color. The solid one has felt and seams |
| Player names are painted in capitals behind the baselines | That is where tournaments paint theirs |
| Archivo, wide and heavy for names and numbers, regular for reading | Tournament lettering is wide and heavy, and one family with a width setting covers both |
| Likelier zones are darker, not lighter | The white numbers stay readable on every surface |
| Every surface has its own grain: brushed clay, gritty paint, cut grass. It's strong on the court and faint behind text | Flat color looked like a chart. The grain is drawn in `texture.js`, based on overhead photos, so the courts need no image files |
| A racket for each player, moved to where they'd hit from, on their forehand side | Shows whose shot it is and where they're standing. Left-handers hold it on the other side |
| Real player heads behind each baseline, cut out like stickers with a white edge | You recognize who is playing without reading. The edge keeps dark hair and dark caps visible on every surface. The winner hops, the loser tips over. Photos are from Wikimedia Commons, credited in `credits.html` |
| Players without a photo get a plain white outline | Better no face than a made-up one |
| Clay shows skid marks; clay and grass are worn at the baseline; the net sags and casts a shadow | Real courts look used |
| Mown stripes on grass only | Real grass courts have them; clay and hard courts don't |
| Rows separated by lines, not cards | The line under each likely shot is also its bar: longer means likelier |
| A white panel appears only when two rallies are being compared | The comparison is the point of the page, so it gets the one bright surface |
| "How it works" with an arrow, at the bottom of the screen until you pass the rally builder | The court fills the first screen, so nothing else shows there is more below |
| A guide that reads one code, `f27`, a character at a time, not a dictionary | Almost all of the 2,460 codes are built from the same few parts, so the parts are worth more than the list |
| "How it learned tennis": a 3D racket and ball pinned to the screen, moved only by scrolling | You control the speed and can go back. Each picture stands for a real number: a small ball is 1,000 points, a bounce is 250 rounds of training. With less motion on, each chapter is one still picture, and without 3D it is plain text |
| Motion: the ball flies to where it lands, and the page changes color with the surface | Both show what just changed. Nothing loops, and both stop for people who ask for less motion |

Contrast (WCAG AA needs 4.5 for normal text, 3 for large):

| | Hard | Clay | Grass |
|---|---|---|---|
| Ground color / court color | `#173c86` / `#2456ad` | `#8a3a1e` / `#ad4e2c` | `#2a5420` / `#467a28` |
| White text on the ground | 10.4 | 7.8 | 8.8 |
| Quieter text on the ground | 7.4 | 5.8 | 6.5 |
| White text on the court | 7.0 | 5.4 | 5.2 |

These are for the flat colors. The grain averages out to no change, and single specks are smaller than a letter.

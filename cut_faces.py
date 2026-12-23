"""Cuts the players' heads out of a folder of photos and saves them as small avatars for the web page,
along with web/faces.js (who has a photo) and web/credits.html (who took it).

    python cut_faces.py ~/headshots

The folder needs one photo per player, named after them (Roger_Federer.jpg), and the credits.csv
that says who took each photo. Needs a Mac (face finding uses Apple's Vision framework, through
face_masks.swift) and Pillow + numpy. Nothing is uploaded.
"""
import csv
import html
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
OUT = HERE / "web" / "faces"
SIZE = 192          # avatars are SIZE x SIZE pixels
WORK = 760          # heads are cut at this size, then shrunk, which keeps the edges smooth

# Faces the detector misses, marked by hand: the face box, then the jaw from ear to ear.
BY_HAND = {
    "Justine_Henin": {"box": [124, 62, 46, 50], "jaw": [[124, 75], [126, 90], [131, 102], [138, 110.5], [144, 112], [152, 107], [161, 93], [168, 85], [170, 76]]},
}

# Arms and other things next to a head, as corner points in the photo, to leave out.
ERASE = {
    "Alexander_Shevchenko": [[(305, 80), (400, 80), (400, 260), (255, 260), (262, 190), (285, 150), (297, 110)]],
    "Andrei_Medvedev": [[(150, 0), (330, 0), (330, 60), (276, 60), (271, 40), (259, 27), (240, 23), (224, 26), (211, 38), (205, 56), (150, 56)]],
    "Barbora_Strycova": [[(40, 30), (180, 30), (176, 100), (166, 130), (152, 155), (142, 180), (137, 220), (136, 280), (120, 330), (40, 330)]],
    "Ben_Shelton": [[(362, 215), (500, 215), (500, 540), (250, 540), (290, 340), (335, 262)]],
    "Botic_Van_De_Zandschulp": [[(60, 20), (125, 30), (131, 52), (131, 66), (127, 78), (118, 88), (108, 92), (60, 110)]],
    "Daniel_Elahi_Galan": [[(450, 280), (500, 280), (500, 700), (380, 700), (400, 480), (430, 380), (448, 330)], [(0, 430), (150, 430), (160, 480), (200, 560), (200, 720), (0, 720)]],
    "David_Goffin": [[(0, 0), (150, 0), (140, 45), (118, 90), (116, 180), (116, 260), (140, 330), (140, 420), (0, 420)], [(400, 0), (500, 0), (500, 420), (380, 420), (395, 340), (420, 290), (424, 230), (420, 180), (424, 130), (410, 70)]],
    "Federico_Delbonis": [[(150, 138), (272, 138), (285, 155), (300, 180), (312, 205), (312, 300), (150, 300)]],
    "Filip_Krajinovic": [[(100, 0), (255, 0), (250, 30), (244, 60), (238, 100), (222, 130), (214, 160), (210, 300), (100, 300)]],
    "Gustavo_Kuerten": [[(340, 0), (500, 0), (500, 420), (395, 420), (410, 330), (440, 280), (450, 220), (448, 170), (436, 115), (398, 66), (358, 42)]],
    "Jack_Draper": [[(283, 145), (420, 145), (420, 300), (262, 300), (266, 200), (278, 180)]],
    "Jelena_Ostapenko": [[(312, 145), (430, 145), (430, 330), (262, 330), (262, 215), (290, 175)]],
    "Jil_Teichmann": [[(190, 80), (270, 80), (279, 190), (288, 225), (302, 250), (318, 280), (318, 340), (190, 340)]],
    "Joao_Sousa": [[(298, 0), (500, 0), (500, 300), (300, 300), (300, 200), (312, 140), (310, 105), (304, 85), (298, 60)]],
    "Julia_Goerges": [[(0, 0), (350, 0), (350, 40), (263, 70), (211, 119), (170, 160), (149, 187), (140, 230), (0, 260)]],
    "Justine_Henin": [[(171, 76), (250, 76), (250, 140), (168, 140), (165, 90)], [(100, 98), (127, 98), (131, 104), (138, 112), (138, 130), (100, 130)]],
    "Karolina_Muchova": [[(290, 0), (500, 0), (500, 420), (385, 420), (378, 200), (372, 120), (340, 60), (300, 25)]],
    "Lucas_Pouille": [[(258, 0), (400, 0), (400, 260), (240, 260), (255, 215), (262, 190), (264, 100), (258, 50)]],
    "Marco_Cecchinato": [[(0, 190), (84, 190), (93, 215), (105, 235), (125, 250), (125, 320), (0, 320)]],
    "Marcos_Baghdatis": [[(50, 140), (203, 140), (206, 170), (218, 185), (226, 215), (240, 240), (240, 330), (50, 330)], [(350, 180), (480, 180), (480, 330), (320, 330), (330, 240), (345, 205)]],
    "Mark_Philippoussis": [[(50, 190), (196, 190), (200, 250), (215, 285), (240, 306), (240, 420), (50, 420)], [(376, 215), (480, 215), (480, 420), (290, 420), (320, 300), (350, 245)]],
    "Marta_Kostyuk": [[(50, 70), (165, 70), (170, 110), (172, 160), (185, 200), (195, 225), (195, 260), (50, 260)]],
    "Mikhail_Kukushkin": [[(60, 145), (165, 145), (175, 165), (190, 185), (205, 197), (205, 280), (60, 280)]],
    "Mischa_Zverev": [[(0, 120), (100, 120), (106, 150), (113, 180), (128, 215), (145, 235), (145, 320), (0, 320)], [(243, 140), (360, 140), (360, 320), (185, 320), (192, 238), (214, 215), (232, 180)]],
    "Monica_Puig": [[(392, 150), (500, 150), (500, 330), (360, 330), (372, 205), (384, 180)]],
    "Nikolay_Davydenko": [[(408, 150), (500, 150), (500, 450), (380, 450), (392, 310), (404, 260), (410, 215)]],
    "Philipp_Kohlschreiber": [[(150, 240), (282, 240), (296, 270), (306, 290), (330, 320), (350, 345), (350, 400), (150, 400)]],
    "Sebastien_Grosjean": [[(80, 20), (205, 20), (222, 42), (212, 58), (195, 75), (180, 95), (176, 120), (180, 160), (170, 200), (80, 200)]],
    "Taylor_Townsend": [[(100, 0), (400, 0), (400, 230), (332, 230), (331, 130), (330, 100), (318, 62), (296, 33), (265, 19), (235, 19), (205, 28), (183, 44), (167, 64), (163, 90), (172, 120), (170, 230), (100, 230)]],
}


def grow(mask, pixels):
    """Widens a mask by `pixels` (shrinks it if negative), with rounded corners."""
    soft = mask.filter(ImageFilter.GaussianBlur(abs(pixels)))
    edge = 40 if pixels > 0 else 215
    return soft.point(lambda v: max(0, min(255, (v - edge) * 8 + 128)))


def one_piece(mask, seed):
    """Keeps the part of the mask joined to `seed` by more than a thin strip, so rackets drop off."""
    small = mask.resize((WORK // 4, WORK // 4), Image.Resampling.BILINEAR)
    solid = grow(small, -5).point(lambda v: 255 if v > 128 else 0)
    seed = (seed[0] // 4, seed[1] // 4)
    if solid.getpixel(seed) == 0:
        return mask
    ImageDraw.floodfill(solid, seed, 128)
    joined = grow(grow(solid.point(lambda v: 255 if v == 128 else 0), 5), 3).resize(mask.size, Image.Resampling.BILINEAR)
    return Image.fromarray(np.minimum(np.asarray(mask), np.asarray(joined)))


def hull(points):
    """The outline of a rubber band stretched around some points."""
    points = sorted(set(points))
    def half(points):
        line = []
        for p in points:
            while len(line) > 1 and (line[-1][0] - line[-2][0]) * (p[1] - line[-2][1]) <= (line[-1][1] - line[-2][1]) * (p[0] - line[-2][0]):
                line.pop()
            line.append(p)
        return line[:-1]
    return half(points) + half(points[::-1])


def cut(photo, person, box, jaw):
    x, y, w, h = box
    # A square around the head, big enough for tall hair and caps.
    side = max(w, h) * 3.4
    left, top = x + w / 2 - side / 2, y + h / 2 - side * 0.58
    k = WORK / side
    view = dict(size=(WORK, WORK), method=Image.Transform.AFFINE, data=(1 / k, 0, left, 0, 1 / k, top), resample=Image.Resampling.BICUBIC)
    photo, person = photo.transform(**view), person.transform(**view)
    jaw = np.array([[(a - left) * k, (b - top) * k] for a, b in jaw])
    if jaw[0][0] > jaw[-1][0]:
        jaw = jaw[::-1]
    middle, chin = (jaw[0] + jaw[-1]) / 2, jaw[:, 1].max()
    jaw = middle + (jaw - middle) * 1.04
    fx, fw, fh = middle[0], w * k, chin - (y - top) * k

    # Keep everything above the ears, then narrow from the ears down to the chin.
    keep = Image.new("L", (WORK, WORK), 0)
    draw = ImageDraw.Draw(keep)
    brow = min(jaw[0][1], jaw[-1][1])
    ear, reach = brow + (chin - brow) * 0.42, fw * 1.05
    draw.ellipse((fx - reach, chin - fh * 2.5, fx + reach, chin + fh * 0.35), fill=255)
    draw.rectangle((0, ear, WORK, WORK), fill=0)
    draw.polygon(hull([tuple(p) for p in jaw] + [(fx - reach * 0.92, ear), (fx + reach * 0.92, ear)]), fill=255)
    keep = keep.filter(ImageFilter.GaussianBlur(9)).point(lambda v: max(0, min(255, (v - 128) * 6 + 128)))

    head = Image.fromarray(np.minimum(np.asarray(keep), np.asarray(person)))
    head = one_piece(head, (int(middle[0]), int((middle[1] + chin) / 2)))
    head = grow(head, -2)

    # White edge, then crop to the head and centre it.
    edge = grow(head, 11)
    sticker = Image.new("RGBA", (WORK, WORK), (255, 255, 255, 0))
    sticker.putalpha(edge)
    sticker.paste(photo, (0, 0), head)
    alpha = np.maximum(np.asarray(edge), np.asarray(head))
    sticker.putalpha(Image.fromarray(alpha))
    l, t, r, b = Image.fromarray(alpha).point(lambda v: 255 if v > 60 else 0).getbbox()
    room = max(r - l, b - t)
    cx = (l + r) / 2
    square = tuple(int(v) for v in (cx - room / 2, b - room, cx + room / 2, b))
    return sticker.crop(square).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def main(folder):
    folder = Path(folder).expanduser()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run(["swiftc", "-O", str(HERE / "face_masks.swift"), "-o", str(tmp / "face_masks")], check=True)
        subprocess.run([str(tmp / "face_masks"), str(folder), str(tmp)], check=True, stderr=subprocess.DEVNULL)
        done = cut_all(folder, tmp)
    write_list(done)
    write_credits(done, folder)


def cut_all(folder, masks):
    found = json.loads((masks / "faces.json").read_text())

    def one(name):
        info = found[name]
        # The player is the biggest face in every photo with several people.
        face = BY_HAND.get(name) or max(info["faces"], key=lambda f: f["box"][2], default=None)
        if not face:
            return print("no face found, skipped:", name)
        person = Image.open(masks / f"{name}.all.png").convert("L")
        x, y, w, h = face["box"]
        if info["people"] > 1:
            # Use the mask of just this person, whichever one covers the face.
            alone = [Image.open(masks / f"{name}.{i}.png").convert("L") for i in range(1, info["people"] + 1)]
            best = max(alone, key=lambda m: np.asarray(m.crop((int(x), int(y), int(x + w), int(y + h)))).mean())
            person = Image.fromarray(np.minimum(np.asarray(person), np.asarray(grow(best, 2))))
        for spot in ERASE.get(name, []):
            ImageDraw.Draw(person).polygon([tuple(p) for p in spot], fill=0)
        photo = Image.open(folder / info["file"]).convert("RGB")
        cut(photo, person, face["box"], face["jaw"]).save(OUT / f"{name}.webp", quality=82, method=4)
        return name

    with ThreadPoolExecutor(4) as pool:
        done = [name for name in pool.map(one, sorted(found)) if name]
    print(len(done), "faces cut")
    return done


def write_list(done):
    names = "".join(f'  "{name.replace("_", " ")}",\n' for name in done)
    (OUT.parent / "faces.js").write_text(f"// Players with a photo in faces/. Written by cut_faces.py.\nexport const FACES = new Set([\n{names}]);\n")


def write_credits(done, folder):
    rows = {row["name"]: row for row in csv.DictReader(open(folder / "credits.csv", encoding="utf-8"))}
    link = lambda url, text: f'<a href="{html.escape(url)}">{html.escape(text)}</a>' if url.startswith(("http://", "https://")) else html.escape(text)
    lines = []
    for name in (n.replace("_", " ") for n in done):
        row = rows.get(name)
        if not row:
            print("no credit for", name)
            continue
        author = html.escape(row["author"] or "Author not listed")
        lines.append(f'<tr><th scope="row">{html.escape(name)}</th><td>{author}</td><td>{link(row["license_url"], row["license"])}</td><td>{link(row["source"], "Original")}</td></tr>')
    page = CREDITS.replace("ROWS", "\n".join(lines))
    (OUT.parent / "credits.html").write_text(page, encoding="utf-8")


CREDITS = """<!doctype html>
<html lang="en" data-surface="hard">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Photo credits, Rally Builder</title>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..800&display=swap">
  <link rel="stylesheet" href="styles.css">
</head>
<body class="credits">
<!-- Written by cut_faces.py from the credits.csv that came with the photos. -->
<main class="problem">
  <h1>Photo credits</h1>
  <p>The player photos come from Wikimedia Commons. We cropped each one to the head, removed the background and added a white edge.
    Each cutout is shared under the same license as its original.</p>
  <p><a href="index.html">Back to Rally Builder</a></p>
  <table>
  <thead><tr><th scope="col">Player</th><th scope="col">Photo by</th><th scope="col">License</th><th scope="col">Source</th></tr></thead>
  <tbody>
ROWS
  </tbody>
  </table>
</main>
</body>
</html>
"""


if __name__ == "__main__":
    main(sys.argv[1])

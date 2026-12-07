"""Procedural (Pillow) stand-in art, used when there is no GEMINI_API_KEY or with --demo.

Characters are drawn on solid #00FF00 exactly like the Gemini output, so they go
through the same chroma-key / head-detection / normalisation path in asset_manager.
Pose slugs are free text: the drawing is picked from keywords in the slug
("pointing_angry" -> pointing arm + angry brows), so any slug produces something.
"""
import zlib

from PIL import Image, ImageDraw, ImageOps

SS = 3
GREEN = (0, 255, 0)
INK = (26, 26, 30)
WHITE = (255, 255, 255)
CW, CH = 720, 1000            # drawing canvas
HX, HY, HR = 360, 190, 95     # head centre / radius
S = (360, 350)                # shoulder
HIP = (360, 620)
FEET = 950
LINE = 16

# No green-dominant colours here: they would be keyed out.
ACCENTS = [(226, 68, 68), (60, 120, 220), (240, 150, 50), (150, 90, 200), (40, 60, 110), (220, 90, 160)]


class Canvas:
    def __init__(self, w, h, fill):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * SS, h * SS), fill)
        self.d = ImageDraw.Draw(self.img)

    @staticmethod
    def _s(v):
        return int(round(v * SS))

    def line(self, pts, width=LINE, fill=INK):
        self.d.line([(self._s(x), self._s(y)) for x, y in pts], fill=fill, width=self._s(width), joint="curve")
        for x, y in pts:
            self.circle((x, y), width / 2, fill=fill)

    def circle(self, c, r, fill=None, outline=None, width=0):
        x, y = c
        self.d.ellipse([self._s(x - r), self._s(y - r), self._s(x + r), self._s(y + r)],
                       fill=fill, outline=outline, width=self._s(width))

    def ellipse(self, box, fill=None, outline=None, width=0):
        self.d.ellipse([self._s(v) for v in box], fill=fill, outline=outline, width=self._s(width))

    def rect(self, box, fill=None, outline=None, width=0, radius=0):
        self.d.rounded_rectangle([self._s(v) for v in box], radius=self._s(radius),
                                 fill=fill, outline=outline, width=self._s(width))

    def poly(self, pts, fill=None):
        self.d.polygon([(self._s(x), self._s(y)) for x, y in pts], fill=fill)

    def chord(self, box, start, end, fill=None):
        self.d.chord([self._s(v) for v in box], start, end, fill=fill)

    def arc(self, box, start, end, width=8, fill=INK):
        self.d.arc([self._s(v) for v in box], start, end, fill=fill, width=self._s(width))

    def done(self):
        return self.img.resize((self.w, self.h), Image.LANCZOS)


def _has(slug, *words):
    return any(w in slug for w in words)


def _arms(slug):
    rest_back = [S, (305, 440), (290, 540)]
    rest_front = [S, (415, 440), (430, 540)]
    if _has(slug, "point"):
        return "point", [rest_back, [S, (470, 340), (590, 318)]]
    if _has(slug, "facepalm"):
        return "facepalm", [rest_back, [S, (462, 400), (404, 176)]]
    if _has(slug, "hold", "paper", "document", "receipt", "clipboard", "phone", "money", "cash"):
        return "hold", [rest_back, [S, (440, 440), (520, 410)]]
    if _has(slug, "cross"):
        return "cross", [[S, (270, 440), (430, 425)], [S, (450, 440), (290, 425)]]
    if _has(slug, "shock", "surpris", "gasp", "scream", "panic"):
        return "shock", [[S, (265, 330), (210, 220)], [S, (455, 330), (510, 220)]]
    if _has(slug, "laugh", "lol", "cackl"):
        return "laugh", [[S, (300, 450), (372, 520)], [S, (455, 330), (505, 235)]]
    if _has(slug, "nervous", "sweat", "anxious", "scared", "worried", "plead", "beg"):
        return "nervous", [[S, (300, 450), (350, 482)], [S, (420, 450), (370, 482)]]
    if _has(slug, "shrug", "confus"):
        return "shrug", [[S, (262, 400), (212, 330)], [S, (458, 400), (508, 330)]]
    if _has(slug, "smug", "smirk", "grin", "proud", "hip", "confident"):
        return "smug", [[S, (268, 450), (346, 600)], rest_front]
    if _has(slug, "angry", "mad", "furious", "rage", "yell"):
        return "fists", [[S, (250, 370), (220, 255)], [S, (470, 370), (500, 255)]]
    if _has(slug, "wave", "happy", "cheer", "thumb"):
        return "wave", [rest_back, [S, (455, 330), (505, 225)]]
    return "rest", [rest_back, rest_front]


def _face(slug):
    if _has(slug, "angry", "mad", "furious", "rage", "yell"):
        return "angry"
    if _has(slug, "shock", "surpris", "gasp", "scream", "panic"):
        return "shock"
    if _has(slug, "facepalm"):
        return "closed"
    if _has(slug, "laugh", "lol", "cackl", "happy", "cheer"):
        return "happy"
    if _has(slug, "nervous", "sweat", "anxious", "scared", "worried", "plead", "beg"):
        return "nervous"
    if _has(slug, "smug", "smirk", "grin", "proud", "confident"):
        return "smug"
    if _has(slug, "deadpan", "unimpress", "bored", "tired", "skeptic", "cross", "annoy"):
        return "deadpan"
    return "neutral"


def _outfit(char_id, desc, index):
    text = f"{char_id} {desc}".lower()
    if _has(text, "guard", "security", "police", "officer", "bouncer"):
        return "guard"
    if _has(text, "manager", "boss", "ceo", "owner", "supervisor", "lawyer", "banker", " tie"):
        return "manager"
    if _has(text, "teller", "employee", "cashier", "clerk", "barista", "waiter", "server", "worker", "apron"):
        return "staff"
    return ("cap", "hair", "beanie")[index % 3]


def draw_character(char_id, visual_desc, pose, index, faces="right"):
    """720x1000 RGB image on #00FF00. `index` only picks the accent colour."""
    slug = pose.lower()
    accent = ACCENTS[index % len(ACCENTS)]
    outfit = _outfit(char_id, visual_desc, index)
    arm_kind, arms = _arms(slug)
    face = _face(slug)
    c = Canvas(CW, CH, GREEN)

    # legs, feet, torso
    c.line([HIP, (295, 800), (285, FEET)])
    c.line([HIP, (425, 800), (435, FEET)])
    c.line([(285, FEET), (318, FEET)])
    c.line([(435, FEET), (468, FEET)])
    c.line([(HX, HY + HR), HIP])

    if outfit == "staff":
        c.rect([315, 392, 405, 590], fill=accent, outline=INK, width=8, radius=14)
        c.rect([338, 420, 382, 444], fill=WHITE, outline=INK, width=5, radius=5)
    elif outfit == "manager":
        c.poly([(360, 300), (342, 322), (360, 440), (378, 322)], fill=INK)
        c.poly([(360, 308), (349, 322), (360, 426), (371, 322)], fill=accent)
    elif outfit == "guard":
        c.rect([322, 600, 398, 622], fill=(60, 60, 70), outline=INK, width=6, radius=4)
        c.poly([(372, 392), (400, 392), (400, 420), (386, 436), (372, 420)], fill=INK)
        c.poly([(377, 397), (395, 397), (395, 418), (386, 428), (377, 418)], fill=(250, 205, 70))

    for arm in arms:
        c.line(arm)
    if arm_kind == "fists":
        for arm in arms:
            c.circle(arm[-1], 22, fill=WHITE, outline=INK, width=10)
    if arm_kind in ("shock", "shrug"):
        for arm in arms:
            x, y = arm[-1]
            for dx in (-22, 0, 22):
                c.line([(x, y), (x + dx, y - 36)], width=10)
    if arm_kind == "hold":
        c.rect([492, 318, 590, 440], fill=WHITE, outline=INK, width=8, radius=6)
        for y in (348, 372, 396):
            c.line([(510, y), (572, y)], width=6, fill=(150, 150, 160))

    # head
    c.circle((HX, HY), HR, fill=(255, 214, 208) if face == "angry" else WHITE, outline=INK, width=LINE)

    # headwear / hair
    box = [HX - HR, HY - HR, HX + HR, HY + HR]
    inner = [HX - HR + 14, HY - HR + 14, HX + HR - 14, HY + HR - 2]
    if outfit == "cap":
        c.chord(box, 180, 360, fill=INK)
        c.chord(inner, 180, 360, fill=accent)
        c.line([(HX + 50, HY - 46), (HX + 150, HY - 46)], width=24)
        c.line([(HX + 50, HY - 46), (HX + 150, HY - 46)], width=10, fill=accent)
    elif outfit == "staff":
        c.line([(HX - 76, HY - 60), (HX + 76, HY - 60)], width=30)
        c.line([(HX - 72, HY - 60), (HX + 72, HY - 60)], width=14, fill=accent)
        c.line([(HX + 40, HY - 58), (HX + 150, HY - 48)], width=24)
        c.line([(HX + 40, HY - 58), (HX + 150, HY - 48)], width=10, fill=accent)
    elif outfit == "guard":
        navy = (40, 52, 96)
        c.chord([HX - HR - 6, HY - HR - 22, HX + HR + 6, HY + HR - 30], 180, 360, fill=INK)
        c.chord([HX - HR + 8, HY - HR - 8, HX + HR - 8, HY + HR - 44], 180, 360, fill=navy)
        c.line([(HX - 96, HY - 52), (HX + 150, HY - 52)], width=22)
        c.circle((HX + 30, HY - 84), 13, fill=(250, 205, 70), outline=INK, width=5)
    elif outfit == "manager":
        c.chord(box, 200, 340, fill=INK)
        c.chord([HX - HR + 10, HY - HR + 10, HX + HR - 10, HY + HR - 30], 205, 335, fill=(90, 70, 60))
    elif outfit == "hair":
        c.chord(box, 170, 350, fill=INK)
        c.chord(inner, 176, 344, fill=accent)
    else:  # beanie
        c.chord(box, 185, 355, fill=INK)
        c.chord(inner, 188, 352, fill=accent)
        c.circle((HX, HY - HR - 8), 18, fill=accent, outline=INK, width=8)

    # eyes + brows (character looks right)
    ex1, ex2, ey = HX + 22, HX + 64, HY + 6   # well off-centre so the head clearly looks one way
    if face == "shock":
        for ex in (ex1, ex2):
            c.circle((ex, ey), 18, fill=WHITE, outline=INK, width=7)
            c.circle((ex, ey), 8, fill=INK)
        for ex in (ex1, ex2):
            c.arc([ex - 17, ey - 46, ex + 17, ey - 22], 200, 340, width=8)
    elif face == "happy":
        for ex in (ex1, ex2):
            c.arc([ex - 16, ey - 12, ex + 16, ey + 18], 200, 340, width=9)
    elif face == "closed":
        for ex in (ex1, ex2):
            c.line([(ex - 14, ey), (ex + 14, ey)], width=8)
    else:
        for ex in (ex1, ex2):
            c.circle((ex, ey), 11, fill=INK)
    if face == "angry":
        c.line([(ex1 + 16, ey - 16), (ex1 - 22, ey - 36)], width=10)
        c.line([(ex2 - 16, ey - 16), (ex2 + 20, ey - 36)], width=10)
    elif face == "deadpan":
        for ex in (ex1, ex2):
            c.line([(ex - 17, ey - 13), (ex + 17, ey - 13)], width=9)
    elif face == "nervous":
        c.line([(ex1 - 18, ey - 22), (ex1 + 14, ey - 34)], width=8)
        c.line([(ex2 + 18, ey - 22), (ex2 - 14, ey - 34)], width=8)
        for dx, dy in ((-62, -30), (-76, 14)):
            x, y = HX + dx, HY + dy
            c.poly([(x, y - 22), (x - 11, y + 2), (x + 11, y + 2)], fill=(90, 170, 240))
            c.circle((x, y + 4), 11, fill=(90, 170, 240))
    elif face == "smug":
        c.line([(ex1 - 16, ey - 16), (ex1 + 16, ey - 16)], width=9)
        c.line([(ex2 - 17, ey - 34), (ex2 + 17, ey - 42)], width=9)

    if arm_kind == "facepalm":  # hand over the brow, drawn on top of the head
        c.circle((404, 176), 30, fill=WHITE, outline=INK, width=10)
        for dx in (-18, 0, 18):
            c.line([(404 + dx, 176), (396 + dx, 128)], width=10)

    img = c.done()
    return ImageOps.mirror(img) if faces == "left" else img


def draw_mouths():
    """Five 120x80 RGBA mouth sprites, drawn centred, sized for a 95px-radius head."""
    def blank():
        cv = Canvas(120, 80, (0, 0, 0))
        cv.img = Image.new("RGBA", cv.img.size, (0, 0, 0, 0))
        cv.d = ImageDraw.Draw(cv.img)
        return cv

    dark, tongue, ink = (120, 30, 40, 255), (235, 110, 120, 255), INK + (255,)
    out = {}
    cv = blank(); cv.line([(36, 40), (84, 40)], width=9, fill=ink); out["closed"] = cv.done()
    cv = blank(); cv.ellipse([38, 29, 82, 51], fill=dark, outline=ink, width=8); out["open_small"] = cv.done()
    cv = blank(); cv.ellipse([30, 14, 90, 66], fill=dark, outline=ink, width=8)
    cv.chord([39, 42, 81, 74], 180, 360, fill=tongue); out["open_wide"] = cv.done()
    cv = blank(); cv.arc([30, 6, 96, 54], 20, 120, width=9, fill=ink); out["smirk"] = cv.done()
    cv = blank(); cv.arc([34, 34, 86, 78], 205, 335, width=9, fill=ink); out["frown"] = cv.done()

    # Rhubarb Lip Sync shapes (phoneme-based). A-F are the basic set, G and H the extended one.
    teeth = (255, 255, 255, 255)
    cv = blank(); cv.line([(36, 40), (84, 40)], width=9, fill=ink); out["rh_A"] = cv.done()            # M B P
    cv = blank(); cv.rect([34, 30, 86, 50], fill=teeth, outline=ink, width=7, radius=9)
    cv.line([(40, 40), (80, 40)], width=3, fill=ink); out["rh_B"] = cv.done()                          # K S T, EE
    cv = blank(); cv.ellipse([34, 22, 86, 58], fill=dark, outline=ink, width=8)
    cv.rect([46, 30, 74, 37], fill=teeth, radius=3); out["rh_C"] = cv.done()                           # EH, AE
    cv = blank(); cv.ellipse([30, 12, 90, 68], fill=dark, outline=ink, width=8)
    cv.rect([44, 20, 76, 28], fill=teeth, radius=3)
    cv.chord([39, 44, 81, 76], 180, 360, fill=tongue); out["rh_D"] = cv.done()                         # AA
    cv = blank(); cv.ellipse([42, 22, 78, 58], fill=dark, outline=ink, width=8); out["rh_E"] = cv.done()  # AO, ER
    cv = blank(); cv.ellipse([48, 28, 72, 52], fill=dark, outline=ink, width=8); out["rh_F"] = cv.done()  # UW, OW, W
    cv = blank(); cv.ellipse([36, 26, 84, 54], fill=dark, outline=ink, width=8)
    cv.rect([46, 34, 74, 42], fill=teeth, radius=3); out["rh_G"] = cv.done()                           # F, V
    cv = blank(); cv.ellipse([34, 22, 86, 58], fill=dark, outline=ink, width=8)
    cv.ellipse([46, 26, 74, 46], fill=tongue); out["rh_H"] = cv.done()                                 # L
    return out


def draw_background(theme_slug):
    """Generic flat interior, tinted per theme. 1080x1920 RGB, floor line at y=1400."""
    W, H = 1080, 1920
    palettes = [((218, 232, 238), (196, 214, 224)), ((240, 228, 214), (224, 206, 188)),
                ((228, 224, 242), (208, 202, 228)), ((238, 226, 226), (224, 204, 204))]
    wall, lower = palettes[zlib.crc32(theme_slug.encode()) % len(palettes)]
    outline = (60, 66, 80)
    c = Canvas(W, H, wall)
    c.rect([0, 1120, W, 1400], fill=lower)
    c.rect([0, 1108, W, 1124], fill=tuple(v - 26 for v in lower))
    c.rect([0, 1400, W, H], fill=(214, 190, 160))
    c.rect([0, 1400, W, 1416], fill=(176, 150, 120))
    for i in range(-2, 8):
        x = i * 200
        c.poly([(x, H), (x + 6, H), (x + 206, 1416), (x + 200, 1416)], fill=(200, 174, 144))
    # window
    c.rect([70, 520, 330, 860], fill=WHITE, outline=outline, width=10, radius=10)
    c.rect([92, 542, 308, 838], fill=(170, 214, 240))
    c.poly([(92, 760), (170, 690), (230, 740), (308, 660), (308, 838), (92, 838)], fill=(150, 200, 170))
    c.rect([194, 542, 206, 838], fill=WHITE)
    c.rect([92, 684, 308, 696], fill=WHITE)
    # shelves
    colours = [(240, 150, 120), (250, 210, 110), (130, 180, 220), (160, 200, 150)]
    for row, y in enumerate((640, 820)):
        c.rect([720, y, 1030, y + 18], fill=(150, 120, 96), outline=outline, width=6, radius=4)
        x = 740
        for i in range(4):
            w, h = 46 + ((i + row) % 3) * 12, 70 + ((i * 2 + row) % 3) * 22
            c.rect([x, y - h, x + w, y], fill=colours[(i + row) % 4], outline=outline, width=6, radius=6)
            x += w + 16
    # counter + register
    c.rect([452, 1090, 628, 1420], fill=(150, 118, 92), outline=outline, width=10, radius=8)
    c.rect([472, 1130, 608, 1390], fill=(168, 134, 106), radius=6)
    c.rect([420, 1050, 660, 1096], fill=(120, 92, 72), outline=outline, width=10, radius=12)
    c.rect([490, 960, 600, 1052], fill=(74, 84, 104), outline=outline, width=8, radius=10)
    c.rect([506, 976, 584, 1010], fill=(170, 230, 200), outline=outline, width=5, radius=4)
    return c.done()

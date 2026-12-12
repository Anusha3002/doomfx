"""So here the two visual effects: glowing circles on open palms, and the panel between your fingers.

Everything is drawn with OpenCV, no image files needed. Frames stay uint8 the whole way
and most work happens on a small region around the effect, which keeps it light enough
for a laptop.
"""
import math
import sys

import cv2
import numpy as np

from gestures import INDEX_TIP, THUMB_TIP, hand_size, palm_center

DEFAULT_COLOR = (30, 255, 170)   # BGR, a yellow-green. Same as "#aaff1e" so this should be gooood


def hex_to_bgr(text):
    """'#aaff1e' or 'af1' -> (b, g, r)."""
    s = text.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"'{text}' is not a hex colour like #aaff1e")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


# let's draw the circles!! yay fun


def _ring_layers(S=512):
    """Draw the three ring layers once, as brightness maps. They get rotated every frame."""
    rng = np.random.RandomState(7)           # fixed seed so the runes look the same every run
    c = (S // 2, S // 2)
    R = S // 2 - 6
    aa = cv2.LINE_AA

    # outer ring with tick marks
    outer = np.zeros((S, S), np.uint8)
    cv2.circle(outer, c, R, 255, 3, aa)
    cv2.circle(outer, c, int(R * 0.93), 160, 1, aa)
    for k in range(72):
        a = k * 2 * math.pi / 72
        r0 = R * 0.93
        r1 = R * (0.82 if k % 6 == 0 else 0.88)
        p0 = (int(c[0] + r0 * math.cos(a)), int(c[1] + r0 * math.sin(a)))
        p1 = (int(c[0] + r1 * math.cos(a)), int(c[1] + r1 * math.sin(a)))
        cv2.line(outer, p0, p1, 200, 2 if k % 6 == 0 else 1, aa)

    # middle ring with little scribbles that pass for runes, plus a few dashed arcs
    mid = np.zeros((S, S), np.uint8)
    rm = int(R * 0.72)
    cv2.circle(mid, c, rm, 230, 2, aa)
    cv2.circle(mid, c, int(rm * 0.80), 140, 1, aa)
    for k in range(18):
        a = (k + 0.5) * 2 * math.pi / 18
        cx, cy = c[0] + rm * 0.90 * math.cos(a), c[1] + rm * 0.90 * math.sin(a)
        pts = [(int(cx + rng.uniform(-9, 9)), int(cy + rng.uniform(-9, 9)))
               for _ in range(rng.randint(3, 5))]
        cv2.polylines(mid, [np.array(pts, np.int32)], False, 255, 2, aa)
    for k in range(6):
        start = k * 60 + 8
        r_arc = int(rm * 0.62)
        cv2.ellipse(mid, c, (r_arc, r_arc), 0, start, start + 38, 255, 3, aa)

    # inner ring with a triangle and a bright dot
    inner = np.zeros((S, S), np.uint8)
    ri = int(R * 0.42)
    cv2.circle(inner, c, ri, 255, 3, aa)
    cv2.circle(inner, c, int(ri * 0.55), 190, 2, aa)
    for k in range(3):
        a = k * 2 * math.pi / 3 - math.pi / 2
        b = a + 2 * math.pi / 3
        p0 = (int(c[0] + ri * 0.55 * math.cos(a)), int(c[1] + ri * 0.55 * math.sin(a)))
        p1 = (int(c[0] + ri * 0.55 * math.cos(b)), int(c[1] + ri * 0.55 * math.sin(b)))
        cv2.line(inner, p0, p1, 220, 2, aa)
    cv2.circle(inner, c, 10, 255, -1, aa)

    layers = []
    for layer in (outer, mid, inner):
        f = layer.astype(np.float32) / 255.0
        glow = cv2.GaussianBlur(f, (0, 0), 7) * 1.4 + cv2.GaussianBlur(f, (0, 0), 20)
        layers.append(np.clip(f + glow, 0, 2.0))
    return layers


def _tint(brightness, color_bgr):
    """Brightness map -> coloured uint8 image. Very bright spots go toward white."""
    hot = np.clip(brightness - 0.9, 0, 1)[..., None]
    img = brightness[..., None] * (np.array(color_bgr, np.float32) / 255.0) + hot * 0.8
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def _add_sprite(frame, sprite, center, diameter, angle, gain):
    """Rotate/scale a square sprite onto the frame, added on top so it glows."""
    H, W = frame.shape[:2]
    S = sprite.shape[0]
    pad = int(diameter * 0.75) + 2
    x0, y0 = max(int(center[0]) - pad, 0), max(int(center[1]) - pad, 0)
    x1, y1 = min(int(center[0]) + pad, W), min(int(center[1]) + pad, H)
    if x1 <= x0 or y1 <= y0 or gain <= 0.003:
        return
    M = cv2.getRotationMatrix2D((S / 2, S / 2), angle, diameter / S)
    M[0, 2] += center[0] - S / 2 - x0
    M[1, 2] += center[1] - S / 2 - y0
    warped = cv2.warpAffine(sprite, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    if gain < 0.999:
        warped = cv2.convertScaleAbs(warped, alpha=gain)
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], warped)


class PalmCircles:
    def __init__(self, color_bgr=DEFAULT_COLOR, size=2.5):
        self.size = size   # circle diameter as a multiple of your hand size
        self.layers = [_tint(layer, color_bgr) for layer in _ring_layers()]

    def draw(self, frame, lm, strength, t, brightness=1.0):
        """strength goes 0 -> 1 as the circles bloom in."""
        if strength < 0.01:
            return
        center = palm_center(lm)
        d = hand_size(lm) * self.size * (0.85 + 0.15 * strength)
        g = strength * brightness
        _add_sprite(frame, self.layers[0], center, d, t * 40, g)
        _add_sprite(frame, self.layers[1], center, d * 0.95, -t * 70, g)
        pulse = 0.85 + 0.15 * math.sin(t * 9)
        _add_sprite(frame, self.layers[2], center, d * 0.9, t * 110, g * pulse)


# now the panel art


def placeholder_art(w=1280, h=720):
    """What you see until you give it your own picture or video, basically a placeholder."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = xx / w
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 60 + 90 * t + 40 * (yy / h)
    img[..., 1] = 30 + 50 * (1 - t)
    img[..., 2] = 25 + 40 * (1 - yy / h)
    img = img.astype(np.uint8)
    c = (w // 2, h // 2)
    for k in range(1, 9):
        cv2.circle(img, c, k * 70, (200, 255, 190), 2, cv2.LINE_AA)
    for x in range(0, w, 80):
        cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
    for y in range(0, h, 80):
        cv2.line(img, (0, y), (w, y), (255, 255, 255), 1)
    img = cv2.addWeighted(img, 0.7, np.full_like(img, 20), 0.3, 0)
    cv2.putText(img, "YOUR ART HERE", (w // 2 - 330, h // 2 + 20),
                cv2.FONT_HERSHEY_DUPLEX, 2.6, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.putText(img, "use --panel your_image.png or your_clip.mp4", (w // 2 - 330, h // 2 + 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (210, 255, 210), 2, cv2.LINE_AA)
    return img


class PanelArt:
    """and now a picture or a video to show inside the panel.

    Videos start from their first frame every time the panel opens (call restart()),
    play once, and hold the last frame. Pass loop=True to keep repeating instead.
    """

    VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".gif", ".avi", ".m4v")

    def __init__(self, path=None, loop=False):
        self.img = self.cap = self.last = None
        self.loop = loop
        self.idx = -1
        if path is None:
            self.img = placeholder_art()
        elif path.lower().endswith(self.VIDEO_EXT):
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                sys.exit(f"Could not open the panel video: {path}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        else:
            self.img = cv2.imread(path, cv2.IMREAD_COLOR)
            if self.img is None:
                sys.exit(f"Could not read the panel image: {path}")

    def restart(self):
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.idx, self.last = -1, None

    def get(self, seconds_since_open):
        if self.img is not None:
            return self.img
        target = int(max(seconds_since_open, 0) * self.fps)
        target = target % self.n if self.loop else min(target, self.n - 1)
        if target < self.idx:                # wrapped around, start over
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.idx = -1
        while self.idx < target:             # read forward until we reach the frame we want
            ok, frame = self.cap.read()
            if not ok:
                break
            self.idx += 1
            self.last = frame
        if self.last is None:
            return np.zeros((int(self.cap.get(4)), int(self.cap.get(3)), 3), np.uint8)
        return self.last


# the panel


class FingerPanel:
    """A four-cornered shape between both hands' thumb tips and index tips.

    style "window":  the art is fixed to the screen and the shape is a window onto it.
    style "stretch": the whole picture is squeezed into the shape.
    """

    EDGE_PAD = 28   # extra pixels around the shape for the edge glow

    def __init__(self, art, style="window", color_bgr=DEFAULT_COLOR):
        self.art, self.style, self.color = art, style, color_bgr
        self._src = None
        self._fit = None

    def _fit_to_frame(self, art, W, H):
        """Scale the art to cover the whole frame (cropping the overflow). Cached per art frame."""
        if art is self._src and self._fit is not None and self._fit.shape[:2] == (H, W):
            return self._fit
        ph, pw = art.shape[:2]
        s = max(W / pw, H / ph)
        rw, rh = int(math.ceil(pw * s)), int(math.ceil(ph * s))
        big = cv2.resize(art, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x0, y0 = (rw - W) // 2, (rh - H) // 2
        self._fit = big[y0:y0 + H, x0:x0 + W].copy()
        self._src = art
        return self._fit

    @staticmethod
    def corners(hands, opening):
        """Four corners in order TL, TR, BR, BL. `opening` (0 to 1) unfolds it from the middle line."""
        pts = {}
        for s in "LR":
            a, b = hands[s][THUMB_TIP], hands[s][INDEX_TIP]
            pts[s] = (a, b) if a[1] < b[1] else (b, a)      # (higher point, lower point)
        TL, BL = pts["L"]
        TR, BR = pts["R"]
        k = 1 - (1 - min(opening, 1.0)) ** 3                 # ease-out
        mL, mR = (TL + BL) / 2, (TR + BR) / 2
        return np.array([mL + (TL - mL) * k, mR + (TR - mR) * k,
                         mR + (BR - mR) * k, mL + (BL - mL) * k], np.float32)

    def draw(self, frame, hands, opening, seconds_since_open):
        H, W = frame.shape[:2]
        quad = self.corners(hands, opening)
        if not cv2.isContourConvex(np.round(quad).astype(np.int32)) or cv2.contourArea(quad) < 400:
            return

        # work only inside a box around the shape
        pad = self.EDGE_PAD
        x0 = max(int(quad[:, 0].min()) - pad, 0)
        y0 = max(int(quad[:, 1].min()) - pad, 0)
        x1 = min(int(quad[:, 0].max()) + pad, W)
        y1 = min(int(quad[:, 1].max()) + pad, H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        rw, rh = x1 - x0, y1 - y0
        q = quad - np.array([x0, y0], np.float32)
        art = self.art.get(seconds_since_open)

        if self.style == "window":
            pic = np.ascontiguousarray(self._fit_to_frame(art, W, H)[y0:y1, x0:x1])
            mask = np.zeros((rh, rw), np.uint8)
            cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 255, cv2.LINE_AA)
        else:
            ph, pw = art.shape[:2]
            src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
            M = cv2.getPerspectiveTransform(src, q)
            pic = cv2.warpPerspective(art, M, (rw, rh))
            mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (rw, rh))
        mask = cv2.GaussianBlur(mask, (3, 3), 0)

        # your hands stay in front of the panel
        hull = np.zeros((rh, rw), np.uint8)
        for s in "LR":
            pts = np.round(hands[s] - np.array([x0, y0], np.float32)).astype(np.int32)
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 255)
        grow = max(3, int(hand_size(hands["L"]) * 0.06)) | 1
        hull = cv2.GaussianBlur(cv2.dilate(hull, np.ones((grow, grow), np.uint8)), (5, 5), 0)

        visible = cv2.multiply(mask, 255 - hull, scale=1 / 255)
        weight = visible.astype(np.float32) * (min(opening * 1.4, 1.0) / 255.0)
        region = np.ascontiguousarray(frame[y0:y1, x0:x1])
        frame[y0:y1, x0:x1] = cv2.blendLinear(pic, region, weight, 1.0 - weight)

        # glowing edge, blurred at quarter size to keep it cheap
        edge = np.zeros((rh, rw), np.uint8)
        cv2.polylines(edge, [np.round(q).astype(np.int32)], True, 255, 3, cv2.LINE_AA)
        small = cv2.resize(edge, (max(rw // 4, 1), max(rh // 4, 1)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 2.5)
        glow = cv2.add(cv2.convertScaleAbs(cv2.resize(small, (rw, rh)), alpha=3), edge)
        keep = (255 - hull.astype(np.float32) * 0.7).astype(np.uint8)
        glow = cv2.convertScaleAbs(cv2.multiply(glow, keep, scale=1 / 255), alpha=min(opening, 1.0))
        tint = np.empty((rh, rw, 3), np.uint8)
        tint[:] = np.array(self.color, np.uint8)
        glow3 = cv2.multiply(cv2.cvtColor(glow, cv2.COLOR_GRAY2BGR), tint, scale=1 / 255)
        frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], glow3)

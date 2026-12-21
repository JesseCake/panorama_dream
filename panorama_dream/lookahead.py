"""Settled rendering: new surface is painted in whole blocks just out of view,
so it arrives finished and never changes once visible.

The working buffer is the view plus `ahead` px of ready-made surface on every
side. As the camera moves, the buffer slides and the far side of the margin
becomes unpainted. When the ready-made surface on any side has shrunk to
`renew_at` px, everything unpainted is painted at once, in SD-sized windows
that take most of their area from existing surface as context: a rough pass
(inpainting) followed by `refine` light passes that tidy it, all out of sight.
Visible pixels are never touched, so settled content only ever slides.
"""

import numpy
from PIL import Image, ImageFilter

WINDOW = 512    # SD 1.5's native size: each painting pass works on one window this big
OVERLAP = 128   # when a side is longer than one window, neighbouring windows share this much
FEATHER = 24    # px of existing, still hidden surface each pass may blend into


def _snap(value):
    return max(64, value - value % 8)


def _starts(low, high, total, span):
    """Window starts along one axis covering [low, high) inside [0, total)."""
    if high - low <= span:
        return [min(max(0, (low + high) // 2 - span // 2), total - span)]
    starts, at = [], low
    while at + span < high:
        starts.append(min(at, total - span))
        at += span - OVERLAP
    starts.append(min(max(0, high - span), total - span))
    return starts


class Lookahead:
    def __init__(self, view_w, view_h, ahead, renew_at):
        self.ahead, self.renew_at = ahead, renew_at
        self.wide, self.tall = view_w + 2 * ahead, view_h + 2 * ahead
        self.view = (ahead, ahead, ahead + view_w, ahead + view_h)
        self.pixels = numpy.zeros((self.tall, self.wide, 3), numpy.uint8)
        self.known = numpy.zeros((self.tall, self.wide), bool)
        self.span_w, self.span_h = _snap(min(WINDOW, self.wide)), _snap(min(WINDOW, self.tall))

    # ---- state -------------------------------------------------------------
    def place_view(self, picture):
        x0, y0, x1, y1 = self.view
        self.pixels[y0:y1, x0:x1] = numpy.asarray(picture.convert("RGB"))
        self.known[y0:y1, x0:x1] = True

    def restore(self, picture, known_map):
        pixels = numpy.asarray(picture.convert("RGB"))
        if pixels.shape[:2] != (self.tall, self.wide):
            raise SystemExit("saved frames don't match this scene's canvas/ahead settings; "
                             "use --overwrite to start again")
        self.pixels = pixels.copy()
        self.known = numpy.asarray(known_map.convert("L")) > 127

    def picture(self):
        return Image.fromarray(self.pixels)

    def known_map(self):
        return Image.fromarray((self.known * 255).astype(numpy.uint8), "L")

    # ---- motion ------------------------------------------------------------
    def slide(self, move_x, move_y):
        """Move the content by whole px (+x right, +y down); what is uncovered is unpainted."""
        if move_x == move_y == 0:
            return
        moved, aware = numpy.zeros_like(self.pixels), numpy.zeros_like(self.known)
        rows_from, rows_to = ((slice(0, self.tall - move_y), slice(move_y, self.tall)) if move_y >= 0
                              else (slice(-move_y, self.tall), slice(0, self.tall + move_y)))
        cols_from, cols_to = ((slice(0, self.wide - move_x), slice(move_x, self.wide)) if move_x >= 0
                              else (slice(-move_x, self.wide), slice(0, self.wide + move_x)))
        moved[rows_to, cols_to] = self.pixels[rows_from, cols_from]
        aware[rows_to, cols_to] = self.known[rows_from, cols_from]
        self.pixels, self.known = moved, aware

    def running_low(self):
        x0, y0, x1, y1 = self.view
        r = self.renew_at
        return not self.known[max(0, y0 - r):y1 + r, max(0, x0 - r):x1 + r].all()

    # ---- painting ----------------------------------------------------------
    def _windows(self):
        """Windows covering everything unpainted, side by side: above and below
        the view first, then the full-height sides (which take in the corners)."""
        x0, y0, x1, y1 = self.view
        sides = [("top", x0, 0, x1, y0), ("bottom", x0, y1, x1, self.tall),
                 ("left", 0, 0, x0, self.tall), ("right", x1, 0, self.wide, self.tall)]
        for side, sx0, sy0, sx1, sy1 in sides:
            blank = ~self.known[sy0:sy1, sx0:sx1]
            if not blank.any():
                continue
            rows, cols = numpy.nonzero(blank)
            ux0, ux1 = sx0 + cols.min(), sx0 + cols.max() + 1
            uy0, uy1 = sy0 + rows.min(), sy0 + rows.max() + 1
            if side in ("top", "bottom"):
                wy = min(uy0, self.tall - self.span_h) if side == "top" else max(uy1 - self.span_h, 0)
                for wx in _starts(ux0, ux1, self.wide, self.span_w):
                    yield wx, wy
            else:
                wx = min(ux0, self.wide - self.span_w) if side == "left" else max(ux1 - self.span_w, 0)
                for wy in _starts(uy0, uy1, self.tall, self.span_h):
                    yield wx, wy

    def _weights(self, blank, wx, wy):
        """1 over unpainted pixels, easing to 0 over FEATHER px of hidden painted
        surface, and 0 over anything visible."""
        hard = Image.fromarray((blank * 255).astype(numpy.uint8), "L")
        grown = hard.filter(ImageFilter.MaxFilter(2 * (FEATHER // 2) + 1))
        soft = numpy.asarray(grown.filter(ImageFilter.GaussianBlur(FEATHER / 3)), numpy.float32) / 255
        weights = numpy.maximum(blank.astype(numpy.float32), soft)
        x0, y0, x1, y1 = self.view
        vx0, vy0 = max(x0 - wx, 0), max(y0 - wy, 0)
        vx1, vy1 = min(x1 - wx, self.span_w), min(y1 - wy, self.span_h)
        if vx1 > vx0 and vy1 > vy0:
            visible = numpy.zeros_like(blank)
            visible[vy0:vy1, vx0:vx1] = True
            weights[visible & ~blank] = 0.0
        return weights

    def paint(self, extender, morpher, wording, rough, refine, seed, chance, noise_spread, source):
        """Paint every unpainted area. rough/refine: (strength, steps, passes);
        source(number) gives a random generator. Returns how many windows were painted."""
        painted = 0
        for wx, wy in list(self._windows()):
            ww, wh = self.span_w, self.span_h
            area = (slice(wy, wy + wh), slice(wx, wx + ww))
            before = self.pixels[area].astype(numpy.float32)
            blank = ~self.known[area]
            if not blank.any():
                continue  # an earlier window already covered it
            settled = ~blank
            average = before[settled].mean(axis=0) if settled.any() else numpy.full(3, 128.0)
            speckle = numpy.clip(chance.normal(average, noise_spread, before.shape), 0, 255).astype(numpy.uint8)
            speckle = numpy.asarray(Image.fromarray(speckle).filter(ImageFilter.GaussianBlur(4)), numpy.float32)
            start = numpy.where(blank[:, :, None], speckle, before)
            weights = self._weights(blank, wx, wy)
            strength, steps = rough
            result = extender(image=Image.fromarray(start.round().astype(numpy.uint8)),
                              mask_image=Image.fromarray((weights * 255).astype(numpy.uint8), "L"),
                              width=ww, height=wh, strength=strength, num_inference_steps=steps,
                              generator=source(seed + 100 * painted), **wording).images[0]
            touch_strength, touch_steps, passes = refine
            for turn in range(passes):
                result = morpher(image=result, strength=touch_strength, num_inference_steps=touch_steps,
                                 generator=source(seed + 100 * painted + turn + 1), **wording).images[0]
            after = numpy.asarray(result, numpy.float32)
            # every pass through SD's VAE shifts colour a little; the untouched
            # context shows exactly how much, so undo it before blending in
            steady = (weights < 0.01) & settled
            if steady.sum() > 1000:
                was, now = before[steady], after[steady]
                after = ((after - now.mean(axis=0)) / (now.std(axis=0) + 1e-6)
                         * was.std(axis=0) + was.mean(axis=0))
            mixed = after * weights[:, :, None] + before * (1 - weights[:, :, None])
            self.pixels[area] = numpy.clip(mixed, 0, 255).round().astype(numpy.uint8)
            self.known[area] |= blank
            painted += 1
        return painted

    # ---- output ------------------------------------------------------------
    def video_frame(self, video_cfg, nudge):
        """The view, cover-fitted to the video size and offset by the sub-pixel
        part of the camera position. Nothing in view is still forming, so no
        edges need leaving out."""
        x0, y0, x1, y1 = self.view
        out_w, out_h = video_cfg["width"], video_cfg["height"]
        span_w, span_h = x1 - x0, y1 - y0
        if span_w / span_h > out_w / out_h:
            trim = (span_w - span_h * out_w / out_h) / 2
            box = [x0 + trim, y0, x1 - trim, y1]
        else:
            trim = (span_h - span_w * out_h / out_w) / 2
            box = [x0, y0 + trim, x1, y1 - trim]
        nx, ny = nudge
        return self.picture().resize((out_w, out_h), Image.LANCZOS,
                                     box=(box[0] + nx, box[1] + ny, box[2] + nx, box[3] + ny))

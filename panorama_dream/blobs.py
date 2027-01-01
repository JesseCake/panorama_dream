"""Uneven blobs of colour, seeded into new surface while it grows out of view.

Plain speckle is the same everywhere, so nothing suggests that something large
should go here rather than there. Each blob has a random size, place and wobbly
outline, and a vivid colour taken from the palette. It travels with the surface
and tints it a little on every frame until it reaches the view, which gives SD
time to turn it into a petal, a leaf or a patch of something.
"""

import math

import numpy


def vivid_colours(pictures, count=400, richer=1.6):
    """Colours to choose from: the most colourful areas of the pictures, taken evenly
    across the hues they contain (or the commonest would crowd out the rest), and
    made `richer` times as colourful."""
    dice = numpy.random.default_rng(0)
    areas = numpy.concatenate([numpy.asarray(picture.convert("RGB").resize((48, 48)), dtype=numpy.float32)
                               .reshape(-1, 3) for picture in pictures])
    chroma = areas.max(axis=1) - areas.min(axis=1)
    areas = areas[chroma >= max(numpy.quantile(chroma, 0.7), 20 if chroma.max() > 40 else 0)]
    red, green, blue = areas.T
    hue = numpy.arctan2(math.sqrt(3) * (green - blue), 2 * red - green - blue)
    sector = ((hue / (2 * math.pi) % 1) * 12).astype(int)
    chroma, weight = areas.max(axis=1) - areas.min(axis=1), numpy.zeros(len(areas))
    for each in range(12):
        here = numpy.nonzero(sector == each)[0]
        if len(here) >= 30:  # a hue that is really there, not a few stray pixels
            best = here[chroma[here] >= numpy.quantile(chroma[here], 0.8)]
            weight[best] = 1 / len(best)
    chosen = areas[dice.choice(len(areas), size=count, p=weight / weight.sum() if weight.any() else None)]
    grey = chosen.mean(axis=1, keepdims=True)
    return numpy.clip(grey + (chosen - grey) * richer, 0, 255)


class Blobs:
    def __init__(self, often, strength, sizes, colours, size, seed):
        self.often, self.strength, self.sizes, self.colours = often, strength, sizes, colours
        self.wide, self.tall = size
        self.dice = numpy.random.default_rng([seed, 11])
        self.travelling = []
        self.wait = self._gap()

    def _gap(self):
        """Distance to the next blob, in canvases: irregular, so some come in clusters."""
        return self.dice.exponential(1 / self.often)

    def move(self, step_x, step_y):
        """The camera moved this many whole px: carry the blobs along, and start new ones."""
        for blob in self.travelling:
            blob["x"] -= step_x
            blob["y"] -= step_y
        self.travelling = [blob for blob in self.travelling
                           if -2 * blob["r"] < blob["x"] < self.wide + 3 * blob["r"]
                           and -2 * blob["r"] < blob["y"] < self.tall + 3 * blob["r"]]
        self.wait -= abs(step_x) / self.wide + abs(step_y) / self.tall
        while self.wait <= 0:
            self._start(step_x, step_y)
            self.wait += self._gap()

    def _start(self, step_x, step_y):
        dice, radius = self.dice, self.dice.uniform(*self.sizes)
        x, y = dice.uniform(0, self.wide), dice.uniform(0, self.tall)
        sideways = dice.random() * (abs(step_x) / self.wide + abs(step_y) / self.tall) < abs(step_x) / self.wide
        if sideways:  # just beyond the edge the camera is moving toward
            x = self.wide + 1.5 * radius if step_x > 0 else -1.5 * radius
        else:
            y = self.tall + 1.5 * radius if step_y > 0 else -1.5 * radius
        self.travelling.append({
            "x": x, "y": y, "r": radius, "turn": dice.uniform(0, math.pi), "stretch": dice.uniform(1.0, 1.8),
            "wobble": [(k, dice.uniform(0, 0.5 / k), dice.uniform(0, 2 * math.pi)) for k in (2, 3, 4, 5, 7)],
            "colour": self.colours[dice.integers(len(self.colours))]})

    def tint(self, pixels, growing):
        """Pull `pixels` toward the blobs' colours, only where surface is still growing."""
        rows, cols = numpy.nonzero(growing.max(axis=1) > 0)[0], numpy.nonzero(growing.max(axis=0) > 0)[0]
        if not self.travelling or not len(rows):
            return pixels
        for blob in self.travelling:
            span = 3.5 * blob["r"]  # the furthest a stretched, wobbly outline can reach
            top, bottom = max(rows[0], int(blob["y"] - span)), min(rows[-1] + 1, int(blob["y"] + span))
            left, right = max(cols[0], int(blob["x"] - span)), min(cols[-1] + 1, int(blob["x"] + span))
            if top >= bottom or left >= right:
                continue
            part = numpy.s_[top:bottom, left:right]
            down, across = numpy.mgrid[part]
            dx, dy = across - blob["x"], down - blob["y"]
            cos, sin = math.cos(blob["turn"]), math.sin(blob["turn"])
            along, aside = (dx * cos + dy * sin) / blob["stretch"], (dy * cos - dx * sin) * blob["stretch"]
            angle = numpy.arctan2(aside, along)
            outline = blob["r"] * (1 + sum(size * numpy.cos(k * angle + phase) for k, size, phase in blob["wobble"]))
            inside = numpy.clip((outline - numpy.hypot(along, aside)) / 8 + 0.5, 0, 1) * growing[part]
            pixels[part] += (blob["colour"] - pixels[part]) * (inside * self.strength)[..., None]
        return pixels

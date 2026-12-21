"""Camera motion: per-frame velocity (px/frame, +x right, +y down).

Two modes:
  drift  - constant velocity
  wander - random journeys: ease up to speed in a random direction, cruise,
           ease down to a stop, pause, then set off in a new direction

The picture is never rotated: it always stays the same way up and only slides.
"""

import math

import numpy


class Drift:
    def __init__(self, vel_x, vel_y):
        self.velocity = (float(vel_x), float(vel_y))

    def __next__(self):
        return self.velocity

    def __iter__(self):
        return self


class Wander:
    def __init__(self, path_seed, speed, ramp_frames, cruise, pause, direction_change):
        self.chance = numpy.random.default_rng(path_seed)
        self.speed, self.ramp_frames, self.cruise, self.pause = speed, ramp_frames, cruise, pause
        self.swing = [math.radians(deg) for deg in direction_change]
        self.heading = self.chance.uniform(0, 2 * math.pi)
        self.profile = iter(())
        self.underway = False

    def _frames_between(self, bounds):
        low, high = bounds
        return int(self.chance.integers(low, high + 1))

    def _journey(self):
        """Speed profile of one journey: cosine-eased up, cruise, eased down, pause."""
        if self.underway:  # new direction of travel, swung left or right of the last
            self.heading += self.chance.choice([-1, 1]) * self.chance.uniform(*self.swing)
        self.underway = True
        peak = self.chance.uniform(*self.speed)
        rise, hold, fall, rest = (self._frames_between(self.ramp_frames),
                                  self._frames_between(self.cruise),
                                  self._frames_between(self.ramp_frames),
                                  self._frames_between(self.pause))
        speeds = [peak * (1 - math.cos(math.pi * n / rise)) / 2 for n in range(1, rise + 1)]
        speeds += [peak] * hold
        speeds += [peak * (1 + math.cos(math.pi * n / fall)) / 2 for n in range(1, fall + 1)]
        speeds += [0.0] * rest
        return iter(speeds)

    def __next__(self):
        for pace in self.profile:
            return pace * math.cos(self.heading), pace * math.sin(self.heading)
        self.profile = self._journey()
        return next(self)

    def __iter__(self):
        return self


def from_scene(camera_cfg, path_seed):
    if camera_cfg["mode"] == "drift":
        return Drift(camera_cfg["drift_x"], camera_cfg["drift_y"])
    if camera_cfg["mode"] == "wander":
        return Wander(path_seed, camera_cfg["speed"], camera_cfg["ramp"], camera_cfg["cruise"],
                      camera_cfg["pause"], camera_cfg["direction_change"])
    raise SystemExit(f"camera.mode must be 'drift' or 'wander', not {camera_cfg['mode']!r}")

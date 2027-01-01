"""Render a camera gliding over an endless, ever-growing surface as video frames.

The working surface is a fixed-size window onto an imaginary endless plane.
Each frame the camera moves, uncovering a sliver on the side it travels
toward; that frontier is filled in by inpainting under a soft mask, then the
whole surface is lightly re-imagined with img2img so everything keeps slowly
morphing. A colour steadier stops casts building up through the feedback.

Settings come from a scene file (TOML); see scenes/example.toml and the README.
"""

import os
import shutil
import subprocess
import time
import tomllib

import numpy
from PIL import Image, ImageFilter

from . import device as backends
from . import models
from . import blobs as blobbing
from . import lookahead, motion

RESTING = 0.05  # px/frame: slower than this on both axes counts as standing still

SCENE_DEFAULTS = {
    "model": {"base": "models/sd15", "lora": "", "lora_scale": 1.0},
    "prompt": {"text": "", "negative": "", "guidance": 7.0},
    "canvas": {"width": 512, "height": 512},
    # speeds in px/frame, +x = rightward, +y = down; fractional speeds accumulate.
    # mode "drift": constant drift_x/drift_y. mode "wander": random journeys,
    # each eased up over [ramp] seconds to a speed in [speed], cruising for
    # [cruise] seconds, eased down over [ramp] seconds, resting [pause]
    # seconds, then heading off on a travel direction [direction_change]
    # degrees from the last. Timings are seconds, so they hold at any fps.
    # The picture itself never rotates: it stays upright and only slides.
    "camera": {"mode": "drift", "drift_x": -3.0, "drift_y": -1.0,
               "speed": [1.5, 4.0], "ramp": [1.0, 2.0], "cruise": [4.0, 10.0],
               "pause": [0.5, 1.5], "direction_change": [60, 180]},
    # frontier fill: how far the soft mask reaches in from a leading edge (px),
    # inpaint strength and steps. With morph.settle, new surface is instead
    # painted in blocks out of view: `ahead` px of ready-made surface is kept
    # beyond every edge, a block is painted when it shrinks to `renew_at` px,
    # and each block gets `refine` light tidying passes before it is seen
    # blobs: how many uneven patches of colour to seed per canvas travelled (0 = off),
    # blob_strength: how hard each frame pulls toward them, blob_size: radius range (px)
    # fill_from: colour new surface starts from, the average of the whole "frame"
    # or, place by place, of the finished surface beside the "edge"
    "growth": {"reach_x": 64, "reach_y": 16, "strength": 0.85, "steps": 20, "fill_from": "frame",
               "blobs": 0.0, "blob_strength": 0.4, "blob_size": [40, 110],
               "ahead": 192, "renew_at": 48, "refine": 1},
    # light re-imagining each frame. settle = false: the whole surface keeps
    # morphing. settle = true: content never changes once it is in view
    "morph": {"strength": 0.30, "steps": 20, "settle": False},
    # palette: colour reference every frame is locked to, "first" (the opening
    # frame) or a folder of images (e.g. the training tiles). palette_lock 1.0
    # restores the reference's per-channel average and contrast every frame;
    # lower lets some colour wander. light_lock below 1.0 lets brightness and
    # contrast wander while the colour balance stays held. band_even pulls each horizontal band of
    # band_rows rows toward the frame's overall colour, stopping local casts.
    # undo_tint: how much of the tint each repaint adds is taken back, in areas of
    # about tint_area px. Small areas hold on to blotches that would have melted away
    # sharpen, grain: crispness given back before each repaint, which softens texture.
    # grain_at_edge: how much of the grain reaches surface that's still growing. Less
    # lets large plain shapes form before the texture is added.
    # edge_light, edge_colour: how far new surface is brought to the brightness and the
    # overall colour tone of the rest, each frame, while it's still growing out of view.
    # ground: plain colour the very first frame is dreamt up from.
    "feedback": {"blur": 0.4, "fill_noise": 25.0, "palette": "first", "palette_lock": 1.0,
                 "light_lock": 1.0, "undo_tint": 0.0, "tint_area": 256,
                 "sharpen": 0.0, "grain": 0.0, "grain_at_edge": 1.0, "edge_light": 0.0, "edge_colour": 0.0, "band_rows": 64, "band_even": 0.25, "ground": [128, 128, 128]},
    "video": {"width": 1920, "height": 1080, "fps": 24, "margin": 16, "crf": 18},
    "run": {"frames": 240, "seed": 1000, "output": ""},
}


def read_scene(scene_file):
    with open(scene_file, "rb") as handle:
        given = tomllib.load(handle)
    merged = {section: dict(values) for section, values in SCENE_DEFAULTS.items()}
    for section, values in given.items():
        if section not in merged:
            raise SystemExit(f"{scene_file}: unknown section [{section}]")
        for key, value in values.items():
            if key not in merged[section]:
                raise SystemExit(f"{scene_file}: unknown setting {section}.{key}")
            merged[section][key] = value
    if merged["growth"]["fill_from"] not in ("frame", "edge"):
        raise SystemExit(f'{scene_file}: growth.fill_from must be "frame" or "edge"')
    for section, key in (("model", "base"), ("model", "lora"), ("feedback", "palette"), ("run", "output")):
        value = merged[section][key]
        if isinstance(value, str) and value.startswith("~"):
            merged[section][key] = os.path.expanduser(value)
    return merged


def direction_of(value):
    return (value > 0) - (value < 0)


# ------------------------------------------------------------- picture helpers

def smoothed(line, sigma=32):
    """Soften a line of colours along its length, without darkening the ends."""
    reach = 3 * sigma
    weights = numpy.exp(-0.5 * (numpy.arange(-reach, reach + 1) / sigma) ** 2)
    padded = numpy.pad(line, ((reach, reach), (0, 0)), mode="symmetric")
    return numpy.stack([numpy.convolve(channel, weights / weights.sum(), mode="valid")
                        for channel in padded.T], axis=1)


def colours_beside(pixels, move_x, move_y, reach_x, reach_y):
    """Colours for new surface to start from: those of the finished surface just
    behind the growing edge, place by place along it, so that sky grows from sky
    and ground from ground. Returns a picture-sized array."""
    tall, wide, _channels = pixels.shape
    start = numpy.broadcast_to(pixels.reshape(-1, 3).mean(axis=0), pixels.shape).copy()
    if move_y and reach_y:
        strip = pixels[-2 * reach_y:-reach_y] if move_y < 0 else pixels[reach_y:2 * reach_y]
        start[:] = smoothed(strip.mean(axis=0))[None, :]
    if move_x and reach_x:
        strip = pixels[:, -2 * reach_x:-reach_x] if move_x < 0 else pixels[:, reach_x:2 * reach_x]
        uncovered = slice(wide + move_x - 16, None) if move_x < 0 else slice(0, move_x + 16)
        start[:, uncovered] = smoothed(strip.mean(axis=1))[:, None]
        if not move_y:
            start[:] = smoothed(strip.mean(axis=1))[:, None]
    return start


def slide_surface(surface, move_x, move_y, chance, noise_spread, average=None):
    """Move the surface content by whole pixels. The uncovered sliver is
    filled with soft noise around `average` (by default the whole surface's
    average colour), giving the inpainter neutral ground to build on."""
    pixels = numpy.asarray(surface)
    tall, wide, _channels = pixels.shape
    if average is None:
        average = pixels.reshape(-1, 3).mean(axis=0)
    speckle = numpy.clip(chance.normal(average, noise_spread, pixels.shape), 0, 255).astype(numpy.uint8)
    result = numpy.array(Image.fromarray(speckle).filter(ImageFilter.GaussianBlur(4)))
    rows_from, rows_to = ((slice(0, tall - move_y), slice(move_y, tall)) if move_y >= 0
                          else (slice(-move_y, tall), slice(0, tall + move_y)))
    cols_from, cols_to = ((slice(0, wide - move_x), slice(move_x, wide)) if move_x >= 0
                          else (slice(-move_x, wide), slice(0, wide + move_x)))
    result[rows_to, cols_to] = pixels[rows_from, cols_from]
    return Image.fromarray(result)


def fade_profile(length, reach, heading):
    """1.0 at the leading edge, easing (quadratically) to 0 over `reach` px."""
    if heading == 0 or reach <= 0:
        return numpy.zeros(length)
    distance = numpy.arange(length) if heading < 0 else numpy.arange(length)[::-1]
    return numpy.clip(1 - distance / reach, 0, 1) ** 2


def frontier_mask(wide, tall, heading_x, heading_y, reach_x, reach_y):
    weights = numpy.maximum(fade_profile(wide, reach_x, heading_x)[None, :],
                         fade_profile(tall, reach_y, heading_y)[:, None])
    return Image.fromarray((weights * 255).astype(numpy.uint8), "L")


def colour_signature(pictures):
    """Per-channel average and spread of one or more pictures."""
    stacked = numpy.concatenate([numpy.asarray(pic.convert("RGB"), dtype=numpy.float32).reshape(-1, 3)
                                 for pic in pictures])
    return stacked.mean(axis=0), stacked.std(axis=0)


def palette_pictures(setting, opening_frame):
    if setting == "first":
        return [opening_frame]
    names = sorted(name for name in os.listdir(setting)
                   if os.path.splitext(name)[1].lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not names:
        raise SystemExit(f"feedback.palette: no images in {setting}")
    return [Image.open(os.path.join(setting, name)) for name in names]


def palette_from(setting, opening_frame):
    return colour_signature(palette_pictures(setting, opening_frame))


def lock_colours(surface, signature, amount, band_rows, band_even, light=1.0):
    """Hold the surface to a reference colour signature.

    Every pass through SD's VAE shifts colour slightly (toward magenta, and
    darker), and through a feedback loop that compounds: 120 round trips alone
    turn a grey frame strongly magenta. Restoring each channel's average and
    spread to the reference every frame leaves the content alone but gives the
    drift nothing to build on. Each horizontal band is then evened toward the
    frame's overall colour so no local cast can form either.

    `light` is how much of the reference's brightness and contrast is imposed
    too. Below 1 the reference is first scaled toward the frame's own, so a dark
    stretch keeps the reference's colour balance without being lifted to match it.
    """
    pixels = numpy.asarray(surface).astype(numpy.float32)
    goal_mean, goal_spread = signature
    flat = pixels.reshape(-1, 3)
    now_mean, now_spread = flat.mean(axis=0), flat.std(axis=0) + 1e-6
    goal_mean = goal_mean * (1 + (now_mean.mean() / max(goal_mean.mean(), 1e-6) - 1) * (1 - light))
    goal_spread = goal_spread * (1 + (now_spread.mean() / max(goal_spread.mean(), 1e-6) - 1) * (1 - light))
    matched = (pixels - now_mean) / now_spread * goal_spread + goal_mean
    pixels += (matched - pixels) * amount
    if band_even > 0:
        overall = pixels.reshape(-1, 3).mean(axis=0)
        for first_row in range(0, pixels.shape[0], band_rows):
            chunk = pixels[first_row:first_row + band_rows]
            chunk += (overall - chunk.reshape(-1, 3).mean(axis=0)) * band_even
    return Image.fromarray(numpy.clip(pixels, 0, 255).round().astype(numpy.uint8))


def undo_tint(before, after, mask, amount, cell):
    """Take back the overall tint one repaint added, place by place.

    Every repaint shifts colour slightly (toward magenta, and darker). Comparing
    the surface before and after shows how much, in each area of about `cell` px;
    smaller changes are the picture evolving, and are kept. New surface under the
    mask has nothing to be compared with, so it's left as it was painted.
    """
    was = numpy.asarray(before).astype(numpy.float32)
    now = numpy.asarray(after).astype(numpy.float32)
    tall, wide, _channels = was.shape
    known = (numpy.ones((tall, wide), dtype=numpy.float32) if mask is None
             else 1 - numpy.asarray(mask).astype(numpy.float32) / 255)
    cells = (max(1, wide // cell), max(1, tall // cell))

    def broad(layer):
        return numpy.asarray(Image.fromarray(layer, "F").resize(cells, Image.BOX)
                             .resize((wide, tall), Image.BICUBIC))

    weight = numpy.maximum(broad(known), 1e-3)
    for channel in range(3):
        tint = broad((now[..., channel] - was[..., channel]) * known) / weight
        now[..., channel] -= tint * known * amount
    return Image.fromarray(numpy.clip(now, 0, 255).round().astype(numpy.uint8))


def freshen(surface, sharpen, grain, chance, mask=None, at_edge=1.0):
    """Give the repaint something crisp to work from. Every pass loses a little
    fine texture: `sharpen` lifts what's left, and `grain` adds fine light and
    dark specks (no colour) for SD to turn into new texture."""
    if sharpen > 0:
        surface = surface.filter(ImageFilter.UnsharpMask(radius=2, percent=round(100 * sharpen), threshold=0))
    if grain > 0:
        pixels = numpy.asarray(surface).astype(numpy.float32)
        specks = chance.normal(0, grain, pixels.shape[:2] + (1,))
        if mask is not None and at_edge < 1:
            growing = numpy.sqrt(numpy.asarray(mask).astype(numpy.float32) / 255)[..., None]
            specks *= 1 - growing * (1 - at_edge)
        pixels += specks
        surface = Image.fromarray(numpy.clip(pixels, 0, 255).round().astype(numpy.uint8))
    return surface


def match_edge(surface, mask, light_amount, colour_amount):
    """Bring the growing edge toward the overall brightness and colour tone of the
    finished surface, as a whole, so its own lights, darks and colours stay. New
    surface that arrives darker or yellower would otherwise make the palette lock
    push everything the other way, a little every frame."""
    pixels = numpy.asarray(surface).astype(numpy.float32)
    growing = numpy.sqrt(numpy.asarray(mask).astype(numpy.float32) / 255)[..., None]
    edge = numpy.maximum((pixels * growing).sum(axis=(0, 1)) / max(growing.sum(), 1e-6), 1.0)
    rest = numpy.maximum((pixels * (1 - growing)).sum(axis=(0, 1)) / max((1 - growing).sum(), 1e-6), 1.0)
    light = numpy.clip(rest.mean() / edge.mean(), 0.5, 2.0) - 1
    tone = numpy.clip((rest / rest.mean()) / (edge / edge.mean()), 0.67, 1.5) - 1
    pixels *= 1 + (light * light_amount + tone * colour_amount) * growing
    return Image.fromarray(numpy.clip(pixels, 0, 255).round().astype(numpy.uint8))


def hidden_edges(camera_cfg):
    """Edges that may still be forming, which the video therefore leaves out.
    Fixed for the whole render so the framing never jumps when direction changes."""
    if camera_cfg["mode"] == "wander":
        return {"left", "right", "top", "bottom"}
    edges = set()
    if camera_cfg["drift_x"]:
        edges.add("right" if camera_cfg["drift_x"] > 0 else "left")
    if camera_cfg["drift_y"]:
        edges.add("bottom" if camera_cfg["drift_y"] > 0 else "top")
    return edges


def frame_for_video(surface, edges, scene, nudge=(0.0, 0.0)):
    """Leave out the still-forming edges, cover-fit to the video size, and
    offset the window by `nudge`: the sub-pixel part of the camera position.

    The working surface only ever moves by whole pixels (resampling it every
    frame would blur the feedback loop), so slow motion alone would step in
    visible 1px jumps. Offsetting the window by the leftover fraction makes
    the motion in the video continuous all the way down to a standstill, and since
    it happens in the one resample to video size it adds no blur.
    """
    grow_cfg, video_cfg = scene["growth"], scene["video"]
    wide, tall = surface.size
    skip_x = grow_cfg["reach_x"] + video_cfg["margin"]
    skip_y = grow_cfg["reach_y"] + video_cfg["margin"]
    # always at least 1px inside, so a sub-pixel nudge never reads past an edge
    x_from = skip_x if "left" in edges else 1
    y_from = skip_y if "top" in edges else 1
    x_to = wide - skip_x if "right" in edges else wide - 1
    y_to = tall - skip_y if "bottom" in edges else tall - 1
    out_w, out_h = video_cfg["width"], video_cfg["height"]
    span_w, span_h = x_to - x_from, y_to - y_from
    if span_w / span_h > out_w / out_h:  # wider than the video: trim both sides equally
        x_from += (span_w - span_h * out_w / out_h) / 2
        x_to = x_from + span_h * out_w / out_h
    else:  # taller: trim above and below
        y_from += (span_h - span_w * out_h / out_w) / 2
        y_to = y_from + span_w * out_h / out_w
    nx, ny = nudge
    return surface.resize((out_w, out_h), Image.LANCZOS,
                          box=(x_from + nx, y_from + ny, x_to + nx, y_to + ny))


def seems_empty(surface):
    return float(numpy.asarray(surface).std()) < 2.0


def make_movie(frames_dir, fps, crf, movie):
    tool = shutil.which("ffmpeg")
    command = [tool or "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", os.path.join(frames_dir, "%05d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), movie]
    if not tool:
        print("ffmpeg not installed; encode later with:\n  " + " ".join(command))
        return
    subprocess.run(command, check=True)
    print(f"video: {movie}")


# ------------------------------------------------------------------ main loop

def run_settled(scene, title, output, surface_dir, frames_dir, finished,
                extender, morpher, wording):
    """morph.settle: paint new surface in blocks out of view (see lookahead.py)."""
    size_cfg, camera_cfg, grow_cfg = scene["canvas"], scene["camera"], scene["growth"]
    morph_cfg, loop_cfg, run_cfg = scene["morph"], scene["feedback"], scene["run"]
    frame_count, base_seed = run_cfg["frames"], run_cfg["seed"]
    ahead = lookahead.Lookahead(size_cfg["width"], size_cfg["height"],
                                grow_cfg["ahead"], grow_cfg["renew_at"])
    known_file = os.path.join(output, "painted.png")  # which buffer pixels exist, for --resume
    rough = (grow_cfg["strength"], grow_cfg["steps"])
    tidy = (morph_cfg["strength"], morph_cfg["steps"], grow_cfg["refine"])
    chance = numpy.random.default_rng(base_seed + 7)

    def paint_out_of_view(number):
        began = time.time()
        windows = ahead.paint(extender, morpher, wording, rough, tidy, base_seed + 10_000 * number,
                              chance, loop_cfg["fill_noise"], backends.noise_source)
        print(f"  painted {windows} new block window(s) out of view in {time.time() - began:.1f}s",
              flush=True)

    def keep(index, nudge=(0.0, 0.0)):
        ahead.picture().save(os.path.join(surface_dir, f"{index:05d}.png"))
        ahead.known_map().save(known_file)
        ahead.video_frame(scene["video"], nudge).save(os.path.join(frames_dir, f"{index:05d}.png"))

    if finished:
        first = int(finished[-1][:5]) + 1
        if not os.path.exists(known_file):
            raise SystemExit(f"{output} wasn't rendered with morph.settle; use --overwrite")
        ahead.restore(Image.open(os.path.join(surface_dir, finished[-1])), Image.open(known_file))
        print(f"resuming at frame {first}")
    else:
        first = 1
        plain = Image.new("RGB", (size_cfg["width"], size_cfg["height"]),
                          tuple(int(c) for c in loop_cfg["ground"]))
        opening = morpher(image=plain, strength=1.0, num_inference_steps=morph_cfg["steps"],
                          generator=backends.noise_source(base_seed), **wording).images[0]
        ahead.place_view(opening)
        print(f"settled: keeping {grow_cfg['ahead']} px of surface ready beyond every edge")
        paint_out_of_view(0)
        keep(0)

    camera = motion.from_scene(camera_cfg, base_seed, scene["video"]["fps"])
    carry_x = carry_y = 0.0
    for _unused in range(1, first):  # on resume, replay the path up to where it stopped
        vel_x, vel_y = next(camera)
        carry_x, carry_y = carry_x + vel_x - int(carry_x + vel_x), carry_y + vel_y - int(carry_y + vel_y)
    blocks = 1
    loop_began = time.time()
    for index in range(first, frame_count):
        vel_x, vel_y = next(camera)
        carry_x += vel_x
        carry_y += vel_y
        whole_x, whole_y = int(carry_x), int(carry_y)
        carry_x -= whole_x
        carry_y -= whole_y
        ahead.slide(-whole_x, -whole_y)
        if ahead.running_low():
            paint_out_of_view(blocks)
            blocks += 1
        keep(index, (carry_x, carry_y))
        per_frame = (time.time() - loop_began) / (index - first + 1)
        print(f"frame {index + 1}/{frame_count}  v=({vel_x:+.2f},{vel_y:+.2f})  "
              f"{per_frame:.1f}s/frame  {per_frame * (frame_count - index - 1) / 60:.1f} min left",
              flush=True)

    make_movie(frames_dir, scene["video"]["fps"], scene["video"]["crf"],
               os.path.join(output, f"{title}.mp4"))


TRIES = 4  # attempts at a frame that comes out blank, before giving up


def execute(opts):
    scene = read_scene(opts.scene)
    if opts.frames:
        scene["run"]["frames"] = opts.frames
    if opts.drift:
        scene["camera"].update(mode="drift", drift_x=opts.drift[0], drift_y=opts.drift[1])
    if opts.wander:
        scene["camera"]["mode"] = "wander"
    for key in ("speed", "ramp", "cruise", "pause"):
        if getattr(opts, key):
            scene["camera"][key] = getattr(opts, key)
            if scene["camera"]["mode"] != "wander":
                print(f"note: --{key} only affects the wander camera; add --wander to use it")
    if opts.settle:
        scene["morph"]["settle"] = True
    for key in ("palette_lock", "light_lock", "band_even"):
        asked = getattr(opts, key)
        if asked is not None:  # 0 is a real choice
            if not 0 <= asked <= 1:
                raise SystemExit(f"--{key.replace('_', '-')} must be from 0 to 1")
            scene["feedback"][key] = asked
    title = os.path.splitext(os.path.basename(opts.scene))[0]
    output = opts.out or scene["run"]["output"] or os.path.join("renders", title)
    surface_dir, frames_dir = os.path.join(output, "canvas"), os.path.join(output, "view")
    os.makedirs(surface_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    finished = sorted(name for name in os.listdir(surface_dir) if name.endswith(".png"))
    if finished and not (opts.resume or opts.overwrite):
        raise SystemExit(f"{output} already has {len(finished)} frames: pass --resume to "
                         f"continue or --overwrite to start again")
    if opts.overwrite:
        for folder in (surface_dir, frames_dir):
            for name in os.listdir(folder):
                os.remove(os.path.join(folder, name))
        finished = []

    model_cfg, words_cfg, size_cfg = scene["model"], scene["prompt"], scene["canvas"]
    camera_cfg, grow_cfg, morph_cfg = scene["camera"], scene["growth"], scene["morph"]
    loop_cfg, run_cfg = scene["feedback"], scene["run"]
    wide, tall, frame_count, base_seed = (size_cfg["width"], size_cfg["height"],
                                          run_cfg["frames"], run_cfg["seed"])
    edges = hidden_edges(camera_cfg)
    masks = {}  # one soft mask per leading-edge combination, made when first needed
    settling = bool(morph_cfg["settle"])
    wording = dict(prompt=words_cfg["text"], negative_prompt=words_cfg["negative"],
                   guidance_scale=words_cfg["guidance"])

    chosen = backends.activate(opts.device)
    began = time.time()
    extender, morpher = models.painters(model_cfg["base"], chosen,
                                        model_cfg["lora"] or None, model_cfg["lora_scale"])
    print(f"model ready in {time.time() - began:.1f}s")
    if settling:
        return run_settled(scene, title, output, surface_dir, frames_dir, finished,
                           extender, morpher, wording)

    def keep(index, surface, nudge=(0.0, 0.0)):
        surface.save(os.path.join(surface_dir, f"{index:05d}.png"))
        frame_for_video(surface, edges, scene, nudge).save(os.path.join(frames_dir, f"{index:05d}.png"))

    if finished:
        first = int(finished[-1][:5]) + 1
        surface = Image.open(os.path.join(surface_dir, finished[-1])).convert("RGB")
        print(f"resuming at frame {first}")
    else:
        first = 1
        plain = Image.new("RGB", (wide, tall), tuple(int(c) for c in loop_cfg["ground"]))
        surface = morpher(image=plain, strength=1.0, num_inference_steps=morph_cfg["steps"],
                          generator=backends.noise_source(base_seed), **wording).images[0]
        if loop_cfg["palette"] != "first":  # or the video would open with a flash of other colours
            surface = lock_colours(surface, palette_from(loop_cfg["palette"], surface),
                                   loop_cfg["palette_lock"], loop_cfg["band_rows"],
                                   loop_cfg["band_even"], loop_cfg["light_lock"])
        keep(0, surface)

    opening = Image.open(os.path.join(surface_dir, "00000.png")).convert("RGB")
    signature = palette_from(loop_cfg["palette"], opening)
    print("palette: " + ("opening frame" if loop_cfg["palette"] == "first" else loop_cfg["palette"])
          + f", average RGB {numpy.round(signature[0]).astype(int).tolist()}")
    camera = motion.from_scene(camera_cfg, base_seed, scene["video"]["fps"])
    blobs = (blobbing.Blobs(grow_cfg["blobs"], grow_cfg["blob_strength"], grow_cfg["blob_size"],
                            blobbing.vivid_colours(palette_pictures(loop_cfg["palette"], opening)),
                            (wide, tall), base_seed) if grow_cfg["blobs"] > 0 else None)
    past_x = past_y = 0.0
    for _unused in range(1, first):  # on resume, replay the path up to where it stopped
        vel_x, vel_y = next(camera)
        past_x, past_y = past_x + vel_x, past_y + vel_y
        if blobs:
            blobs.move(int(past_x), int(past_y))
        past_x, past_y = past_x - int(past_x), past_y - int(past_y)
    if camera_cfg["mode"] == "drift":
        print(f"camera: drift ({camera_cfg['drift_x']}, {camera_cfg['drift_y']}) px/frame")
    else:
        print(f"camera: wander, speed {camera_cfg['speed']} px/frame, "
              f"cruise {camera_cfg['cruise']} s, ramp {camera_cfg['ramp']} s, "
              f"pause {camera_cfg['pause']} s, direction changes {camera_cfg['direction_change']} deg")
    chance = numpy.random.default_rng(base_seed + first)
    carry_x = carry_y = 0.0
    loop_began = time.time()
    for index in range(first, frame_count):
        vel_x, vel_y = next(camera)
        carry_x += vel_x
        carry_y += vel_y
        whole_x, whole_y = int(carry_x), int(carry_y)  # whole px now; the rest carries over
        carry_x -= whole_x
        carry_y -= whole_y

        start_colour = (colours_beside(numpy.asarray(surface), -whole_x, -whole_y,
                                       grow_cfg["reach_x"], grow_cfg["reach_y"])
                        if grow_cfg["fill_from"] == "edge" else None)
        surface = slide_surface(surface, -whole_x, -whole_y, chance, loop_cfg["fill_noise"], start_colour)
        heading = (direction_of(vel_x) if abs(vel_x) >= RESTING else 0,
                   direction_of(vel_y) if abs(vel_y) >= RESTING else 0)
        # a whole-pixel step always uncovers a sliver, even while easing to a stop
        heading = (heading[0] or direction_of(whole_x), heading[1] or direction_of(whole_y))
        if loop_cfg["blur"] > 0:  # softening the feedback stops artefact lines reinforcing
            surface = surface.filter(ImageFilter.GaussianBlur(loop_cfg["blur"]))
        if heading != (0, 0):  # standing still uncovers nothing, so no frontier fill
            if heading not in masks:
                masks[heading] = frontier_mask(wide, tall, *heading,
                                               grow_cfg["reach_x"], grow_cfg["reach_y"])
        surface = freshen(surface, loop_cfg["sharpen"], loop_cfg["grain"],
                          numpy.random.default_rng([base_seed, index]),
                          masks.get(heading), loop_cfg["grain_at_edge"])
        if blobs:
            blobs.move(whole_x, whole_y)
            if heading in masks:
                growing = numpy.sqrt(numpy.asarray(masks[heading]).astype(numpy.float32) / 255)
                tinted = blobs.tint(numpy.asarray(surface).astype(numpy.float32), growing)
                surface = Image.fromarray(numpy.clip(tinted, 0, 255).round().astype(numpy.uint8))
        for attempt in range(TRIES):
            # the same noise first, since a one-off GPU fault won't repeat; then other noise
            fresh = 0 if attempt < 2 else attempt * 1_000_003
            grown = surface
            if heading != (0, 0):
                # handed on still in latent form: one VAE round trip per frame, not two
                grown = extender(image=surface, mask_image=masks[heading], width=wide, height=tall,
                                 strength=grow_cfg["strength"], num_inference_steps=grow_cfg["steps"],
                                 generator=backends.noise_source(base_seed + 2 * index + fresh),
                                 output_type="latent", **wording).images
            grown = morpher(image=grown, strength=morph_cfg["strength"],
                            num_inference_steps=morph_cfg["steps"],
                            generator=backends.noise_source(base_seed + 2 * index + 1 + fresh),
                            **wording).images[0]
            # judged before the colour lock, which would disguise a blank frame
            if not seems_empty(grown):
                break
            print(f"warning: frame {index + 1} came out blank (try {attempt + 1} of {TRIES})", flush=True)
        else:
            raise SystemExit(f"frame {index + 1} stayed blank after {TRIES} tries; the frames before it "
                             f"are kept, so --resume continues from there")
        if loop_cfg["undo_tint"] > 0:
            grown = undo_tint(surface, grown, masks.get(heading), loop_cfg["undo_tint"],
                              loop_cfg["tint_area"])
        if (loop_cfg["edge_light"] > 0 or loop_cfg["edge_colour"] > 0) and heading in masks:
            grown = match_edge(grown, masks[heading], loop_cfg["edge_light"], loop_cfg["edge_colour"])
        surface = grown
        surface = lock_colours(surface, signature, loop_cfg["palette_lock"],
                               loop_cfg["band_rows"], loop_cfg["band_even"], loop_cfg["light_lock"])
        # carry_x/carry_y: how far the camera has gone beyond the whole pixels applied
        keep(index, surface, (carry_x, carry_y))

        per_frame = (time.time() - loop_began) / (index - first + 1)
        print(f"frame {index + 1}/{frame_count}  v=({vel_x:+.2f},{vel_y:+.2f})  "
              f"{per_frame:.1f}s/frame  {per_frame * (frame_count - index - 1) / 60:.1f} min left",
              flush=True)

    make_movie(frames_dir, scene["video"]["fps"], scene["video"]["crf"],
               os.path.join(output, f"{title}.mp4"))

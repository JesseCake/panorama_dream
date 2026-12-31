"""Turn a folder of photos into square training tiles."""

import math
import os
import random
import re

from PIL import Image, ImageOps

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def largest_centred_square(photo):
    wide, tall = photo.size
    edge = min(wide, tall)
    from_left, from_top = (wide - edge) // 2, (tall - edge) // 2
    return photo.crop((from_left, from_top, from_left + edge, from_top + edge))


def several_squares(photo, count, dice):
    """Up to two of the largest squares, from the photo's two ends (one, centred,
    if the photo is nearly square), then close-ups half that size, taken from
    each quarter of the photo in turn at a random spot."""
    wide, tall = photo.size
    edge = min(wide, tall)
    if max(wide, tall) < 1.15 * edge:
        squares = [largest_centred_square(photo)]
    else:
        squares = [photo.crop((0, 0, edge, edge)),
                   photo.crop((wide - edge, tall - edge, wide, tall))]
    close = edge // 2
    for number in range(count - len(squares)):
        right, low = number % 2, number // 2 % 2
        from_left = right * (wide // 2) + dice.randint(0, wide // 2 - close)
        from_top = low * (tall // 2) + dice.randint(0, tall // 2 - close)
        squares.append(photo.crop((from_left, from_top, from_left + close, from_top + close)))
    return squares[:count]


def even_squares(photo, count, view, dice):
    """Squares all `view` px wide, so the subject keeps one scale. The photo is
    divided into a grid with room for them all, and each comes from its own cell."""
    wide, tall = photo.size
    edge = min(view, wide, tall)
    columns = min(range(1, count + 1),
                  key=lambda n: abs(n / math.ceil(count / n) - wide / tall))
    rows = math.ceil(count / columns)
    squares = []
    for cell in sorted(dice.sample(range(columns * rows), count)):
        from_left = int((cell % columns + dice.random()) / columns * (wide - edge))
        from_top = int((cell // columns + dice.random()) / rows * (tall - edge))
        squares.append(photo.crop((from_left, from_top, from_left + edge, from_top + edge)))
    return squares


def execute(opts):
    if opts.crops < 1:
        raise SystemExit("--crops must be 1 or more")
    if opts.view < 0:
        raise SystemExit("--view must be 1 or more")
    dice = random.Random(opts.seed)
    sources = sorted(name for name in os.listdir(opts.photos)
                     if os.path.splitext(name)[1].lower() in PHOTO_TYPES)
    if not sources:
        raise SystemExit(f"no photos found in {opts.photos}")
    os.makedirs(opts.dest, exist_ok=True)
    if any(name.endswith(".png") for name in os.listdir(opts.dest)) and not opts.overwrite:
        raise SystemExit(f"{opts.dest} already has tiles; pass --overwrite to replace them")

    if opts.overwrite:  # a shorter new set must not leave old tiles behind it
        for name in os.listdir(opts.dest):
            if re.fullmatch(r"\d{4,}\.png", name):
                os.remove(os.path.join(opts.dest, name))

    made, used, undersized = 0, 0, []
    for name in sources:
        try:
            photo = ImageOps.exif_transpose(Image.open(os.path.join(opts.photos, name)))
            photo = photo.convert("RGB")
        except Exception as problem:  # unreadable file: report it and carry on
            print(f"  skip {name}: {problem}")
            continue
        if opts.view:
            squares = even_squares(photo, opts.crops, opts.view, dice)
        elif opts.crops == 1:
            squares = [largest_centred_square(photo)]
        else:
            squares = several_squares(photo, opts.crops, dice)
        if min(square.width for square in squares) < opts.size:
            undersized.append(name)
        used += 1
        for square in squares:
            made += 1
            tile_name = f"{made:04d}.png"  # numbered by tiles made, so never any gaps
            square.resize((opts.size, opts.size), Image.LANCZOS).save(os.path.join(opts.dest, tile_name))
            print(f"  {name} -> {tile_name}")

    print(f"{made} tiles from {used} photos in {opts.dest} ({len(sources) - used} photos skipped)")
    if undersized:
        listed = ", ".join(undersized[:5]) + (" ..." if len(undersized) > 5 else "")
        print(f"warning: {len(undersized)} photos had crops under {opts.size}px that had to be "
              f"enlarged (softer tiles): {listed}")

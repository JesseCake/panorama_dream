"""Turn a folder of photos into square training tiles."""

import os

from PIL import Image, ImageOps

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def largest_centred_square(photo):
    wide, tall = photo.size
    edge = min(wide, tall)
    from_left, from_top = (wide - edge) // 2, (tall - edge) // 2
    return photo.crop((from_left, from_top, from_left + edge, from_top + edge))


def execute(opts):
    sources = sorted(name for name in os.listdir(opts.photos)
                     if os.path.splitext(name)[1].lower() in PHOTO_TYPES)
    if not sources:
        raise SystemExit(f"no photos found in {opts.photos}")
    os.makedirs(opts.dest, exist_ok=True)
    if any(name.endswith(".png") for name in os.listdir(opts.dest)) and not opts.overwrite:
        raise SystemExit(f"{opts.dest} already has tiles; pass --overwrite to replace them")

    made, undersized = 0, []
    for name in sources:
        try:
            photo = ImageOps.exif_transpose(Image.open(os.path.join(opts.photos, name)))
            photo = photo.convert("RGB")
        except Exception as problem:  # unreadable file: report it and carry on
            print(f"  skip {name}: {problem}")
            continue
        photo = largest_centred_square(photo)
        if photo.width < opts.size:
            undersized.append(name)
        made += 1
        tile_name = f"{made:04d}.png"  # numbered by tiles made, so never any gaps
        photo.resize((opts.size, opts.size), Image.LANCZOS).save(os.path.join(opts.dest, tile_name))
        print(f"  {name} -> {tile_name}")

    print(f"{made} tiles in {opts.dest} ({len(sources) - made} skipped)")
    if undersized:
        listed = ", ".join(undersized[:5]) + (" ..." if len(undersized) > 5 else "")
        print(f"warning: {len(undersized)} photos were under {opts.size}px and had to be "
              f"enlarged (softer tiles): {listed}")

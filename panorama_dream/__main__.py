"""panorama-dream command line: python pano-dream <command> ..."""

import argparse
import os

from .device import CHOICES

WEIGHTS = "models/sd15"


def folder_name(path):
    return os.path.basename(os.path.abspath(path))


def cli():
    parser = argparse.ArgumentParser(
        prog="python pano-dream",
        description="LoRA training and endless gliding panoramas with SD 1.5")
    parser.add_argument("--device", default="auto", choices=CHOICES,
                        help="compute backend (default auto: the first usable of "
                             "cuda, rocm, xpu, mps, vulkan, cpu)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("devices", help="list which compute backends work on this machine")

    fetching = commands.add_parser("download", help="download the Stable Diffusion 1.5 weights")
    fetching.add_argument("--dest", default=WEIGHTS, help=f"folder to put them in (default {WEIGHTS})")
    fetching.add_argument("--source", default="stable-diffusion-v1-5/stable-diffusion-v1-5",
                          help="Hugging Face repository to fetch from")
    fetching.add_argument("--refresh", action="store_true",
                          help="check with Hugging Face even if the folder looks complete")

    tiling = commands.add_parser("tiles", help="crop and resize photos into square training tiles")
    tiling.add_argument("photos")
    tiling.add_argument("dest", nargs="?", help="folder for the tiles (default: tiles/<photo folder's name>)")
    tiling.add_argument("--size", type=int, default=512)
    tiling.add_argument("--crops", type=int, default=1,
                        help="tiles per photo: 1 = the centre square; more adds wide and close-up "
                             "crops, to train from few photos (try 6)")
    tiling.add_argument("--view", type=int, default=0, metavar="PX",
                        help="cut every tile from a square this many photo px wide, so they all "
                             "show the subject at one scale (use with --crops)")
    tiling.add_argument("--seed", type=int, default=42, help="picks where close-up crops fall")
    tiling.add_argument("--overwrite", action="store_true")

    teaching = commands.add_parser("train", help="train a LoRA on a folder of tiles")
    teaching.add_argument("tiles")
    teaching.add_argument("--word", help="trigger word, used as every tile's caption "
                                        "(default: the tiles folder's name)")
    teaching.add_argument("--out", help="output .safetensors (default: loras/<tiles folder's name>.safetensors)")
    teaching.add_argument("--base", default=WEIGHTS)
    teaching.add_argument("--size", type=int, default=512)
    teaching.add_argument("--rank", type=int, default=32)
    teaching.add_argument("--alpha", type=float, default=16)
    teaching.add_argument("--lr", type=float, default=1e-4, help="denoiser adapter learning rate")
    teaching.add_argument("--text-lora", action=argparse.BooleanOptionalAction, default=True,
                          help="also adapt the text encoder so the trigger word is learned (default on)")
    teaching.add_argument("--text-lr", type=float, default=5e-5)
    teaching.add_argument("--repeats", type=int, default=10, help="times each tile is seen per pass")
    teaching.add_argument("--epochs", type=int, default=10)
    teaching.add_argument("--batch", type=int, default=2)
    teaching.add_argument("--steps", type=int, default=0, help="fixed update count (overrides epochs)")
    teaching.add_argument("--every", type=int, default=0, help="save a snapshot every N updates")
    teaching.add_argument("--loss-scale", type=float, default=4096.0,
                          help="starting loss scale for fp16 gradients, adjusted as it trains (1 = off)")
    teaching.add_argument("--max-skips", type=int, default=20,
                          help="give up after this many unusable updates in a row")
    teaching.add_argument("--seed", type=int, default=42)
    on_off = argparse.BooleanOptionalAction
    teaching.add_argument("--progress-check", action=on_off, default=True,
                          help="score the same tiles with the same noise every 100 updates, and warn "
                               "if it gets worse (default on)")
    teaching.add_argument("--learning-check", action=on_off, default=True,
                          help="warn if gradients vanish or explode, or nothing changes (default on)")
    teaching.add_argument("--preview", action=on_off, default=False,
                          help="paint a test picture with every snapshot (default off)")
    teaching.add_argument("--overfit-check", action=on_off, default=False,
                          help="keep a tenth of the tiles out of training, to notice memorising (default off)")

    stills = commands.add_parser("sample", help="generate still test images")
    stills.add_argument("prompt")
    stills.add_argument("--lora")
    stills.add_argument("--lora-scale", type=float, default=1.0)
    stills.add_argument("--negative", default="blurry, cartoon, 3d render")
    stills.add_argument("--base", default=WEIGHTS)
    stills.add_argument("--count", type=int, default=2)
    stills.add_argument("--seed", type=int, default=1000)
    stills.add_argument("--steps", type=int, default=20)
    stills.add_argument("--guidance", type=float, default=7.0)
    stills.add_argument("--dest", default="samples")

    converting = commands.add_parser("convert-lora",
                                     help="rewrite an older LoRA file in this project's layout")
    converting.add_argument("src")
    converting.add_argument("dest")
    converting.add_argument("--alpha", type=float, required=True, help="the alpha it was trained with")
    converting.add_argument("--rank", type=int, help="read from the weights if omitted")

    rendering = commands.add_parser("render", help="render a gliding panorama from a scene file")
    rendering.add_argument("scene", help="scene .toml")
    rendering.add_argument("--frames", type=int, default=0, help="override run.frames")
    rendering.add_argument("--out", help="output folder (default: run.output, else renders/<scene name>)")
    movement = rendering.add_mutually_exclusive_group()
    movement.add_argument("--drift", type=float, nargs=2, metavar=("VX", "VY"),
                          help="constant camera velocity in px/frame (+x right, +y down)")
    movement.add_argument("--wander", action="store_true",
                          help="random journeys: speed up, cruise, slow, stop, set off another way "
                               "(the picture slides, never rotates)")
    rendering.add_argument("--speed", type=float, nargs=2, metavar=("MIN", "MAX"),
                           help="wander: range of top speeds in px/frame")
    rendering.add_argument("--cruise", type=float, nargs=2, metavar=("MIN", "MAX"),
                           help="wander: seconds at top speed in each direction")
    rendering.add_argument("--ramp", type=float, nargs=2, metavar=("MIN", "MAX"),
                           help="wander: seconds to speed up, and to slow down")
    rendering.add_argument("--pause", type=float, nargs=2, metavar=("MIN", "MAX"),
                           help="wander: seconds stopped between journeys")
    rendering.add_argument("--settle", action="store_true",
                           help="content stops changing once it is on screen; only arriving "
                                "areas form and evolve (morph.settle)")
    rendering.add_argument("--palette-lock", type=float, metavar="0-1",
                           help="how firmly colour is held to the palette each frame: 1 = steady, "
                                "0.1 = room to swing (feedback.palette_lock)")
    rendering.add_argument("--light-lock", type=float, metavar="0-1",
                           help="how firmly brightness and contrast are held to the palette: 1 = every "
                                "frame equally bright, 0.1 = dark stretches stay dark (feedback.light_lock)")
    rendering.add_argument("--band-even", type=float, metavar="0-1",
                           help="how firmly colour is evened out within a frame: 0 = not at all "
                                "(feedback.band_even)")
    continuation = rendering.add_mutually_exclusive_group()
    continuation.add_argument("--resume", action="store_true", help="continue an interrupted render")
    continuation.add_argument("--overwrite", action="store_true", help="discard existing frames")

    opts = parser.parse_args()
    if opts.command == "tiles" and not opts.dest:
        opts.dest = os.path.join("tiles", folder_name(opts.photos))
    if opts.command == "train":
        opts.word = opts.word or folder_name(opts.tiles)
        if not opts.out:
            opts.out = os.path.join("loras", folder_name(opts.tiles) + ".safetensors")
            if os.path.exists(opts.out):  # a name nobody typed must not replace an hour's training
                raise SystemExit(f"{opts.out} already exists; choose another name with --out")
        print(f"trigger word: {opts.word}; saving to {opts.out}")
    # loaded on demand so `--help` and `tiles` don't pay for importing torch
    if opts.command == "devices":
        from . import device
        return device.survey()
    if opts.command == "download":
        from . import fetch
        return fetch.execute(opts)
    if opts.command == "convert-lora":
        from . import lorafile
        return lorafile.convert(opts.src, opts.dest, opts.alpha, opts.rank)
    if opts.command == "tiles":
        from . import tiles as chosen
    elif opts.command == "train":
        from . import train as chosen
    elif opts.command == "sample":
        from . import sample as chosen
    else:
        from . import render as chosen
    chosen.execute(opts)


if __name__ == "__main__":
    cli()

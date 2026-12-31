# panorama-dream

Teach Stable Diffusion 1.5 a visual style from a handful of your own photos,
then film a camera gliding over an endless surface painted in that style.
New surface keeps forming at the edge the camera travels toward, and
everything already on screen slowly morphs, so the picture never repeats.

Everything runs on stock PyTorch, so it isn't tied to one kind of GPU. One
switch, `--device`, chooses the backend: NVIDIA (CUDA), AMD (ROCm), Intel
(XPU), Apple silicon (MPS), any GPU with a Vulkan driver (torchvulkan), or
just the CPU. By default it picks the best one available. It was developed on
an AMD BC-250 through Vulkan, a GPU that ROCm doesn't support (see
[bc250_mesa_pytorch_acceleration](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration)).

```
photos ──tiles──▶ 512px tiles ──train──▶ style LoRA ──render──▶ frames ──▶ MP4
                                              └──sample──▶ test stills
```

---

## Contents

1. [How it works](#how-it-works)
2. [Requirements](#requirements)
3. [Setup](#setup)
4. [Choosing a backend](#choosing-a-backend)
5. [Quick start](#quick-start)
6. [Commands](#commands)
7. [Scene files: every setting](#scene-files-every-setting)
8. [Camera motion](#camera-motion)
9. [Settled mode](#settled-mode)
10. [Colour stability](#colour-stability)
11. [Training notes](#training-notes)
12. [LoRA files](#lora-files)
13. [Performance](#performance)
14. [Planned improvements](#planned-improvements)
15. [Troubleshooting](#troubleshooting)
16. [Project layout](#project-layout)
17. [Licences](#licences)

---

## How it works

### The style (LoRA)

`train` fits small low-rank adapters (a LoRA) to SD 1.5's denoiser and text
encoder. It uses your tiles, with one made-up **trigger word** as every
caption (this README uses `mystyle`). The result is a ~70 MB file that adds
the style to the base model. You switch it on by loading the LoRA, and the
trigger word strengthens it further in a prompt.

### The panorama (render)

The working **surface** is a fixed-size window (512×512 by default) onto an
imaginary endless plane. Each frame:

1. **Camera moves.** The camera's velocity for this frame comes from the
   motion mode (constant drift, or wandering journeys).
2. **Slide.** The surface content moves the opposite way by whole pixels.
   Fractions of a pixel carry over to the next frame.
3. **Fill the frontier.** The uncovered sliver is seeded with soft noise,
   then inpainted under a soft gradient mask that reaches a set distance in
   from the leading edge(s). The new surface blends into the old, with no
   hard seam.
4. **Morph.** A light img2img pass re-imagines the whole surface so existing
   detail keeps evolving. The fill hands its result to this pass in latent
   form, so each frame makes only one trip through the VAE.
5. **Colour lock.** Each channel's average and contrast are restored to a
   reference palette, so colour can't drift through the feedback loop.
6. **Video frame.** The still-forming edges are left out, the window is
   offset by the camera's leftover sub-pixel position, and the result is
   scaled to 1920×1080.

When the render finishes, ffmpeg turns the frames into an H.264 MP4.

---

## Requirements

- **Python 3.11+.** `tomllib` is used for scene files. Tested on 3.14.
- **PyTorch** built for your backend: `setup.sh` installs it (see
  [Choosing a backend](#choosing-a-backend)). Tested with torch 2.16.
- **A GPU with about 8–10 GB of memory** for training. Rendering and stills
  need less, about 4–6 GB. On machines where GPU memory is shared with the
  system (the BC-250, Apple silicon, integrated graphics), stop other GPU users,
  such as a local LLM server, first. The CPU works too, but very slowly.
- **ffmpeg** with libx264, for the video step (e.g. `sudo apt install ffmpeg`
  or `brew install ffmpeg`). Without it, frames are still written, and the
  encode command is printed for you to run later.
- **Disk:** about 2 GB for the SD 1.5 weights, plus about 3 MB per rendered
  1080p frame.

---

## Setup

One script does everything: it creates a virtual environment, installs
PyTorch for your backend and the other requirements, checks the GPU works,
and downloads Stable Diffusion 1.5 (~2 GB) into `models/sd15`.

```bash
git clone https://github.com/JesseCake/panorama_dream.git panorama-dream
cd panorama-dream
./setup.sh
```

It detects the backend in this order. NVIDIA (`nvidia-smi`), ROCm
(`rocminfo`), Intel (`xpu-smi`), Apple silicon, a Vulkan GPU
(`vulkaninfo`), otherwise the CPU. To choose yourself, e.g. for an AMD card
that ROCm doesn't support:

```bash
./setup.sh --backend vulkan
```

| Option | Meaning |
|---|---|
| `--backend NAME` | `auto` (default), `cuda`, `rocm`, `xpu`, `mps`, `vulkan` or `cpu` |
| `--venv DIR` | virtual environment to create or reuse (default `.venv` in the project) |
| `--python CMD` | Python 3.11+ to build it with (default `python3`) |
| `--torch-index URL` | install PyTorch from a different package index, e.g. another CUDA or ROCm version |
| `--no-models` | skip the SD 1.5 download |

Before downloading, it shows the SD 1.5 licence notice (CreativeML OpenRAIL-M;
see [Licences](#licences)). The script is safe to re-run. It reuses the environment, and the download only
fetches what's missing, so an interrupted download resumes where it stopped.
The script was tested on the Vulkan backend (AMD BC-250). For Vulkan, set up
the driver side first using
[bc250_mesa_pytorch_acceleration](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration).

When it finishes, it prints how to run panorama-dream. This README uses the
shortcut:

```bash
alias pd="$PWD/.venv/bin/python -m panorama_dream"
```

It needs Linux or macOS, Python 3.11+ with `venv` (on Debian/Ubuntu, the
`python3-venv` package), and the GPU driver for your backend already
installed. To set things up by hand instead, see
[Manual setup](#manual-setup).

---

## Choosing a backend

Every command takes `--device`, given **before** the command name:

```bash
pd --device rocm render scenes/mine.toml
```

> **Testing status:** panorama-dream has only been tested on the **Vulkan**
> backend (AMD BC-250, set up following
> [bc250_mesa_pytorch_acceleration](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration)) and on the **CPU**.
> The `cuda`, `rocm`, `xpu` and `mps` backends are written to PyTorch's
> standard device interfaces and *should* work, but **they have not been
> tested**. Expect possible rough edges there, and please report what you find.

| `--device` | Hardware | PyTorch build | Precision | Tested |
|---|---|---|---|---|
| `auto` (default) | the first of the rows below that works here | | | |
| `cuda` | NVIDIA | CUDA | fp16 | **no** |
| `rocm` | AMD GPUs that ROCm supports | ROCm | fp16 | **no** |
| `xpu` | Intel Arc / Data Center GPUs | XPU | fp16 | **no** |
| `mps` | Apple silicon Macs | standard macOS | fp16 | **no** |
| `vulkan` | any GPU with a Vulkan 1.3 driver, e.g. the AMD BC-250 and other cards ROCm doesn't support; set up with [bc250_mesa_pytorch_acceleration](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration) | CPU build + torchvulkan | fp16 | yes (AMD BC-250) |
| `cpu` | anything | CPU | fp32 (very slow) | yes |

Check which backends work on a machine, and which one `auto` would pick:

```bash
pd devices
```

The rest of the code never looks at the backend. Random numbers always come
from the CPU, so a seed gives the same starting noise everywhere. GPUs still
differ in the last digits of their maths, so renders on different hardware
match closely but not bit for bit.

`setup.sh` installs the right PyTorch build for you. The sections below explain
each backend: what it needs, the install commands `setup.sh` runs, and how to
check it by hand. Version
numbers in index URLs change over time. If one below no longer exists, take
the current one from the selector at
[pytorch.org/get-started](https://pytorch.org/get-started/locally/).

### NVIDIA (`cuda`)

*Untested with panorama-dream.*

Install the NVIDIA driver first. `nvidia-smi` should list your card.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the cuXXX your driver supports
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### AMD with ROCm (`rocm`)

*Untested with panorama-dream.*

For Radeon and Instinct cards on ROCm's support list, on Linux. Install ROCm
first. `rocminfo` should list your GPU.

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4   # match your installed ROCm
python -c "import torch; print(torch.version.hip, torch.cuda.is_available())"
```

ROCm builds of PyTorch use the name `cuda` for the GPU internally. That's
expected, and `--device rocm` handles it. Some consumer cards that aren't on
the official list work with `HSA_OVERRIDE_GFX_VERSION` set to a nearby
supported architecture. If ROCm doesn't support your AMD GPU at all, use the
Vulkan backend below.

### Intel (`xpu`)

*Untested with panorama-dream.*

Install Intel's GPU driver first (on Linux, Intel's client GPU packages).

```bash
pip install torch --index-url https://download.pytorch.org/whl/xpu
python -c "import torch; print(torch.xpu.is_available())"
```

### Apple silicon (`mps`)

*Untested with panorama-dream.*

Use the standard macOS build:

```bash
pip install torch
python -c "import torch; print(torch.backends.mps.is_available())"
```

If a step fails with an operator "not implemented for MPS", set
`PYTORCH_ENABLE_MPS_FALLBACK=1` so that operator alone runs on the CPU.

### Vulkan (`vulkan`): AMD BC-250 and other GPUs without ROCm

*Tested on the AMD BC-250.* **Setup guide:
[https://github.com/JesseCake/bc250_mesa_pytorch_acceleration](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration)**

This uses stock PyTorch's CPU build plus
[torchvulkan](https://github.com/zainsharief/torchvulkan), which adds a
`vulkan` device that runs on Mesa's RADV driver. No ROCm, no PyTorch fork, and
no custom build are needed.
**[bc250_mesa_pytorch_acceleration](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration)**
has the full setup guide, a venv script, test scripts and measured results for
the BC-250. Follow it first. In short:

1. **Driver.** Mesa 25.3 or newer with RADV (26.0.3 tested). torchvulkan
   needs Vulkan 1.3. `vulkaninfo --summary` should list your GPU, e.g.
   `AMD BC-250 (RADV GFX1013)`.
2. **PyTorch and torchvulkan, as a matched pair.** Use the CPU build of
   torch, which avoids downloading several GB of CUDA libraries:

   ```bash
   pip install "torch>=2.16,<2.17" --index-url https://download.pytorch.org/whl/cpu
   pip install torchvulkan==0.3.3      # for torch 2.15 use torchvulkan==0.3.2
   ```

3. **Driver selection.** The Vulkan loader must use RADV, never llvmpipe
   (Mesa's CPU renderer, which also advertises Vulkan). panorama-dream sets
   `VK_DRIVER_FILES` to RADV's manifest automatically if you haven't set it.
   It looks for `/usr/share/vulkan/icd.d/radeon_icd.json`, or
   `radeon_icd.x86_64.json` on some distros. On other hardware, or if yours
   lives elsewhere, set it yourself:

   ```bash
   ls /usr/share/vulkan/icd.d/
   export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/<your driver>.json
   ```

4. **Check.** Run `pd devices`. To prove no operation quietly falls back to
   the CPU, run anything with `TORCHVULKAN_STRICT=1` set. Any fallback then
   becomes an error.

BC-250 notes: full GPU clocks need a userspace governor (see the guide). The
first run of anything is slow while RADV compiles shaders, which are then
cached on disk. `torch.compile` isn't supported by torchvulkan's default
backend, and nothing here uses it.

### CPU only (`cpu`)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

This works everywhere, in fp32. Stills and short tests are feasible. Training
and long renders take many hours.

### Manual setup

Everything `setup.sh` does, step by step:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch ...                 # the line for your backend, from above
# pip install torchvulkan==0.3.3      # Vulkan backend only
pip install -r requirements.txt
python -m panorama_dream devices      # check the backend
python -m panorama_dream download     # SD 1.5 into models/sd15
```

---

## Quick start

From a folder of photos to a finished video. `mystyle` stands for your own
made-up trigger word: use the same one throughout.

**1. Put your photos in a folder.** 30–40 varied shots is ideal, but about ten
large ones can be enough (see step 2). Leave out anything you don't want
learned.

```bash
mkdir -p photos/mystyle      # then copy your pictures into it
```

**2. Cut them into square training tiles.**

```bash
pd tiles photos/mystyle tiles/mystyle              # one centre square per photo
pd tiles photos/mystyle tiles/mystyle --crops 6    # or: few but large photos
```

`--crops 6` gets more training out of fewer photos, but most of the extra tiles
are much closer shots, so the style leans toward close-up detail. See
[Few photos: `--crops`](#few-photos---crops). Look through `tiles/mystyle`
afterwards and delete any tile that caught something unwanted.

**3. Train on the tiles.** This takes about 30 minutes for 1800 updates on a
BC-250 with the [faster torchvulkan](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration),
and about an hour with the standard one.

```bash
pd train tiles/mystyle --word mystyle --out loras/mystyle.safetensors --steps 1800 --every 300
```

**4. Check it with a few stills.** Look at the snapshots too: an earlier one can
be better if the last copies your photos too closely. If images turn to noise
or flat colour, training broke, whatever the loss says.

```bash
pd sample "mystyle, weathered stone surface" --lora loras/mystyle.safetensors
pd sample "mystyle, weathered stone surface" --lora loras/mystyle-00900.safetensors
```

**5. Describe the video in a scene file.**

```bash
cp scenes/example.toml scenes/mystyle.toml
```

Edit these lines in `scenes/mystyle.toml`:

```toml
[model]
lora = "loras/mystyle.safetensors"

[prompt]
text = "mystyle, weathered stone surface, moss, soft overcast light, detailed"

[feedback]
palette = "tiles/mystyle"   # hold the colours to all your tiles together
```

With `palette` set to the tiles, the video keeps the overall colour and contrast
of your photos. The default, `"first"`, keeps whatever the opening frame happened
to come out as, which can be too dark or too pale.

**6. Try one second, then render the whole thing.** `--drift 3 0` is a steady pan
to the right.

```bash
pd render scenes/mystyle.toml --drift 3 0 --frames 24 --out renders/mystyle-test
pd render scenes/mystyle.toml --drift 3 0 --frames 384     # 16 s at 24 fps
```

The video ends up at `renders/mystyle/mystyle.mp4`. A BC-250 takes about 7.5
seconds a frame, or 3 minutes per second of video. For a camera that wanders
instead, use `--wander` in place of `--drift 3 0`.

**7. Trim the start (optional).** With `palette` set to the tiles, the first second
can shift in colour as it settles from the opening frame. This cuts it off:

```bash
ffmpeg -ss 1 -i renders/mystyle/mystyle.mp4 -c:v libx264 -crf 18 -pix_fmt yuv420p mystyle.mp4
```

---

## Commands

Global option, given before the command: `--device
{auto,cuda,rocm,xpu,mps,vulkan,cpu}` (default `auto`). See
[Choosing a backend](#choosing-a-backend).

### `devices`: which backends work here

```
pd devices
```

Lists each backend with whether it's usable on this machine, the GPU name or
torchvulkan version for those that are, and what's missing for those that
aren't. The last line shows what `--device auto` would choose.

### `download`: Stable Diffusion 1.5 weights

```
pd download [--dest models/sd15] [--source REPO] [--refresh]
```

Fetches SD 1.5 (fp16 weights, configs, tokenizer; about 2 GB) from Hugging
Face into `--dest`, then checks every needed file is present. `setup.sh` runs
it for you. Run it yourself to resume an interrupted download or to put the
weights somewhere else. If the folder is already complete, it does nothing,
unless you pass `--refresh` to check with Hugging Face anyway. It doesn't need
torch.

### `tiles`: photos to training tiles

```
pd tiles PHOTOS DEST [--size 512] [--crops 1] [--seed 42] [--overwrite]
```

Crops the largest centred square from each photo (respecting EXIF rotation)
and resizes it to `--size`. Tiles are numbered `0001.png`, `0002.png`, …
with no gaps, even if a photo can't be read. It warns about photos smaller
than the tile size, since enlarged tiles come out soft. It refuses to write
into a folder that already has tiles unless you pass `--overwrite`, which
removes the numbered tiles there first.

#### Few photos: `--crops`

By default each photo gives one tile, its centre square. `--crops N` cuts N tiles
from each photo instead:

- **two wide ones**, the largest squares from either end of the photo, so nothing
  at the ends is lost (one centred square if the photo is nearly square);
- **the rest close-ups**, half that size, taken from each quarter of the photo in
  turn. `--seed` changes where they fall.

**Why use it:** a handful of photos is too little to train on, and most of a large
photo's detail is thrown away when it's shrunk to one 512px tile. With
`--crops 6`, nine photos become 54 tiles, and the LoRA sees the subject at two
scales.

**The trade-off:** most of the tiles are now much closer shots. The LoRA learns
texture and small motifs well, but sees less of how the whole subject fits
together, so its pictures tend to be close-ups too. That suits an endless surface,
and suits a subject with a clear overall shape less. The tiles also still come
from the same few photos, with the same light and angles, so they add less
variety than new photos would. If you can take more photos, do that first.

It needs large photos: close-ups are half the short side, so that should be at
least 1024px. It warns if any had to be enlarged.

### `train`: train a style LoRA

```
pd train TILES --word WORD --out FILE.safetensors [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--word` | (required) | trigger word, used as every tile's caption |
| `--out` | (required) | output LoRA file |
| `--every N` | 0 | also save a snapshot every N updates (`FILE-00400.safetensors`, …) |
| `--epochs` | 10 | passes over the data |
| `--repeats` | 10 | times each tile is seen per pass |
| `--batch` | 2 | tiles per update |
| `--steps N` | 0 | fixed number of updates (overrides epochs) |
| `--rank` / `--alpha` | 32 / 16 | LoRA size and scaling |
| `--lr` | 1e-4 | denoiser adapter learning rate |
| `--text-lora` / `--no-text-lora` | on | also adapt the text encoder, so the trigger word itself is learned |
| `--text-lr` | 5e-5 | text-encoder adapter learning rate |
| `--loss-scale` | 4096 | starting loss scale, adjusted as it trains; 1 turns it off (always off on the CPU, which trains in fp32) |
| `--max-skips` | 20 | give up after this many unusable updates in a row |
| `--size` | 512 | training resolution |
| `--seed` | 42 | random seed |
| `--base` | `models/sd15` | SD 1.5 weights |

Total updates = tiles × repeats × epochs ÷ batch. For example, 40 tiles with
the defaults give 2000 updates.

The log reports progress every 20 updates. Each save prints
`SAVED OK <n>/<total>`. If the weights ever contain NaN or inf, it prints
`SAVE REFUSED` and stops, rather than writing a broken file.

### `sample`: still test images

```
pd sample "PROMPT" [--lora FILE] [--lora-scale 1.0] [--count 2] [--seed 1000]
          [--steps 20] [--guidance 7.0] [--negative "..."] [--dest samples]
```

Writes `samples/<lora name or base>-<seed>.png`, one per seed. Compare the
same seeds with and without `--lora`, and with and without the trigger word,
to judge a LoRA.

### `render`: the panorama

```
pd render SCENE.toml [--frames N] [--out DIR] [--drift VX VY | --wander]
          [--speed MIN MAX] [--cruise MIN MAX] [--ramp MIN MAX] [--pause MIN MAX]
          [--settle] [--resume | --overwrite]
```

| Option | Meaning |
|---|---|
| `--frames N` | override `run.frames` from the scene |
| `--out DIR` | output folder (default: the scene's `run.output`, else `renders/<scene name>`) |
| `--drift VX VY` | constant camera velocity in px/frame (+x right, +y down) |
| `--wander` | random journeys (see [Camera motion](#camera-motion)) |
| `--speed MIN MAX` | wander: range of top speeds in px/frame |
| `--cruise MIN MAX` | wander: seconds at top speed in each direction |
| `--ramp MIN MAX` | wander: seconds to speed up, and to slow down |
| `--pause MIN MAX` | wander: seconds stopped between journeys |
| `--resume` | continue an interrupted render from its last frame |
| `--overwrite` | delete existing frames and start again |
| `--settle` | nothing changes once it's in view; new surface is painted out of sight (see [Settled mode](#settled-mode)) |

Output folder:

```
renders/<scene>/
  canvas/00000.png …   the raw working surface, one per frame (used by --resume)
  view/00000.png …     the 1920×1080 video frames
  <scene>.mp4          the encoded video
```

Each frame prints the camera velocity, seconds per frame and time left. A
frame that comes out blank prints a warning and is made again. After four blank
tries in a row the render stops, and `--resume` continues from the last good
frame. (Settled mode doesn't have this check.)

### `convert-lora`: update an older LoRA file

```
pd convert-lora OLD.safetensors NEW.safetensors --alpha 16 [--rank 32]
```

Rewrites a LoRA from another trainer, or one with mixed key naming, in this
project's format, with names unified and strength baked in. See
[LoRA files](#lora-files). The source file is never modified.

---

## Scene files: every setting

A scene is a TOML file holding all render settings. **Every setting is
optional.** Anything left out uses its default. Unknown sections or settings
are rejected, so a typo can't go unnoticed. Paths may start with `~`.

Two examples are included. `scenes/example.toml` has every setting written
out, with a steady drift. `scenes/example_wander.toml` sets only what differs
for a wandering camera.

The tables below give each setting's default, what it does, and how changing
it shows up in the video.

### `[model]`: which weights to use

| Setting | Default | Description |
|---|---|---|
| `base` | `"models/sd15"` | Folder holding the Stable Diffusion 1.5 weights in diffusers layout (see [Setup](#setup)). |
| `lora` | `""` | Path to your trained style LoRA. Empty means the plain base model. |
| `lora_scale` | `1.0` | How strongly the LoRA is applied. 1.0 is the strength it was trained at. Try 0.6–0.8 to soften the style, or up to ~1.2 to push it. Much higher tends to wash images out. |

### `[prompt]`: what to paint

| Setting | Default | Description |
|---|---|---|
| `text` | `""` | The prompt. Start with your LoRA's trigger word, then describe the look: subject, materials, lighting, mood. It's used for every frame. |
| `negative` | `""` | Things to steer away from, e.g. `"blurry, text, watermark, cartoon"`. |
| `guidance` | `7.0` | How literally SD follows the prompt (classifier-free guidance). 5–6 is looser and more varied; 8–10 is stricter, with more contrast. Very high values look harsh. |

### `[canvas]`: the working surface

| Setting | Default | Description |
|---|---|---|
| `width` | `512` | Width of the surface SD paints, in px. Use multiples of 8. SD 1.5 is trained at 512. |
| `height` | `512` | Height of the surface, in px. A wider surface (e.g. 768×432) suits 16:9 video better, since less is cropped and it's enlarged less. It costs roughly proportionally more time per frame. |

### `[camera]`: how the view moves

| Setting | Default | Description |
|---|---|---|
| `mode` | `"drift"` | `"drift"` for constant velocity, or `"wander"` for random journeys with stops. The picture never rotates in either mode. |
| `drift_x` | `-3.0` | *drift:* horizontal speed in px per frame. Positive moves the camera right (new surface appears on the right); negative moves it left. Fractions are fine. |
| `drift_y` | `-1.0` | *drift:* vertical speed in px per frame. Positive moves the camera down; negative moves it up. |
| `speed` | `[1.5, 4.0]` | *wander:* range each journey's top speed is picked from, in px per frame. At 512px and 24 fps, 3 px/frame crosses the frame in about 7 seconds. |
| `ramp` | `[1.0, 2.0]` | *wander:* seconds taken to speed up at the start of a journey and to slow down at its end, picked from this range each time. Longer is gentler. |
| `cruise` | `[4.0, 10.0]` | *wander:* seconds at top speed in each direction. With the default `ramp`, a whole journey lasts about 6–14 s. Raise it for long sweeps; lower it for restless, darting motion. |
| `pause` | `[0.5, 1.5]` | *wander:* seconds standing still between journeys. The surface keeps morphing while paused. |
| `direction_change` | `[60, 180]` | *wander:* degrees between one journey's direction and the next, swung left or right at random. 180 means straight back. Small values give gentle curves; large values give zig-zags. |

### `[growth]`: filling in the frontier

When the camera moves, a sliver of new surface is uncovered on the leading
side and painted in by inpainting under a soft mask. With `morph.settle`,
new surface is instead painted in blocks out of view (see
[Settled mode](#settled-mode)), using `strength`, `steps` and the last three
settings below. `reach_x`/`reach_y` aren't used then.

| Setting | Default | Description |
|---|---|---|
| `reach_x` | `64` | How far (px) the soft fill mask reaches in from a left or right leading edge. Larger gives new surface more room to blend in and settle, but more of the edge must be trimmed from the video. |
| `reach_y` | `16` | Same for a top or bottom leading edge. For wandering cameras, set it equal to `reach_x` (e.g. both 48), since any edge can lead. |
| `strength` | `0.85` | How freely the frontier is invented. Lower makes new surface follow the noisy seed more closely; 1.0 invents it completely. |
| `steps` | `20` | Diffusion steps for the fill. More steps add a little detail but take proportionally longer. |
| `ahead` | `192` | *settle:* px of ready-made surface kept beyond every edge of the view. It's the space new blocks are painted in, out of sight. Larger means fewer, bigger blocks, but a larger working buffer (view + 2 × ahead each way). |
| `renew_at` | `48` | *settle:* when the ready-made surface on any side has shrunk to this many px, everything unpainted is painted. Each block is then about `ahead − renew_at` px deep. Raise it for very fast cameras, so a block is always ready in time. |
| `refine` | `1` | *settle:* light tidying passes over each new block (at `morph.strength`) before it's seen. 0 for the raw first pass; 2 or more for smoother, more resolved blocks. |

### `[morph]`: keeping the surface alive

Every frame, the whole surface is lightly re-imagined so existing detail
slowly evolves. Turn on `settle` to have things stay exactly as they are once
they come into view (see [Settled mode](#settled-mode)).

| Setting | Default | Description |
|---|---|---|
| `strength` | `0.30` | **The main "feel" control.** The fraction of each frame re-imagined. 0.15–0.25 is calm: detail persists and drifts slowly. 0.3 is gently dreamlike. 0.4 and above is restless: shapes melt and reform quickly. |
| `steps` | `20` | Diffusion steps for the morph. Only `strength × steps` are actually run per frame (6 at the defaults). |
| `settle` | `false` | `false`: everything on screen keeps morphing. `true`: nothing changes once it's in view. New surface is painted in blocks just out of sight, arrives finished, and then only slides. Frames between blocks need no diffusion, so settled renders are many times faster. `--settle` turns it on from the command line. See [Settled mode](#settled-mode). |

### `[feedback]`: the loop between frames

| Setting | Default | Description |
|---|---|---|
| `blur` | `0.4` | Px of softening applied before each frame is re-imagined. Feedback loops tend to harden small artefacts into lines and stripes, and a touch of blur stops that. 0.4–0.9 is the useful range; above that, the picture loses crispness. 0 turns it off. |
| `fill_noise` | `25.0` | Spread of the noise that seeds newly uncovered pixels around the surface's average colour. Higher gives the fill more texture to start from; lower gives it a flatter, calmer start. |
| `palette` | `"first"` | The colour reference every frame is locked to. `"first"` uses the opening frame, so colours stay as they first appeared. A folder of images (e.g. `"tiles/mystyle"`) locks to your training photos' colours instead. See [Colour stability](#colour-stability). |
| `palette_lock` | `1.0` | How fully the palette is restored each frame. 1.0 holds colour rock-steady, and is recommended. 0.5 lets colour wander a little. 0 turns the lock off, and renders will drift (typically toward pink/magenta). |
| `band_rows` | `64` | Height in px of the horizontal bands used for local colour evening. |
| `band_even` | `0.25` | How strongly each band's colour is pulled toward the frame's overall colour each frame. This stops a cast forming in one region, e.g. near a leading edge. 0 turns it off. |
| `ground` | `[128, 128, 128]` | RGB colour of the plain image the very first frame is dreamt up from. It nudges the opening frame's overall tone and, with `palette = "first"`, the colours of the whole render. |

### `[video]`: the output

| Setting | Default | Description |
|---|---|---|
| `width` | `1920` | Video width in px. |
| `height` | `1080` | Video height in px. The surface is cropped to this aspect ratio, then scaled up. |
| `fps` | `24` | Frames per second. A render of N frames lasts N ÷ fps seconds. |
| `margin` | `16` | Extra px left out of the video beyond the fill reach, so no still-forming surface is ever visible. |
| `crf` | `18` | H.264 quality: lower is better quality and a bigger file. 18 is visually lossless; 23 is ffmpeg's default. |

### `[run]`

| Setting | Default | Description |
|---|---|---|
| `frames` | `240` | Number of frames to render (240 = 10 s at 24 fps). `--frames` overrides it. |
| `output` | `""` | Folder for this scene's frames and video. Empty means `renders/<scene name>` inside the project. Useful for keeping a project's renders elsewhere, e.g. `"~/my-renders/forest"`. `--out` overrides it. |
| `seed` | `1000` | Fixes every random choice: the opening frame, each frame's diffusion noise and the wander path. Same scene plus same seed gives the same render. Change it for a different take. |

---

## Camera motion

**The picture never rotates.** It always stays the same way up and only
slides.

### drift

Constant velocity: `mode = "drift"` with `drift_x` / `drift_y`, or
`--drift VX VY` on the command line. Fractional speeds like `1.5` are fine.

### wander

The camera makes a series of journeys:

1. **Speed up** smoothly in a random direction to a random top speed.
2. **Cruise** for a while.
3. **Slow** smoothly to a stop.
4. **Pause.** The surface keeps morphing in place.
5. **Set off** in a new direction, swung `direction_change` degrees left or
   right of the last, and repeat.

Speed-ups and slow-downs follow a cosine curve. Acceleration starts and ends
at zero, so there are no jolts. Direction only changes while stopped, so the
path never has sharp corners.

The timings (`ramp`, `cruise`, `pause`) are in **seconds**. They're turned
into frames at the video's `fps`, so a journey lasts just as long at 24 fps as
at 60 fps. Try different timings without editing the scene:

```bash
pd render scenes/mine.toml --wander --cruise 6 15 --pause 1 3
```

While the camera is at rest, nothing new is uncovered, so the frontier fill
is skipped and those frames render about 3× faster.

### Smooth sub-pixel motion

The working surface only moves by whole pixels, because resampling it every
frame would blur the feedback loop. On its own, that would make slow motion
step in visible jumps, since one surface pixel is about 4–5 pixels at 1080p.
To avoid this, the video window is offset by the camera's leftover fraction
of a pixel inside the single resample to 1080p. The motion in the video stays
continuous right down to a standstill, with no extra blur.

The framing is fixed for the whole render. In drift mode, the edges the
camera travels toward are left out of the video. In wander mode, all four
are. So the frame never jumps when direction changes.

---

## Settled mode

With `morph.settle = true` (or `--settle`), whatever comes into view stays
exactly as it is and only slides with the camera. Only new surface is ever
created, and it's created out of sight:

1. The working buffer is the view plus a margin of ready-made surface on
   every side (`growth.ahead`, 192 px by default).
2. As the camera moves, the buffer slides, and the far edge of the margin on
   the side it's heading towards becomes unpainted.
3. When the ready-made surface on that side has shrunk to `growth.renew_at`
   px, the unpainted area is painted in one go. Each 512 px window takes most
   of its area from existing surface as context, so SD can compose whole
   objects rather than extend the edge beside it.
   - **rough pass:** inpainting at `growth.strength`, blending a little way
     into hidden existing surface so there's no seam;
   - **tidy passes:** `growth.refine` light passes at `morph.strength`.

   The colour shift those passes cause is measured on the untouched context
   and undone, so new blocks match what's already there.
4. Visible pixels are never touched. A test over 240 frames of wandering
   found zero change to any pixel once it was in view.

With the camera at 3 px/frame, a block is painted roughly every 50 frames,
and the frames in between are just a slide. In testing, a 10-second wander
rendered in about 5 minutes, against about 35 minutes for the morphing mode.
Nothing in view is ever still forming, so the video uses the whole view
without leaving out any edges. Less enlargement means a slightly sharper
picture.

Why not just stop morphing? Growing new surface a few pixels per frame and
freezing it straight away turns into stripes: SD can't compose an object in a
3 px sliver, so it continues the edge beside it. Painting whole blocks avoids
that.

---

## Colour stability

Colour is held steady automatically. With the defaults there's nothing to
set by hand.

**Why it's needed:** every trip through SD's VAE (pixels to latent and back)
shifts colour slightly toward magenta and darker. In a feedback loop that
compounds. Measured on a test frame, 120 round trips with no diffusion at all
turn neutral grey strongly magenta, and fp32 makes no difference. Left
alone, renders turn pink within a few seconds of video.

**What the renderer does:**

1. **One VAE trip per frame.** The frontier fill passes its result to the
   morph pass in latent form, halving the drift at its source.
2. **Colour lock (`palette`, `palette_lock`).** After each frame, every
   channel's average and contrast are restored to the reference palette.
   Content isn't touched, only the overall balance, so the drift has nothing
   to build on. In testing, the overall colour balance stayed identical to
   the opening frame across a whole render.
3. **Band evening (`band_even`).** Each horizontal band is evened toward
   the frame's overall colour, so casts can't form in one region either.

There's no need to fight colour drift in the prompt, e.g. by putting
`pink, magenta` in the negative prompt.

---

## Training notes

- **Captions:** every tile gets the same caption, the trigger word, so the
  LoRA learns "this word means this look". Some of the style shows even
  without the word; that's normal for single-word captions. Pick a made-up
  word SD doesn't already know.
- **Data:** 30–40 varied photos of the subject or texture works well. With far
  fewer, see [`--crops`](#few-photos---crops). Crop
  out anything you don't want learned. Photos at least 512px on the short
  side give sharp tiles.
- **Precision:** on GPUs the frozen denoiser weights are fp16 to save memory
  (fp32 on the CPU). The frozen text encoder is always fp32, since fp16 there
  overflowed in testing, and all trainable adapter weights are fp32.
- **Loss scaling:** gradients are often too small for fp16, which rounds them
  coarsely or to zero. The loss is multiplied by a scale before the backward
  pass and the gradients divided by it in fp32. The scale halves when an update
  overflows and doubles after 500 updates without one.
- **Safety net:** an update whose loss or gradient isn't finite is discarded
  rather than applied, so one numerical hiccup can't poison every weight.
  Every save is checked before it's written.
- **Snapshots:** with `--every`, earlier snapshots let you pick a less
  "baked" LoRA if the final one overfits. Try them with `sample`.

---

## LoRA files

Files from `train` are **strength-baked**: the LoRA's scale (alpha ÷ rank,
0.5 by default) is multiplied into its weights before saving. They then
apply at their trained strength at `lora_scale = 1.0` in any loader.
Loaders that can't find alpha in a file assume alpha = rank, which would
double the effect and wash images out.

Keys use PEFT naming (`lora_A` / `lora_B`) behind `unet.` /
`text_encoder.` prefixes, the layout diffusers' `load_lora_weights` reads.
The header records the trigger word, rank, alpha, number of updates and base
model.

When a LoRA loads, the tool checks that **every layer in the file actually
landed** in the model, and stops with an error if any didn't. Files that mix
naming styles otherwise load with some layers silently missing. A file
without the strength-baked marker gets a warning. Fix it once with
`convert-lora`.

---

## Performance

Measured on an AMD BC-250 through the Vulkan backend (Mesa 26.0.3 RADV, torch 2.16 + torchvulkan 0.3.3,
about 10.7 GB usable GPU memory):

| Task | Speed | Peak memory |
|---|---|---|
| Training, denoiser + text-encoder LoRA, 512px, batch 2 | 1.9 s/update (≈ 1 hour for 1800–2000 updates) | 7.6 GB |
| Still image, 512px, 20 steps | ≈ 8 s | — |
| Render frame, camera moving (fill + morph) | ≈ 9.7 s | — |
| Render frame, camera at rest (morph only) | ≈ 3.3 s | — |
| Settled mode (`--settle`): frame between blocks / one block (4 windows) | ≈ 0.7 s / ≈ 40 s; 10 s of wander ≈ 5 min | — |
| Still image on the CPU backend instead (fp32, the BC-250's own 6-core CPU), 512px | ≈ 8–10 s per diffusion step, ≈ 3 min for 20 steps | — |

The first run of anything is slower while RADV compiles shaders. They're
cached on disk afterwards. Recent desktop NVIDIA or ROCm GPUs should be many
times faster. The BC-250 is
slower but very usable for overnight work. The other backends haven't been
tested with this project, so no speeds are given for them.

---

## Planned improvements

### Between morphing and settled

The two render modes are opposites. Morphing mode is plainly a dream:
everything on screen keeps melting and reforming. Settled mode moves like a
real camera over real objects that happen to be impossible, which can feel
uncanny. Three ways to blend them are planned:

1. **Gentle breathing.** Settled block painting, plus a very light morph of
   the visible view (strength around 0.08–0.12 instead of 0.30). Things stay
   recognisably themselves but shimmer and shift subtly. Every frame needs
   diffusion again, so frames take roughly 4–5 s instead of 0.7 s on a BC-250.
2. **Slow drift into dream.** Content arrives settled and crisp, then begins
   to morph the longer it stays on screen. The strength grows with each
   pixel's time in view, so the trailing side melts as it leaves.
3. **Occasional ripples.** Fully settled, but every few seconds a soft morph
   sweeps across the view and then settles again.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `--device X is not available: ...` | That backend's PyTorch build or driver is missing. The message says what to check. Run `pd devices`, and see [Choosing a backend](#choosing-a-backend). |
| `auto` picked `cpu` though there's a GPU | The installed PyTorch build doesn't match the GPU (e.g. the CPU build on an NVIDIA machine, or torchvulkan not installed). Reinstall torch for your backend. |
| `Failed to initialize Vulkan with error code -9` | Wrong Vulkan driver file. Check `ls /usr/share/vulkan/icd.d/` and set `VK_DRIVER_FILES` to your GPU's driver manifest. |
| Vulkan: `VK_ERROR_DEVICE_LOST`, and the kernel log shows `ring gfx timeout` | A GPU job ran past the driver's watchdog and the GPU was reset. It recovers by itself. It was seen once on a BC-250, at the end of a long render, and the rerun was fine. Continue an interrupted render with `--resume`. If it keeps happening, check GPU temperatures and clocks. |
| Out of memory, or very slow, from the start | Another process holds GPU memory (e.g. a local LLM server). Stop it first. On shared-memory systems, close other heavy programs. |
| MPS: operator "not implemented" | Set `PYTORCH_ENABLE_MPS_FALLBACK=1`. |
| Images washed out, flat grey with streaks | The LoRA is applied at double strength: an older file without strength baked in. Run `convert-lora`, or set `lora_scale = 0.5`. |
| `only N of M ... LoRA layers loaded` | The file's key names don't match what diffusers expects. Run `convert-lora`. |
| Renders turn pink or purple | The colour lock is off or weakened. Set `palette_lock = 1.0`. |
| Lines or stripes harden over time | Raise `feedback.blur` a little (0.6–0.9). |
| Surface barely changes | Raise `morph.strength`. If it changes too much, lower it. |
| `SAVE REFUSED` / `GIVING UP` during training | The weights hit NaN or inf. Lower `--lr` / `--text-lr`, and check the tiles aren't corrupt. |
| Frame warns it looks empty | The feedback loop collapsed. Raise `morph.strength` slightly or change the seed. |
| `torch.compile` errors | Its default inductor backend doesn't support torchvulkan. Nothing here uses it; with your own code use `backend="aot_eager"` (it runs, but gives no speed-up). |

---

## Project layout

```
panorama-dream/
  panorama_dream/
    __main__.py   command line
    device.py     backend selection (cuda/rocm/xpu/mps/vulkan/cpu), random sources
    models.py     building SD 1.5 pipelines, loading and merging LoRAs
    lorafile.py   reading, writing and converting LoRA files
    fetch.py      downloading SD 1.5
    tiles.py      photos -> training tiles
    train.py      LoRA training
    sample.py     still test images
    motion.py     camera motion (drift, wander)
    lookahead.py  settled mode: painting new surface in blocks out of view
    render.py     the panorama renderer
  scenes/
    example.toml          every setting written out, steady drift
    example_wander.toml   wandering camera
  models/sd15/    SD 1.5 weights (downloaded by setup.sh; not in the repository)
  loras/          your trained LoRAs
  renders/        render output
  setup.sh        one-step setup: venv, PyTorch for your backend, SD 1.5
  requirements.txt
  LICENSE
```

---

## Licences

- **This project's code:** MIT (see [LICENSE](LICENSE)).
- **Stable Diffusion 1.5 weights:** not part of this repository. `setup.sh`
  and `download` fetch them from Hugging Face under the
  [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
  licence. Downloading them means accepting it. Commercial use is allowed, but
  its use restrictions (Attachment A: no unlawful use, no harming minors, no
  harassment or defamation, no harmful disinformation, and more) apply to how
  the model and anything derived from it are used. If you share a LoRA
  trained with panorama-dream, it is most likely a derivative: include the
  licence and its use restrictions with it.
- **Libraries:** PyTorch (BSD-3), diffusers, transformers and peft
  (Apache-2.0), Pillow (MIT-CMU), NumPy (BSD-3), and for the Vulkan backend
  torchvulkan (see its repository).

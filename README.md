# panorama-dream

![A close view of a woven surface: pink flowers on teal beside a crimson band with cream vines](docs/flowers.jpg)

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

| | |
|---|---|
| ![Red flowers between teal leaves on dark wool](docs/leaves.jpg) | ![Teal and orange shapes weaving together beside a red flower](docs/weave.jpg) |

*Three moments from one unbroken 45-second video, at 36, 18 and 43 seconds. The style was learned
from photos of a patterned rug. Main settings: 896×512 canvas, `drift_x = 6`, `reach_x = 128`,
`grain = 8`, `blobs = 5`, `edge_light = 0.3`, `undo_tint = 1` and `light_lock = 0.25`.*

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

What changed, why, and the tests behind it: [CHANGELOG.md](CHANGELOG.md).

---

## How it works

### The style (LoRA)

`train` fits small low-rank adapters (a LoRA) to SD 1.5's denoiser and text
encoder. It uses your tiles, with one made-up **trigger word** as every
caption (this README uses `mystyle`). The result is a ~70 MB file that adds
the style to the base model. You switch it on by loading the LoRA, and the
trigger word strengthens it further in a prompt.

### The panorama (render)

There's no big picture being scrolled past. The renderer keeps one **surface** (the canvas,
512×512 by default), and every frame is made by sliding that surface along a little and having
SD repaint it. Each result is the starting point for the next frame, which is why patterns
carry on, grow and change.

```
opening frame
      │
      ▼
┌─▶ slide ─▶ prepare ─▶ paint the new edge ─▶ repaint it all ─▶ correct colours ─┬─▶ video frame
│                                                                                │
└────────────────────────── the surface for the next frame ◀─────────────────────┘
```

**Before the first frame.** SD dreams up an opening picture from your prompt, starting from one
plain colour (`ground`). The colours to hold on to are measured from that picture, or from a
folder of your photos (`palette`).

**Then, for every frame:**

1. **Move the camera.** The motion mode (steady drift, or wandering) gives this frame's speed
   and direction.
2. **Slide the surface** the opposite way by whole pixels; fractions carry over to the next
   frame. This uncovers a thin empty sliver at the leading edge, which is filled with a plain
   starting colour and soft noise.
3. **Prepare it for painting.** The surface is softened very slightly (`blur`), which stops small
   flaws from building up. If they're switched on, `grain` adds fine specks for SD to turn into
   crisp texture, and `blobs` tints the new edge with patches of colour that become
   [bold shapes](#bold-shapes).
4. **Paint the new edge.** SD paints the leading edge through a soft mask: strongest at the
   outside, fading to nothing `reach_x` / `reach_y` pixels in. New surface blends into old with
   no seam.
5. **Repaint everything, gently.** A light img2img pass over the whole surface lets what's
   already there keep evolving. This is the morphing, set by `[morph] strength`.
6. **Check it.** If a frame comes out blank, it's painted again, up to four tries in all.
7. **Correct the colours.** Small shifts would pile up over hundreds of frames, so the
   overall colour and contrast are brought back to the palette (`palette_lock`). Optionally,
   `undo_tint` first removes the slight tint each repaint adds, and `edge_light` /
   `edge_colour` bring the new edge into line with the rest.
8. **Save the video frame.** The part still forming is cropped off, and the rest is scaled to
   1920×1080. The uncropped surface is saved too, and goes back to step 1.

![The whole canvas, with the part shown in the video outlined and the still-forming edge darkened on the right](docs/canvas.jpg)

*The whole canvas for one frame. The video shows the part inside the white box. Right of the
dashed line, new surface is still forming.*

**New surface is painted many times before you see it.** The hidden edge is as wide as the
mask's reach plus a small margin. With a reach of 128 px and a speed of 6 px per frame, each
new part gets about 21 passes while it's out of view. See
[Match the edge to the speed](#match-the-edge-to-the-speed).

**When the last frame is done,** ffmpeg turns them all into an H.264 MP4. Since every surface is
saved, `--resume` can carry on from the last one, after an interruption or to make a finished
video longer (raise `frames` first).

This is the default, morphing way of working. [Settled mode](#settled-mode) works differently:
it paints finished blocks ahead of the camera and doesn't change them afterwards.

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

When it finishes, turn the environment on (once per terminal) and run any command
from the project folder:

```bash
source .venv/bin/activate
python pano-dream --help
```

It needs Linux or macOS, Python 3.11+ with `venv` (on Debian/Ubuntu, the
`python3-venv` package), and the GPU driver for your backend already
installed. To set things up by hand instead, see
[Manual setup](#manual-setup).

---

## Choosing a backend

Every command takes `--device`, given **before** the command name:

```bash
python pano-dream --device rocm render scenes/mine.toml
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
python pano-dream devices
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

4. **Check.** Run `python pano-dream devices`. To prove no operation quietly falls back to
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
python pano-dream devices      # check the backend
python pano-dream download     # SD 1.5 into models/sd15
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
python pano-dream tiles photos/mystyle              # one centre square per photo
python pano-dream tiles photos/mystyle --crops 6    # or: few but large photos
```

They're saved in `tiles/mystyle`, after the photo folder.

`--crops 6` gets more training out of fewer photos, but most of the extra tiles
are much closer shots, so the style leans toward close-up detail. See
[Few photos: `--crops`](#few-photos---crops). Look through `tiles/mystyle`
afterwards and delete any tile that caught something unwanted.

**3. Train on the tiles.** This takes about 30 minutes for 1800 updates on a
BC-250 with the [faster torchvulkan](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration),
and about an hour with the standard one.

```bash
python pano-dream train tiles/mystyle --steps 1800 --every 300
```

The folder's name becomes the trigger word, `mystyle`, and the LoRA is saved as
`loras/mystyle.safetensors`. Use `--word` and `--out` to choose your own.

**4. Check it with a few stills.** Look at the snapshots too: an earlier one can
be better if the last copies your photos too closely. If images turn to noise
or flat colour, training broke, whatever the loss says.

```bash
python pano-dream sample "mystyle, weathered stone surface" --lora loras/mystyle.safetensors
python pano-dream sample "mystyle, weathered stone surface" --lora loras/mystyle-00900.safetensors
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
python pano-dream render scenes/mystyle.toml --drift 3 0 --frames 24 --out renders/mystyle-test
python pano-dream render scenes/mystyle.toml --drift 3 0 --frames 360     # 15 s at 24 fps
```

The video ends up at `renders/mystyle/mystyle.mp4`. A BC-250 takes about 7.5
seconds a frame, or 3 minutes per second of video. For a camera that wanders
instead, use `--wander` in place of `--drift 3 0`.

If it looks soft, a wider canvas makes it much sharper, at up to twice the time per
frame: see [A sharper video](#a-sharper-video-use-a-wider-canvas).

---

## Commands

Global option, given before the command: `--device
{auto,cuda,rocm,xpu,mps,vulkan,cpu}` (default `auto`). See
[Choosing a backend](#choosing-a-backend).

### `devices`: which backends work here

```
python pano-dream devices
```

Lists each backend with whether it's usable on this machine, the GPU name or
torchvulkan version for those that are, and what's missing for those that
aren't. The last line shows what `--device auto` would choose.

### `download`: Stable Diffusion 1.5 weights

```
python pano-dream download [--dest models/sd15] [--source REPO] [--refresh]
```

Fetches SD 1.5 (fp16 weights, configs, tokenizer; about 2 GB) from Hugging
Face into `--dest`, then checks every needed file is present. `setup.sh` runs
it for you. Run it yourself to resume an interrupted download or to put the
weights somewhere else. If the folder is already complete, it does nothing,
unless you pass `--refresh` to check with Hugging Face anyway. It doesn't need
torch.

### `tiles`: photos to training tiles

```
python pano-dream tiles PHOTOS [DEST] [--size 512] [--crops 1] [--view PX] [--seed 42] [--overwrite]
```

Crops the largest centred square from each photo (respecting EXIF rotation)
and resizes it to `--size`. `DEST` is `tiles/<photo folder's name>` unless you give
one. Tiles are numbered `0001.png`, `0002.png`, …
with no gaps, even if a photo can't be read. It warns about photos smaller
than the tile size, since enlarged tiles come out soft. It refuses to write
into a folder that already has tiles unless you pass `--overwrite`, which
removes the numbered tiles there first.

| Option | Default | Higher | Lower |
|---|---|---|---|
| `--crops N` | `1` | more tiles from each photo, but they overlap more and add less that's new | fewer tiles; 1 just crops the photo to fit |
| `--view PX` | off | a wider view: smaller motifs, more of the pattern in each tile | a closer view: larger motifs and more texture, but soft below `--size` |
| `--size PX` | `512` | tiles for training at a higher resolution; slower and needs more memory | smaller tiles with less detail; SD 1.5 works best at 512 |
| `--seed N` | `42` | *not a scale:* any other number cuts the tiles from different spots | |

How each photo is cut up:

| You have | Use | Each photo gives |
|---|---|---|
| Plenty of photos | *nothing* (the default) | one tile: the centre square, just cropped to fit |
| A few large photos | `--crops 6` | 6 tiles: wide shots and close-ups mixed |
| A few large photos, and you want one steady scale | `--crops 12 --view 800` | 12 close-ups, all the same size |
| Plenty of photos, but taken from too far away | `--view 1500` | one closer tile, from a random spot |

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

#### Close-ups at one scale: `--view`

`--crops` on its own mixes wide shots and close-ups, so the LoRA learns the
subject at two sizes. `--view PX` cuts every tile from a square `PX` photo pixels
wide instead, spread evenly over each photo:

```bash
python pano-dream tiles photos/mystyle tiles/mystyle-close --crops 12 --view 800
```

**Why use it:** for a steady close view, as if wandering over the surface. It
also makes motifs larger, which helps on a [wider canvas](#a-sharper-video-use-a-wider-canvas),
where everything looks smaller.

**Choosing `PX`:** smaller is closer. Below `--size` the tiles have to be enlarged and
come out soft, and photos that aren't quite in focus go soft sooner. The LoRA
never sees more than one tile's worth of the subject at a time, so go too close and it
learns texture but not how the pattern fits together.

It needs large photos: close-ups are half the short side, so that should be at
least 1024px. It warns if any had to be enlarged.

### `train`: train a style LoRA

```
python pano-dream train TILES [--word WORD] [--out FILE.safetensors] [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--word` | the tiles folder's name | trigger word, used as every tile's caption |
| `--out` | `loras/<tiles folder's name>.safetensors` | output LoRA file. The default name won't replace a LoRA that's already there; a name you give will |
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
| `--progress-check` / `--no-progress-check` | on | score the training on a fixed test every 100 updates (see [Is it going wrong?](#is-it-going-wrong)) |
| `--learning-check` / `--no-learning-check` | on | warn if gradients vanish or explode, or nothing changes |
| `--preview` / `--no-preview` | off | paint a test picture with every snapshot |
| `--overfit-check` / `--no-overfit-check` | off | keep a tenth of the tiles out of training, to notice memorising |
| `--size` | 512 | training resolution |
| `--seed` | 42 | random seed |
| `--base` | `models/sd15` | SD 1.5 weights |

Total updates = tiles × repeats × epochs ÷ batch. For example, 40 tiles with
the defaults give 2000 updates.

The log reports progress every 20 updates. Each save prints
`SAVED OK <n>/<total>`. If the weights ever contain NaN or inf, it prints
`SAVE REFUSED` and stops, rather than writing a broken file.

#### Is it going wrong?

The loss printed at each update can't tell you much. It jumps between about 0.03
and 0.6 depending on how much noise that update happened to use, and it can look
healthy while the LoRA is ruined. These checks look for trouble in better ways:

| Check | Default | What it does | Turn it on or off when |
|---|---|---|---|
| **Progress score** `--progress-check` | on | tests the same tiles with the same noise every 100 updates, so scores can be compared. Lower is better. Warns if it's worse than at the start, or well above its best | off to save a few seconds per check |
| **Learning check** `--learning-check` | on | warns if there are no gradients, if they grow to 10 times their usual size, or if the LoRA stops changing | off only if it bothers you; it costs almost nothing |
| **Test pictures** `--preview` | off | paints a picture of the trigger word with every snapshot, saved beside it (`mystyle-00300.png`). Warns if it's blank, looks like noise, or is far blurrier than your tiles | on for long runs, or a new GPU, driver or PyTorch. Needs `--every` to be any use before the end |
| **Overfitting check** `--overfit-check` | off | keeps about a tenth of the tiles (2 to 8) out of training and scores those too. Warns if they get worse twice running | on when you have plenty of varied photos. Needs at least 10 tiles |

```bash
python pano-dream train tiles/mystyle --steps 2400 --every 300 --preview
```

They only warn, with a line starting `WARNING`, and never stop or change the
training. The one exception is `--overfit-check`, since the tiles it hides
aren't learned from. With crops from the same few photos it's only a rough guide,
because hidden tiles can overlap ones it has seen.

**What usually goes wrong:**

| Sign | Likely cause | Try |
|---|---|---|
| Updates discarded, over and over | numbers too big for 16-bit, or a GPU fault | a lower `--lr`; on a BC-250, [check the GPU voltage](https://github.com/JesseCake/hermes_supernova_bc250#rare-wrong-results-finding-a-gpu-voltage-fault) |
| No gradient, or nothing changes | gradients rounding down to zero | leave `--loss-scale` on |
| Progress score climbs | learning rate too high | halve `--lr`, or use an earlier snapshot |
| Test picture is blurry, blank or noise | training has broken, even if the loss looks fine | use an earlier snapshot; suspect the GPU, driver or PyTorch backend |
| Hidden tiles get worse; pictures copy your photos | too many updates for too few tiles | an earlier snapshot, fewer `--steps`, or more photos |
| Odd objects turn up in pictures | something unwanted in a few tiles | look through the tiles and delete those |

### `sample`: still test images

```
python pano-dream sample "PROMPT" [--lora FILE] [--lora-scale 1.0] [--count 2] [--seed 1000]
                         [--steps 20] [--guidance 7.0] [--negative "..."] [--dest samples]
```

Writes `samples/<lora name or base>-<seed>.png`, one per seed. Compare the
same seeds with and without `--lora`, and with and without the trigger word,
to judge a LoRA.

### `render`: the panorama

```
python pano-dream render SCENE.toml [--frames N] [--out DIR] [--drift VX VY | --wander]
                         [--speed MIN MAX] [--cruise MIN MAX] [--ramp MIN MAX] [--pause MIN MAX]
                         [--settle] [--light-lock 0-1] [--palette-lock 0-1] [--band-even 0-1]
                         [--resume | --overwrite]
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
| `--light-lock 0-1` | how firmly brightness is held: higher makes every frame equally bright, lower lets dark stretches stay dark (see [Letting colour swing](#letting-colour-swing)) |
| `--palette-lock 0-1` | how firmly colour is held to the palette: higher is steadier, lower lets it swing (see [Letting colour swing](#letting-colour-swing)) |
| `--band-even 0-1` | how firmly colour is evened out within each frame: higher is more uniform, lower allows light and dark areas |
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
python pano-dream convert-lora OLD.safetensors NEW.safetensors --alpha 16 [--rank 32]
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

#### Writing your own

A TOML file is plain text: `[section]` headings with `name = value` lines under
them. Copy an example, or start with only what you want to change:

```toml
# scenes/mystyle.toml: anything after a # is a note to yourself
[model]
lora = "loras/mystyle.safetensors"

[prompt]
text = "mystyle, weathered stone surface, moss"   # words and paths go in quotes

[canvas]
width = 896               # numbers don't
height = 512

[camera]
drift_x = 6.0             # a steady pan to the right
drift_y = 0.0

[growth]
reach_x = 128             # about 21 times the speed: see "Match the edge to the speed"

[feedback]
palette = "tiles/mystyle"
ground = [45, 50, 70]     # lists go in square brackets

[run]
frames = 360
```

```bash
python pano-dream render scenes/mystyle.toml
```

- **Keep each setting under its own heading.** `width` belongs in `[canvas]` for the
  surface SD paints, and in `[video]` for the finished video.
- **Write each heading once.** Two `[camera]` sections in one file is an error.
- **The file's name is the scene's name.** `mystyle.toml` renders to
  `renders/mystyle/mystyle.mp4`, unless `[run]` `output` says otherwise.
- **Command-line options win** over the file, for that run only. That's handy for a
  quick test: `--frames 24 --out renders/test`.
- **Paths are relative to where you run the command,** normally the project folder.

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

#### Getting the prompt right

**How to write one.** SD 1.5 responds better to short phrases with commas than to
sentences, and the words at the front count most. A good order is:

1. **your trigger word**, exactly as you trained it
2. **what it is:** `ornate woven rug`
3. **colours and motifs you want to see:** `dark navy, orange, cream flowers and branches`
4. **material:** `wool pile`
5. **the view and light:** `flat overhead view, soft light`

```toml
[prompt]
text = "mystyle, ornate woven rug, dark navy, orange, cream flowers, wool pile, flat overhead view"
negative = "blurry, 3d render, text, watermark, furniture, room, person, rug edge, fringe"
guidance = 7.0
```

- **Describe a surface, not a scene.** The same prompt paints every frame, so
  "a rug in a living room" keeps trying to paint a living room. Name the texture
  and what's on it.
- **Say what you want, not what you don't.** SD ignores "no" and "without", and
  "no people" may well add some. Put `person` in `negative` instead.
- **Use `negative` for what keeps turning up:** things that end the surface (`edge`,
  `border`, `frame`), things around it (`floor`, `room`), and flaws (`blurry`, `text`).
- **Keep it under about 50 words.** SD 1.5 reads 77 tokens (word pieces) and
  ignores the rest.

**Test with stills first.** They take seconds, where a render takes minutes. Keep the
seed the same and change one thing at a time, so any difference comes from your
change:

```bash
python pano-dream sample "mystyle, ornate woven rug, wool pile" --lora loras/mystyle.safetensors --seed 1000
python pano-dream sample "mystyle, ornate woven rug, wool pile, cream flowers" --lora loras/mystyle.safetensors --seed 1000
```

Then try 24 frames. In a render each frame grows out of the last, so it can
settle into patterns that a still never shows.

| What you see | Try |
|---|---|
| It ignores your style | put the trigger word first; raise `lora_scale` to 1.1; shorten the rest of the prompt |
| It copies your photos too closely | lower `lora_scale` to 0.7, or use an earlier training snapshot |
| It ignores part of the prompt | move that part nearer the front; raise `guidance` to 8 or 9 |
| Harsh, over-coloured or burnt | lower `guidance` to 5 or 6 |
| One motif takes over | take it out of the prompt, or add it to `negative`; name others you want |
| The surface comes to an end or shows a room | add `edge, border, floor, room` to `negative` |
| Too plain or empty | name more motifs; raise `morph.strength` a little |
| It changes too fast to follow | lower `morph.strength`; that's motion, not the prompt |
| Colours are wrong overall | set `palette` to your tiles; colour words only steer what's painted, and the palette decides the overall balance |

These are starting points rather than rules: every LoRA responds a bit differently.

### `[canvas]`: the working surface

| Setting | Default | Description |
|---|---|---|
| `width` | `512` | Width of the surface SD paints, in px. Use multiples of 64. SD 1.5 is trained at 512. |
| `height` | `512` | Height of the surface, in px. Use multiples of 64. |

#### A sharper video: use a wider canvas

If the video looks soft, widen the canvas before anything else. The video only
shows part of the surface: the edge still being painted is hidden, and a square
has to lose its top and bottom to fill a 16:9 frame. What's left of 512×512 is
about 431×242 px, enlarged 4.5 times to reach 1080p.

For a sideways pan at the same pace on screen, with the default `margin`:

| `width` × `height` | `drift_x` | `reach_x` | Shown in the video | Enlarged to 1080p | Time per frame (BC-250) |
|---|---|---|---|---|---|
| 512 × 512 | 3 | 64 | 431 × 242 | 4.5× | 7.5 s |
| 768 × 448 | 5 | 104 | 647 × 364 | 3.0× | 10.6 s |
| 896 × 512 | 6 | 128 | 751 × 422 | 2.6× | 14.2 s |

```toml
[canvas]
width = 896
height = 512

[camera]
drift_x = 6.0
drift_y = 0.0

[growth]
reach_x = 128
```

- **You don't need to retrain.** A LoRA trained on 512 px tiles works on a wider
  canvas.
- **Raise the drift too,** as in the table. The view is wider, so the same
  drift looks slower.
- **Raise `reach_x` along with the drift.** This one is easy to miss, and it can spoil a
  long render: see [Match the edge to the speed](#match-the-edge-to-the-speed).
- **You see more at once,** so each motif looks smaller. To bring them back up,
  train on closer views with [`--view`](#close-ups-at-one-scale---view).
- **Don't go too far.** SD 1.5 learned from 512 px pictures and starts repeating
  itself on much larger ones. That's fine for patterns and textures, but not
  for a subject that should appear once.
- **It's a different picture.** Changing the canvas changes the noise, so the same
  seed gives a new panorama. An existing render can't be widened with
  `--resume`.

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
| `reach_x` | `64` | How far (px) the soft fill mask reaches in from a left or right leading edge. **Set it to about 21 times the horizontal speed** (see [below](#match-the-edge-to-the-speed)). Higher gives new surface more time to form, but hides more of the edge from the video; lower shows more, but new surface can come out plain. |
| `reach_y` | `16` | Same for a top or bottom leading edge, and the vertical speed. For wandering cameras, set it equal to `reach_x`, since any edge can lead. |
| `strength` | `0.85` | How freely the frontier is invented. Lower makes new surface follow the noisy seed more closely; 1.0 invents it completely. |
| `steps` | `20` | Diffusion steps for the fill. More steps add a little detail but take proportionally longer. |
| `fill_from` | `"frame"` | The colour new surface starts from: the average of the whole `"frame"`, or, place by place, of the finished surface beside the `"edge"`. On carpet it made no visible difference, as the repaint covers it. `"edge"` is meant for subjects with a top and a bottom, and hasn't been tested on one yet. |
| `blobs` | `0.0` | How many uneven blobs of colour to seed for each canvas-width of travel, on average. More gives more bold shapes; 0 is off. 5 worked well. See [Bold shapes](#bold-shapes). |
| `blob_strength` | `0.4` | How hard each frame pulls toward the blobs while they're out of view, from 0 to 1. Higher keeps more of the blob's own colour and outline. |
| `blob_size` | `[40, 110]` | The smallest and largest blob radius, in canvas px. Each blob is also stretched and given a wobbly outline. |
| `ahead` | `192` | *settle:* px of ready-made surface kept beyond every edge of the view. It's the space new blocks are painted in, out of sight. Larger means fewer, bigger blocks, but a larger working buffer (view + 2 × ahead each way). |
| `renew_at` | `48` | *settle:* when the ready-made surface on any side has shrunk to this many px, everything unpainted is painted. Each block is then about `ahead − renew_at` px deep. Raise it for very fast cameras, so a block is always ready in time. |
| `refine` | `1` | *settle:* light tidying passes over each new block (at `morph.strength`) before it's seen. 0 for the raw first pass; 2 or more for smoother, more resolved blocks. |

#### Match the edge to the speed

New surface isn't painted in one go. It forms over many frames as it crosses the soft
edge, so what counts is how many passes it gets there:

**passes = reach ÷ speed**, and about **21** is a good target.

| Speed (px/frame) | `reach` for about 21 passes |
|---|---|
| 1 | 24 |
| 2 | 40 |
| 3 | 64 |
| 4 | 84 |
| 6 | 128 |
| 8 | 168 |

With too few passes, new surface can arrive plain, with no motifs in it. Each frame
grows from the last, so a plain patch can stay plain and spread. The palette
lock then pushes everything else the opposite way to keep the average right, and the
colours can turn neon. The same scene, 896 × 512 at 6 px/frame, from the same frame:

| | `reach_x = 64` (11 passes) | `reach_x = 128` (21 passes) |
|---|---|---|
| What grew | a big plain magenta patch, and the rest turned green | flowers and branches |
| Plain patches | 38% of the picture | 13% |
| Strongly vivid colour | 18% | 0.1% |

- **If it looks neon, check this before the colour settings.** Loosening
  `palette_lock` in that scene calmed the colours, but the plain patch stayed and the
  picture went very dark.
- **Use each direction's own speed:** `reach_x` for sideways, `reach_y` for up and down.
  For a wandering camera, use its top speed for both.
- **Fast pans need a wide edge,** and all of it is hidden from the video. Above about 8
  px/frame, use a wider canvas or slow down.
- **21 comes from one test subject.** Large, bold motifs may like more.
- **It helps, but it isn't a guarantee.** Another run with a 21-pass edge still grew large
  plain areas after 3 seconds, so check a test of about 120 frames before a long render.
- **You may like what it does.** That run went on to 360 frames, and its plain areas passed
  through and gave way to new patterns. It became our favourite. These numbers measure
  how close the video stays to your photos, not how good it looks.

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
| `fill_noise` | `25.0` | Spread of the noise that seeds newly uncovered pixels around the surface's average colour. Higher gives the fill more texture to start from; lower gives it a flatter, calmer start. It's softened before use, so its effect is small: 25 ends up as about 2 levels out of 255. |
| `palette` | `"first"` | The colour reference every frame is locked to. `"first"` uses the opening frame, so colours stay as they first appeared. A folder of images (e.g. `"tiles/mystyle"`) locks to your training photos' colours instead. See [Colour stability](#colour-stability). |
| `palette_lock` | `1.0` | How fully the palette is restored each frame. 1.0 holds colour rock-steady, and is recommended. Try about 0.1 to let it swing (see [Letting colour swing](#letting-colour-swing)). 0 turns the lock off, and renders will drift (typically toward pink/magenta). |
| `light_lock` | `1.0` | How firmly brightness and contrast are held to the palette. 1.0 makes every frame equally bright; 0.25 lets dark stretches stay dark without the whole video turning gloomy; 0.1 goes darker still. The colour balance stays held throughout. No effect if `palette_lock` is 0. |
| `undo_tint` | `0.0` | How much of the slight purple tint each repaint adds is taken back before the palette lock acts. 1.0 takes back all of it; 0 is off. See [Less work for the palette lock](#less-work-for-the-palette-lock). |
| `tint_area` | `256` | Size in px of the areas `undo_tint` works in. Higher is smoother and dreamier; lower keeps separate areas' colours further apart, but turns blotchy (64 did). |
| `grain` | `0.0` | Fine light and dark specks added before each repaint, which SD turns into fresh texture. Higher is crisper, with more shimmer; 0 is off. 8 gave crisp wool. See [Keeping texture crisp](#keeping-texture-crisp). |
| `grain_at_edge` | `1.0` | How much of the grain reaches surface that's still growing. 1 is all of it, 0 is none. It made little difference in testing. |
| `sharpen` | `0.0` | Sharpens the surface before each repaint. Higher is crisper, but it builds up and can set into ridges and bright outlines. 0 is off; `grain` is usually the better choice. |
| `edge_light` | `0.0` | How far new surface is brought to the brightness of the rest, each frame, while it's still growing out of view. Higher matches it more closely; 0 is off. 0.3 worked well. See [An even picture from edge to edge](#an-even-picture-from-edge-to-edge). |
| `edge_colour` | `0.0` | The same for its overall colour tone. Keep it lower than `edge_light`, since higher also mutes bold new colours. 0.1 helped a little; 0 is off. |
| `band_rows` | `64` | Height in px of the horizontal bands used for local colour evening. |
| `band_even` | `0.25` | How strongly each band's colour is pulled toward the frame's overall colour each frame. This stops a cast forming in one region, e.g. near a leading edge. Higher is more uniform; lower lets areas differ. 0 turns it off, which suits subjects with separate areas, such as sky above ground (see [Tuning for your subject](#tuning-for-your-subject)). |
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
python pano-dream render scenes/mine.toml --wander --cruise 6 15 --pause 1 3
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
2. **Colour lock (`palette`, `palette_lock`).** After each frame, including the
   opening one if `palette` is a folder, every
   channel's average and contrast are restored to the reference palette.
   Content isn't touched, only the overall balance, so the drift has nothing
   to build on. In testing, the overall colour balance stayed identical to
   the opening frame across a whole render.
3. **Band evening (`band_even`).** Each horizontal band is evened toward
   the frame's overall colour, so casts can't form in one region either.

There's no need to fight colour drift in the prompt, e.g. by putting
`pink, magenta` in the negative prompt.

### Letting colour swing

By default every frame is held to the same average colour, brightness and
contrast. That stops the drift, but it also lifts a naturally dark stretch until
it's as bright as the rest. To let the picture move through light and dark, ease
off the brightness and keep the colour held:

```bash
python pano-dream render scenes/mystyle.toml --light-lock 0.25 --band-even 0.1
```

| Option | Default | Higher (towards 1) | Lower (towards 0) |
|---|---|---|---|
| `--light-lock` | `1.0` | every frame has the same brightness and contrast | dark stretches stay dark and bright ones stay bright, with the palette's colour balance still held; 0 has no limit and can fade to black |
| `--band-even` | `0.25` | each horizontal band is pulled to the frame's overall colour: flatter and more uniform from top to bottom | bands can differ, so one part can be darker or warmer; a colour cast can also build up there |
| `--palette-lock` | `1.0` | the palette's colour balance is held firmly | the colours themselves can swing, and lean pinker; 0 has no limit and will drift away |

`--light-lock` and `--palette-lock` are about change **over time**;
`--band-even` is about differences **within a frame**. Each overrides the setting of the
same name in the scene file. Starting points:

| For | `--light-lock` | `--band-even` | `--palette-lock` |
|---|---|---|---|
| Steady (the default) | 1.0 | 0.25 | 1.0 |
| A gentle swing in brightness | 0.25 | 0.1 | 1.0 |
| Dark and moody | 0.1 | 0.1 | 1.0 |

On a dark rug scene whose photos average 101 for brightness, `--light-lock 0.25`
settled around 79 and `0.1` around 62.

**Go gently with `--palette-lock`.** It holds brightness as well as colour, so lowering
it also weakens `--light-lock`. At 0.2 with a light lock of 0.1, the same scene sank to
about 35, close to black in places. If you lower one, raise the other. Try 48 frames
before a long render.

The locks are applied every frame, so they're stronger than the numbers suggest.
This is how far the average settles from the palette if something pushes it by 2
levels (out of 255) every frame:

| Setting | `light_lock`: pushed darker | `palette_lock`: pushed redder |
|---|---|---|
| 1.0 | 0 | 0 |
| 0.5 | 2.5 | 1.5 |
| 0.1 | 19 | 13.5 |
| 0.05 | 34 | 28.5 |

So 0.5 looks almost the same as 1.0, and the interesting range is about 0.05 to
0.3. The VAE itself pushes every frame a little darker and toward magenta, so with
a low `light_lock` expect the picture to lean dark, and with a low `palette_lock`, pink.

### Less work for the palette lock

Each repaint adds a little purple, and the palette lock takes it back out of the whole
frame. New surface hasn't picked up that purple yet, so it can come out brown.
`undo_tint` takes the tint back only where it was added, and mostly leaves new surface
alone:

```toml
[feedback]
undo_tint = 1.0
tint_area = 256
```

With the palette lock at 1.0 this softens the brown at first, though it came back after
about 2 seconds in our test. With `palette_lock = 0.1` as well, the brown was gone for
the 20 frames we tried, but the picture was darker and flatter.

### An even picture from edge to edge

If your style naturally paints darker than your photos, new surface arrives dark. The
palette lock then lifts the whole frame a little to make up for it, on every frame. Surface
that has been on screen longest has been lifted most, so the trailing side ends up much
brighter than the leading edge.

`edge_light` and `edge_colour` bring new surface into line before it can be seen, so the
lock has less to make up for:

```toml
[feedback]
edge_light = 0.3
edge_colour = 0.1
```

| Average brightness | Leading edge | Trailing side |
|---|---|---|
| Both off | 59 | 103 |
| `edge_light = 0.3` | 82 | 88 |
| `edge_light = 0.3`, `edge_colour = 0.1` | 79 | 88 |

- **The growing strip is adjusted as a whole,** so its own lights, darks and colours stay,
  and surface already in view isn't touched.
- **Leave them off for subjects that really do get darker or lighter** as you travel, or
  that difference will be evened out too.

### Keeping texture crisp

Every repaint loses a little fine texture, so wool, bark or stone can go soft after a few
seconds. `grain` gives SD something to turn into new texture:

```toml
[feedback]
grain = 8.0
```

| `grain` | What to expect |
|---|---|
| 0 | soft and dreamlike, with texture coming and going |
| 4 | somewhere between (not tested) |
| 8 | crisp tufts within about 5 frames, then steady |

- **It shimmers.** The grain is new on every frame, so fine texture sparkles gently as it
  moves. We like it. For a calmer surface, use less.
- **The large shapes carry on,** but details within them come out differently, so a
  render with grain isn't a sharper copy of the one without.

### Bold shapes

Each frame carries on from the last, so a picture that turns to thin stems and branches tends
to stay that way. `blobs` keeps starting something bigger:

```toml
[growth]
blobs = 5
blob_strength = 0.4
blob_size = [40, 110]
```

Now and then a blob of colour is seeded just beyond the leading edge, at a random place, with
a random size and a wobbly outline. They come irregularly, sometimes alone and sometimes in a
cluster. Each frame tints the growing surface toward them, and SD repaints over the top, so
what comes into view is a leaf, a petal or a patch of something rather than a flat blob.
Nothing is tinted once it's in view.

The colours come from your `palette` photos (or the opening frame, with `"first"`), taken
evenly across the hues they contain and made a little richer. A rare blue gets as much chance
as a common orange.

In a 72-frame rug test, the colourful part of the newer half went from 22% to 46%, at the same
overall brightness. `edge_colour` was also off in that test, as it can mute bold new colours.

- **Still too thin or plain:** raise `blobs` first, then `blob_size`.
- **Shapes look stuck on:** lower `blob_strength`.
- **They only appear where new surface grows out of view,** so they need a moving camera and a
  `reach_x` / `reach_y` wide enough to work in.

### Tuning for your subject

Nothing here is specific to one kind of picture, but different subjects want different
settings. Everything was tuned on carpet, so treat the other rows as places to start:

| Subject | Examples | Start with |
|---|---|---|
| All-over pattern | carpet, moss, bark, pebbles, coral | the defaults |
| Pattern with light and dark stretches | dark rugs, forest floor, night city from above | `light_lock` 0.25, `band_even` 0.1 |
| Large separate areas | coastline, fields from above | `light_lock` 0.25, `band_even` 0, `palette_lock` 0.5 |
| A top and a bottom | skyline, landscape, reef seen side-on | `band_even` 0, and pan sideways only (`drift_y = 0`) |

- **`band_even` works against anything with a top and a bottom.** It pulls each
  horizontal band toward the whole frame's colour, every frame, so sky and ground
  slowly wash together.
- **`palette_lock` assumes any part of your subject has a similar mix of colours.** If a long
  stretch is all sea, the lock pushes the rest the other way to make up for it.

**Tune in this order,** changing one thing at a time:

1. **The prompt,** with [stills](#getting-the-prompt-right).
2. **Canvas and speed,** then [the edge to match](#match-the-edge-to-the-speed).
3. **24 frames,** to check the opening look and brightness.
4. **About 120 frames.** Trouble in the feedback loop often takes 5 seconds to show, so a
   one-second test can look perfect and still go wrong later.
5. **The full render.**

To retry from partway with new settings, copy the frames up to that point (both
`canvas/` and `view/`) into a new folder, and render there with `--out` and `--resume`.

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
| `--device X is not available: ...` | That backend's PyTorch build or driver is missing. The message says what to check. Run `python pano-dream devices`, and see [Choosing a backend](#choosing-a-backend). |
| `auto` picked `cpu` though there's a GPU | The installed PyTorch build doesn't match the GPU (e.g. the CPU build on an NVIDIA machine, or torchvulkan not installed). Reinstall torch for your backend. |
| `Failed to initialize Vulkan with error code -9` | Wrong Vulkan driver file. Check `ls /usr/share/vulkan/icd.d/` and set `VK_DRIVER_FILES` to your GPU's driver manifest. |
| Vulkan: `VK_ERROR_DEVICE_LOST`, and the kernel log shows `ring gfx timeout` | A GPU job ran past the driver's watchdog and the GPU was reset. It recovers by itself. It was seen once on a BC-250, at the end of a long render, and the rerun was fine. Continue an interrupted render with `--resume`. If it keeps happening, check GPU temperatures and clocks. |
| Out of memory, or very slow, from the start | Another process holds GPU memory (e.g. a local LLM server). Stop it first. On shared-memory systems, close other heavy programs. |
| MPS: operator "not implemented" | Set `PYTORCH_ENABLE_MPS_FALLBACK=1`. |
| Images washed out, flat grey with streaks | The LoRA is applied at double strength: an older file without strength baked in. Run `convert-lora`, or set `lora_scale = 0.5`. |
| `only N of M ... LoRA layers loaded` | The file's key names don't match what diffusers expects. Run `convert-lora`. |
| Renders turn pink or purple | The colour lock is off or weakened. Set `palette_lock = 1.0`. |
| Large plain patches, or neon colours a few seconds in | New surface isn't getting enough passes. Set `reach_x` / `reach_y` to about 21 times the speed: see [Match the edge to the speed](#match-the-edge-to-the-speed). |
| The leading edge is darker than the rest | Set `edge_light = 0.3`: see [An even picture from edge to edge](#an-even-picture-from-edge-to-edge). |
| Texture goes soft after a few seconds | Set `grain = 8`: see [Keeping texture crisp](#keeping-texture-crisp). |
| Only thin lines and branches, no bold shapes | Set `blobs = 5`, and `edge_colour = 0` if it's on: see [Bold shapes](#bold-shapes). |
| The video gets very dark | `light_lock` or `palette_lock` is too low. Try `light_lock = 0.25` with `palette_lock = 1.0`. |
| Sky and ground, or other areas, wash together | Set `band_even = 0`. |
| Lines or stripes harden over time | Raise `feedback.blur` a little (0.6–0.9). |
| Surface barely changes | Raise `morph.strength`. If it changes too much, lower it. |
| `SAVE REFUSED` / `GIVING UP` during training | The weights hit NaN or inf. Lower `--lr` / `--text-lr`, and check the tiles aren't corrupt. |
| Frame warns it looks empty | The feedback loop collapsed. Raise `morph.strength` slightly or change the seed. |
| `torch.compile` errors | Its default inductor backend doesn't support torchvulkan. Nothing here uses it; with your own code use `backend="aot_eager"` (it runs, but gives no speed-up). |

---

## Project layout

```
panorama-dream/
  pano-dream      what you run: python pano-dream <command>
  panorama_dream/
    __main__.py   the commands and their options
    device.py     backend selection (cuda/rocm/xpu/mps/vulkan/cpu), random sources
    models.py     building SD 1.5 pipelines, loading and merging LoRAs
    lorafile.py   reading, writing and converting LoRA files
    fetch.py      downloading SD 1.5
    tiles.py      photos -> training tiles
    train.py      LoRA training
    checks.py     signs that training is going wrong
    sample.py     still test images
    motion.py     camera motion (drift, wander)
    lookahead.py  settled mode: painting new surface in blocks out of view
    blobs.py      uneven blobs of colour that start bold shapes
    render.py     the panorama renderer
  docs/           pictures for this README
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

# Changelog

What changed, why, and what we tried along the way, including the ideas that
didn't work. Newest first.

Unless it says otherwise, tests ran on an AMD BC-250 with the Vulkan backend,
using one subject: a dark patterned carpet, panned sideways. Results on other subjects
may differ. Brightness and colour are on a scale of 0 to 255.

## Unreleased

### Stopping new surface arriving brown

**Problem.** On a dark scene, new surface came in brown at the leading edge and turned
navy as it crossed the screen, which looked like a soft shadow.

**Cause.** Every repaint adds a little purple, and the palette lock takes it back out of
the *whole frame*. New surface hasn't picked up that purple yet, so taking it out turns it
brown. With the locks off there was no shadow, but by frame 23 everything had gone purple.

| Test (896 × 512, 6 px/frame, 20 to 40 frames) | Result |
|---|---|
| Start new surface from the finished surface's average colour beside the edge (`fill_from = "edge"`) | no help: old surface still had 76 more blue than new, against 75 before. The repaint covers the starting colour |
| The same, place by place along the edge | no help on carpet (77). It does keep sky beside sky and ground beside ground, but hasn't been tested in a render |
| `palette_lock = 0`, `band_even = 0` | no shadow, but strong purple drift. This showed the cause |
| Take back only the tint each area picked up (`undo_tint = 1.0`), in 64 px areas | shadow nearly gone: new surface went from (59, 49, 32) to (62, 61, 59). But the wool turned blotchy, because small areas undo about half of each small change and hold old blotches in place |
| The same, with `palette_lock = 0.1` and `band_even = 0` | no shadow, blotches much softer, and no purple drift over 20 frames. But darker (68 against 82) and with less fine detail (2.8 against 3.4) |
| `undo_tint` in 256 px areas (`tint_area = 256`), locks still on | smoother wool, bright (87) and detailed (3.7), but only part of the shadow went: at frame 18 old surface had 51 more blue than new, against 67 without it. The full palette lock is still causing the rest. In a check without a render, 256 px areas removed the whole tint and kept all of a 60 px change, where 64 px areas kept about half |
| The same, with `palette_lock = 0.1` and `band_even = 0` | no brown and the smoothest wool, but dark (69) and a little flat (detail 2.6), and the far right edge begins to lean purple instead. So the lock can be too weak as well as too strong |
| `undo_tint` in 256 px areas, with `palette_lock = 0.3`, `light_lock = 0.5`, `band_even = 0` | stopped after a few frames: the version with the locks still on was preferred by eye |
| The preferred version (`undo_tint` 1.0, `tint_area` 256, `palette_lock` 1.0, `light_lock` 0.25, `band_even` 0.1), for 120 frames | By frame 49 the shadow was back to full strength (old surface 69 more blue than new, against 70 without the fix), so with the full palette lock `undo_tint` only delays it. 20 frames was too short to show this. By frame 76 large green and magenta areas had grown, and at frame 116 fine detail was down to 1.9 and 29% of the picture was plain. Measured against the photos that looks like a fault, but **by eye it was the favourite**: bold shapes, deep colour and a dreamlike feel. Continued to 360 frames: no blanks, brightness steady at 84 to 87, and the large plain areas passed through and gave way to new branches, borders and flowers, so they did not take over. **Chosen** |

`undo_tint` and `fill_from` are off by default, so existing scenes look the same.

### Keeping fine texture crisp

**Problem.** The favourite video starts with crisp wool and slowly goes soft: fine detail
averages 3.3 in the first 60 frames and 1.8 in the next 60. It then comes and goes with the
pattern, between about 2.2 and 2.8. The bold patterns that emerge are worth keeping.

**Idea.** Every repaint loses a little fine texture, so give some back just before each one.

| Test (25 frames, continuing from a soft frame) | Result |
|---|---|
| `sharpen = 0.4` | very crisp, but fine detail was still climbing at the end (3.8, 10.9, then 12.5) and the wool set into regular ridges with bright outlines. Likely to overdo it on a long run |
| `grain = 8` (fine light and dark specks, no colour) | crisp, natural-looking wool tufts within 5 frames, and steady after that (11.7, 11.8, 12.2). The large shapes carried on, though details within them differ. The training photos score 7.5, so a lower value may be enough |

Both are off by default.

`grain = 8` was **chosen** by eye. The grain is fresh on every frame, so the wool shimmers
gently as it moves. That was **liked and kept on purpose**; use a lower value for a calmer surface.
A full render was stopped at 27 frames, to try fixing the dark leading edge first.

### Bringing back the bold shapes

**Problem.** With `grain`, `edge_light` and `edge_colour` on, the full video was crisp and even, but
it grew mostly branches and stems. The big solid lumps of colour that made the earlier video
a favourite never formed.

**Idea.** Those lumps begin as plain patches in the growing strip. Grain there may give SD
specks to turn into stems instead, so keep it out of the strip (`grain_at_edge = 0`).

| Test (30 frames, from frame 40 of the favourite, just before its lumps appear) | Result |
|---|---|
| `grain = 8`, `grain_at_edge = 0`, `edge_light = 0.3`, `edge_colour = 0` | partly: a large coral shape with a sage leaf in it came in, with crisp wool, but still less colour than the favourite (23% of the right half at frame 70, against 34%) |
| `grain = 8` everywhere, `edge_light = 0.3`, `edge_colour = 0`, for comparison | much the same (25% of the right half colourful, against 23% with no grain in the strip), and it grew an equally large coral shape. **So grain was not what stopped the bold shapes** |
| Seed uneven blobs of colour into the growing strip (`blobs = 5`, `blob_strength = 0.4`), with `grain_at_edge = 0`. From frame 200 of the crisp, branchy video, for 42 frames | **works**: solid blocks of colour went from 3% to 12% of the picture by frame 242, with a large magenta, gold and coral area still to come into view. SD turned the blobs into woven shapes, not flat patches. Plain average colours had come out muddy, so blob colours are drawn evenly across the hues in the palette photos and enriched. Continued to frame 272: 46% of the right half colourful, against 22% without blobs; solid blocks 9% against 0%; brightness unchanged at 88, no blanks |

`blobs = 5` was **chosen** by eye, and a full 360-frame render from the first frame was started
with it. `edge_colour` was off in that test too and wasn't tested separately, so it may have
played a part.

**Result of the full render:** 360 frames, no blanks. In nine frames sampled across it, brightness
stayed between 89 and 92, and ran from 94 on the left to 86 on the right, the most even so far.
Bold areas and open, branchy stretches took turns: the colourful part of the picture went 8%, 47%,
67%, 19%, 24%, 72%, 70%, 33%, 18%. Large lime areas turned a strong neon green in two places
(around frames 104 and 274) as they travelled left, and dark wool beside them turned strong blue.
Both had passed by the next sampled frame.

**Continued to 1080 frames (45 seconds)** with the same settings, using `--resume`. No blanks, and
nothing wore out over the longer run. Checked every 10th frame, in three 15-second parts:

| Part | Brightness | Colourful part of the picture | Fine detail | Left to right |
|---|---|---|---|---|
| 0 to 15 s | 88 to 93 once past the darker opening frames | 38% | 4.9 | 92 to 87 |
| 15 to 30 s | 88 to 94 | 24% | 5.3 | 98 to 85 |
| 30 to 45 s | 89 to 92 | 41% | 5.1 | 93 to 84 |

(Detail here is measured differently from the figures further up, so compare it only within this table.)
Still to improve: lime areas and dark wool strengthen to bright green and blue as they travel, and
faint sideways streaks of speckle showed on dark wool around frames 746 to 760.

### Evening out the picture: the leading edge is darker than the trailing side

**Problem.** Averaged over the favourite video, brightness runs from 59 to 66 at the leading edge
up to 125 to 131 at the trailing side. The first 512 px, 3 px/frame video was even (86 to 94).

**Likely cause.** The palette lock lifts the whole frame a little every time, so surface that
has been on screen longer has been lifted more often.

| Test (correcting finished frames, no new render) | Result |
|---|---|
| Even out the average left-to-right slope, each colour separately | even, but colours shifted: golden stripes turned orange |
| The same, brightness only, and about 12% lighter | even, and hues kept, but the bright trailing side loses some punch |
| `edge_light = 0.3`: bring new surface to the brightness of the rest while it grows out of view (60-frame render, with `grain`) | **works**: over frames 36 to 60, average brightness ran from 82 at the leading edge to 88 at the trailing side, against 59 to 103 in the favourite video. New surface still comes in yellower than the rest |
| The same with `edge_colour = 0.1`, which also matches the overall colour tone, more gently (60 frames) | helps a little: the left-to-right swing from blue to brown shrank by about a fifth (blue minus red, from a range of 65 to 51), with brightness still even (79 to 88). It grew different patterns: more flowers, fewer bold orange shapes. **Chosen** by eye over brightness alone. Continued to 360 frames: no blanks, brightness steady at 88 to 89, fine detail 13 to 14 throughout. From left to right it ran from 107 to 78, so some lift still builds up over a long render, but far less than the 131 to 59 before |
| Brightening only the darker side of the finished frames, by up to 1.3 times | lighter overall (89 to 104) with the trailing side unchanged, and no loss of punch. The version as rendered was preferred by eye, so this was not built in |

### Edge width has to match the speed (documented)

**Problem.** A close-up video on a wide canvas looked right for 5 seconds. Then a plain
magenta patch grew in and everything else turned neon green.

**Cause.** New surface forms over many passes as it crosses the soft edge, and gets
`reach ÷ speed` of them. Doubling the speed for the wider canvas, without widening
the edge, had cut that from 21 passes to 11. New surface arrived plain and stayed plain,
and the palette lock pushed the rest the opposite way to keep the average right.

**Change.** The README gives a rule of about 21 passes, and its wide canvas example now
widens the edge too. Before, following that example could cause this problem.

Each test changed one setting, restarted from a good frame, and was measured over frames
130 to 170. The training photos score 30 for colourfulness.

| Test | Brightness | Colourfulness | Strongly vivid | Plain patches | Verdict |
|---|---|---|---|---|---|
| Starting point: `reach_x` 64, `light_lock` 0.1, `blur` 0.4 | 62 | 78 | 18% | 38% | neon |
| `palette_lock` 0.2 | 35 | 60 | 0.3% | 62% | no neon, but far too dark, and the patch stayed |
| `blur` 0.2 | 67 | 88 | 17% | 39% | no help, and no sharper |
| `light_lock` 0.25 | 79 | 82 | 22% | 31% | brighter with a bit more texture, but still neon |
| **`reach_x` 128** | 68 | **30.5** | **0.1%** | **13%** | flowers and branches grew instead |

**Correction.** We first called this fixed. A later run from frame 0, also with `reach_x` 128 but
with `light_lock` 0.25 and `undo_tint` on, grew large green and magenta areas by frame 76.
So a wide enough edge helps, but doesn't prevent this by itself. The next suspect is the
full-strength palette lock, which stretches each colour channel's contrast every frame.

**Lessons**

- Neon colours can be a symptom. Check that new surface gets enough passes before
  changing the colour settings.
- `palette_lock` also holds brightness, so loosening it makes dark scenes darker.
- Trouble can take 5 seconds to show. The one-second test had looked fine.
- `fill_noise` is blurred before use, and 25 ends up as about 2 levels.

### Documentation

- README: matching the edge to the speed, tuning for your subject, what order to tune in,
  measured brightness settings in place of estimates, and more troubleshooting.
- README: how a frame is made, step by step, including the newer settings.
- README: stills from the 45-second video, and a picture of the whole canvas.
- This changelog.

### Ideas not tried yet

- Work out the edge width from the speed automatically.
- Bigger, bolder blobs of starting noise, which could survive the blur and grow into motifs.
- Repaint the leading edge more than once per frame, so it can be narrower or the camera
  faster.
- A light second repaint in a band just behind the edge, before it comes into view.
- Test all of this on a subject with a top and a bottom.

## 2026-12-31

### Added

- **Training checks** that warn when a run is going wrong (`42120a6`). A progress score on fixed
  tiles and noise, and gradient checks, are on by default. Test pictures and an overfitting
  check are optional.
  *Why:* an early LoRA was ruined from about update 900, while its loss still looked
  healthy. Run on that LoRA's test pictures, the picture check raised the alarm from 900
  onwards, with no false alarms on 27 good ones. A short run gave a bit-identical LoRA
  with the default checks on or off.
- **`tiles --view`**: close-up tiles at one steady scale (`b7fd704`).
  *Why:* mixed scales can make motifs jump in size, and close views give bigger motifs on
  a wide canvas.
- **`--light-lock`, `--palette-lock` and `--band-even`** (`4868a27`).
  *Why:* the palette lock lifted naturally dark stretches to average brightness. Dark tiles
  averaging 59 came out at 96 with the full lock, and 60 with `light_lock` at 0.1.
- **`tiles --crops`**: wide and close tiles from a few photos (`0bd6b0d`).

### Changed

- **Everything runs with `python pano-dream`,** with sensible default names (`5b6a94b`).
- **The opening frame is colour-locked too** when the palette is a folder (`4868a27`).
  *Why:* the video opened with a flash of different colours, which had to be trimmed off.

### Fixed

- **Training learned from coarsely rounded gradients** (`b6b24cd`). The loss is now scaled up
  so that small gradients survive 16-bit precision. A 1800-update run discarded nothing and
  took as long as before.
- **Blank frames could get into a video** (`8672663`). The check ran after the colour lock, which
  disguised them. It now runs first, and a blank frame is made again.

### Hardware finding

- Rare wrong pixels in renders came from **too low a GPU voltage**, not from this code. At
  2 GHz and 960 mV, a repeat test found 3 wrong results in 10 minutes. At 1000 mV it found
  none in 110,500 runs. See the
  [BC-250 guide](https://github.com/JesseCake/hermes_supernova_bc250#rare-wrong-results-finding-a-gpu-voltage-fault).

## 2026-12-21

- **First version** (`e81db5e`): photos to tiles, LoRA training, test stills, and endless panoramas
  with a drifting or wandering camera.
- **One-step setup** and a `download` command (`8a338fb`), with a licence notice (`68446b0`).
- **Wander timings in seconds** (`85184d1`), so journeys last the same at any frame rate.
- **Settled mode**, where nothing changes once it's in view. The first version (`537cb98`) froze
  the surface as it grew a few pixels per frame, and it turned to stripes: SD can't
  compose an object in a 3 px sliver. It now paints whole blocks out of view (`3caec89`), and a
  10 s wander took about 5 minutes instead of 35.

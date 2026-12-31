"""Signs that a training run is going wrong. Everything here only warns, and draws
its random numbers from its own source, so it never changes what is learned."""

import os
import random
import statistics

import numpy
import torch
import torch.nn.functional as nnf
from PIL import Image

CHECK_EVERY = 100   # updates between scores
SAMPLES = 16        # noised tiles in one score, spread evenly over the noise levels


class FixedScore:
    """The training loss on the same tiles with the same noise every time, so two
    scores can be compared. (The ordinary loss jumps with each random noise level.)"""

    def __init__(self, codes, keep_fraction, batch, seed):
        dice = torch.Generator().manual_seed(seed)
        count = -(-SAMPLES // batch) * batch  # whole batches: no new shapes for the backend
        clean = codes[torch.arange(count) % len(codes)]
        level = ((torch.arange(count) + 0.5) * len(keep_fraction) / count).long()
        self.level = level[torch.randperm(count, generator=dice)]
        self.noise = torch.randn(clean.shape, generator=dice)
        kept = keep_fraction[self.level].view(-1, 1, 1, 1)
        self.blended = kept.sqrt() * clean + (1 - kept).sqrt() * self.noise
        self.batch = batch
        self.first = self.best = None

    def measure(self, predict):
        errors = []
        with torch.no_grad():
            for at in range(0, len(self.level), self.batch):
                part = slice(at, at + self.batch)
                guess = predict(self.blended[part], self.level[part]).float().cpu()
                errors.append(nnf.mse_loss(guess, self.noise[part]).item())
        score = sum(errors) / len(errors)
        if self.first is None:
            self.first = self.best = score
        self.best = min(self.best, score)
        return score


def split_tiles(count, seed):
    """Tile numbers to train on, and about a tenth of them to keep hidden."""
    if count < 10:
        return list(range(count)), []
    hidden = set(random.Random(seed).sample(range(count), min(8, max(2, count // 10))))
    return [n for n in range(count) if n not in hidden], sorted(hidden)


class GradientWatch:
    """Notices gradients that vanish or grow out of proportion."""

    def __init__(self):
        self.sizes, self.zeros, self.usual, self.warned = [], 0, None, False

    def record(self, size):
        self.zeros = self.zeros + 1 if size == 0 else 0
        if self.zeros == 10:
            return "10 updates in a row had no gradient, so nothing is being learned"
        self.sizes = (self.sizes + [size])[-200:]
        if len(self.sizes) == 200 and self.usual is None:
            self.usual = statistics.median(self.sizes)
        if self.usual:  # medians, since a single update is often far from typical
            lately = statistics.median(self.sizes[-20:])
            if lately > 10 * self.usual and not self.warned:
                self.warned = True
                return (f"gradients are {lately / self.usual:.0f} times their usual size; "
                        f"the learning rate may be too high")
            if lately < 3 * self.usual:
                self.warned = False
        return None


def fingerprint(weights):
    """One number per tensor, to tell whether any of them moved."""
    with torch.no_grad():
        return torch.stack([weight.detach().abs().sum() for weight in weights]).cpu()


def fine_detail(grey):
    """How much neighbouring pixels differ, against the picture's overall contrast.
    About 1.1 for pure noise, 0.2 to 0.5 for textures, near 0 for soft blobs."""
    return numpy.abs(numpy.diff(grey, axis=1)).mean() / max(grey.std(), 1e-6)


def tile_detail(tiles):
    """The typical fine detail of the training tiles (tensors, channels first)."""
    return statistics.median(float(fine_detail(tile.mean(0).numpy())) for tile in tiles)


def picture_trouble(picture, usual_detail):
    """What is plainly wrong with a test picture, or None."""
    grey = numpy.asarray(picture.convert("RGB"), dtype=numpy.float32).mean(axis=2)
    if grey.std() < 4:
        return "is blank"
    detail = fine_detail(grey)
    if detail > max(0.75, 1.5 * usual_detail):
        return "looks like noise"
    if detail < 0.5 * usual_detail:
        return "is a soft blur next to your tiles"
    return None


@torch.no_grad()
def paint(weights_dir, predict, worded, blank, size, seed, steps=20, guidance=7.0):
    """A still from the weights as they are now. The VAE runs on the CPU: slower,
    but it can't run the GPU out of memory in the middle of training."""
    from diffusers import AutoencoderKL, DDIMScheduler
    schedule = DDIMScheduler.from_pretrained(weights_dir, subfolder="scheduler", clip_sample=False)
    schedule.set_timesteps(steps)
    latent = torch.randn((1, 4, size // 8, size // 8), generator=torch.Generator().manual_seed(seed))
    context = torch.cat([blank, worded])
    for level in schedule.timesteps:
        without, along = predict(latent.repeat(2, 1, 1, 1), level.repeat(2), context).float().cpu().chunk(2)
        latent = schedule.step(without + guidance * (along - without), level, latent).prev_sample
    autoencoder = AutoencoderKL.from_pretrained(weights_dir, subfolder="vae", variant="fp16",
                                                torch_dtype=torch.float32)
    pixels = autoencoder.decode(latent / autoencoder.config.scaling_factor).sample[0]
    pixels = ((pixels / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


def beside(target):
    return os.path.splitext(target)[0] + ".png"

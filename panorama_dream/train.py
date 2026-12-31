"""LoRA training for SD 1.5 with a single trigger word as the caption.

Trains LoRA adapters on the denoiser (UNet) and, optionally, the text encoder.
Plain PyTorch + diffusers + peft, so it runs on any backend device.py offers.

Precision: frozen denoiser weights in fp16 (memory), frozen text encoder in
fp32 (gradients pass through it, and fp16 there overflowed in testing), all
trainable adapter weights in fp32. The loss is scaled up before the backward
pass and the gradients back down in fp32, since fp16 loses values as small as
unscaled gradients. An update whose loss or gradient isn't
finite is discarded rather than applied, and every snapshot is checked before
it is written.
"""

import math
import os
import random
import time

import numpy
import torch
import torch.nn.functional as nnf
from PIL import Image

from . import device as backends
from . import lorafile

# module names inside diffusers' UNet / transformers' CLIP that get adapters
DENOISER_LAYERS = ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out",
                   "ff.net.0.proj", "ff.net.2"]
ENCODER_LAYERS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


class Stopwatch:
    def __init__(self):
        self.origin = time.time()

    def say(self, text):
        print(f"[{time.time() - self.origin:7.1f}s] {text}", flush=True)


def read_tiles(folder, edge):
    names = sorted(name for name in os.listdir(folder)
                   if os.path.splitext(name)[1].lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not names:
        raise SystemExit(f"no images in {folder}")
    tensors = []
    for name in names:
        tile = Image.open(os.path.join(folder, name)).convert("RGB")
        if tile.size != (edge, edge):
            tile = tile.resize((edge, edge), Image.LANCZOS)
        pixels = numpy.asarray(tile, dtype=numpy.float32) / 127.5 - 1.0
        tensors.append(torch.from_numpy(pixels).permute(2, 0, 1))
    return tensors


@torch.no_grad()
def to_latent_space(weights_dir, tiles, backend):
    """Compress every tile with the VAE once, up front (VAE kept in fp32 for stability)."""
    from diffusers import AutoencoderKL
    autoencoder = AutoencoderKL.from_pretrained(weights_dir, subfolder="vae", variant="fp16",
                                                torch_dtype=torch.float32).to(backend)
    codes = [autoencoder.encode(tile[None].to(backend)).latent_dist.sample().cpu()
             * autoencoder.config.scaling_factor for tile in tiles]
    return torch.cat(codes)


def attach_adapters(network, layer_names, rank, alpha):
    from peft import LoraConfig
    network.requires_grad_(False)
    network.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian",
                                   target_modules=layer_names))
    learnable = [weight for weight in network.parameters() if weight.requires_grad]
    for weight in learnable:
        weight.data = weight.data.float()
    return learnable


def adapter_weights(network):
    """Adapter weights with PEFT naming (lora_A/lora_B). Deliberately not run
    through diffusers' convert_state_dict_to_diffusers, which renames only the
    attention layers; such a mixed file loads with those layers silently absent."""
    from peft.utils import get_peft_model_state_dict
    return get_peft_model_state_dict(network)


class LossScale:
    """The factor the loss is multiplied by for the backward pass: halved when
    an update overflows, doubled after a long run without one."""
    CEILING = 65536.0
    PATIENCE = 500

    def __init__(self, start):
        self.factor, self.adapts, self.streak = float(start), start > 1, 0

    def unscale(self, weights):
        if self.factor != 1.0:
            torch._foreach_mul_([w.grad for w in weights if w.grad is not None], 1.0 / self.factor)

    def record(self, sound):
        if not self.adapts:
            return
        self.streak = self.streak + 1 if sound else 0
        if not sound:
            self.factor = max(1.0, self.factor / 2)
        elif self.streak >= self.PATIENCE:
            self.factor, self.streak = min(self.CEILING, self.factor * 2), 0


def execute(opts):
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    chosen = backends.activate(opts.device)
    backend, half = chosen.target, chosen.half
    random.seed(opts.seed)
    numpy.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    clock = Stopwatch()

    tiles = read_tiles(opts.tiles, opts.size)
    clock.say(f"{len(tiles)} tiles from {opts.tiles}; compressing to latents")
    codes = to_latent_space(opts.base, tiles, backend)

    word_ids = CLIPTokenizer.from_pretrained(opts.base, subfolder="tokenizer")
    word_ids = word_ids(opts.word, padding="max_length", max_length=word_ids.model_max_length,
                        truncation=True, return_tensors="pt").input_ids
    encoder = CLIPTextModel.from_pretrained(opts.base, subfolder="text_encoder",
                                            variant="fp16", torch_dtype=torch.float32)
    if opts.text_lora:
        encoder_weights = attach_adapters(encoder, ENCODER_LAYERS, opts.rank, opts.alpha)
        encoder.to(backend)
        # (no .train(): transformers 5 rejects unfamiliar backends there, and
        # SD1.5's CLIP has no dropout, so eval mode learns identically)
        word_ids = word_ids.to(backend)
        frozen_context = None
    else:
        encoder_weights = []
        with torch.no_grad():
            frozen_context = encoder(word_ids)[0].to(backend, half)
        encoder = None

    denoiser = UNet2DConditionModel.from_pretrained(opts.base, subfolder="unet", variant="fp16",
                                                    torch_dtype=half)
    denoiser_weights = attach_adapters(denoiser, DENOISER_LAYERS, opts.rank, opts.alpha)
    denoiser.to(backend).train()
    learnable = denoiser_weights + encoder_weights
    clock.say(f"adapter weights: denoiser {sum(weight.numel() for weight in denoiser_weights) / 1e6:.1f}M; "
              f"text encoder {sum(weight.numel() for weight in encoder_weights) / 1e6:.1f}M")

    schedule = DDPMScheduler.from_pretrained(opts.base, subfolder="scheduler")
    keep_fraction = schedule.alphas_cumprod
    rate_groups = [{"params": denoiser_weights, "lr": opts.lr}]
    if encoder_weights:
        rate_groups.append({"params": encoder_weights, "lr": opts.text_lr})
    optimiser = torch.optim.AdamW(rate_groups, weight_decay=1e-2)

    per_pass = math.ceil(len(tiles) * opts.repeats / opts.batch)
    planned = opts.steps or per_pass * opts.epochs
    decay = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda n: 0.5 * (1 + math.cos(math.pi * min(n, planned) / planned)))

    # fp32 has room for small gradients, so only half precision needs the scale
    scale = LossScale(opts.loss_scale if half == torch.float16 else 1.0)
    tally = {"done": 0, "smoothed": None, "discarded": 0}

    def snapshot(target):
        if not all(torch.isfinite(weight).all().item() for weight in learnable):
            clock.say(f"SAVE REFUSED after {tally['done']} updates: weights hold NaN/inf; stopping")
            raise SystemExit(2)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        parts = {"unet": adapter_weights(denoiser)}
        if encoder_weights:
            parts["text_encoder"] = adapter_weights(encoder)
        lorafile.write(target, parts, opts.rank, opts.alpha,
                       {"word": opts.word, "updates": tally["done"], "base": opts.base})
        clock.say(f"SAVED OK {tally['done']}/{planned}: {target} "
                  f"(smoothed loss {tally['smoothed']:.4f}, discarded {tally['discarded']})")

    clock.say(f"training for {planned} updates, {opts.batch} tiles each")
    deck, bad_run, began = [], 0, time.time()
    while tally["done"] < planned:
        if not deck:
            deck = list(range(len(tiles))) * opts.repeats
            random.shuffle(deck)
        picks = [deck.pop() for _unused in range(min(opts.batch, len(deck)))]
        clean = codes[picks]

        # forward diffusion on the CPU: blend each latent with added_noise at a random level
        added_noise = torch.randn_like(clean)
        level = torch.randint(0, schedule.config.num_train_timesteps, (len(picks),))
        kept = keep_fraction[level].view(-1, 1, 1, 1)
        blended = kept.sqrt() * clean + (1 - kept).sqrt() * added_noise

        context = encoder(word_ids)[0].to(half) if encoder_weights else frozen_context
        guess = denoiser(blended.to(backend, half), level.to(backend),
                         encoder_hidden_states=context.expand(len(picks), -1, -1)).sample
        error = nnf.mse_loss(guess.float(), added_noise.to(backend))

        optimiser.zero_grad(set_to_none=True)
        error_value = error.item()
        sound = math.isfinite(error_value)
        if sound:
            (error * scale.factor).backward()
            scale.unscale(learnable)
            sound = math.isfinite(torch.nn.utils.clip_grad_norm_(learnable, 1.0).item())
            scale.record(sound)
        if sound:
            optimiser.step()
            bad_run = 0
            prior = tally["smoothed"]
            tally["smoothed"] = error_value if prior is None else 0.98 * prior + 0.02 * error_value
        else:
            optimiser.zero_grad(set_to_none=True)
            bad_run += 1
            tally["discarded"] += 1
            clock.say(f"update {tally['done'] + 1}: loss or gradient not finite, discarded "
                      f"({bad_run} in a row, {tally['discarded']} in all; loss scale now {scale.factor:g})")
            if bad_run >= opts.max_skips:
                clock.say(f"GIVING UP: {bad_run} unusable updates in a row")
                raise SystemExit(3)
        decay.step()
        tally["done"] += 1
        done = tally["done"]

        if done <= 3 or done % 20 == 0 or done == planned:
            each = (time.time() - began) / done
            clock.say(f"update {done}/{planned} loss {error_value:.4f} "
                      f"(smoothed {tally['smoothed'] or float('nan'):.4f}) "
                      f"{each:.2f}s each, {each * (planned - done) / 60:.1f} min to go")
            if done % 500 == 0 or done == planned:
                clock.say(f"loss scale {scale.factor:g}")
        if opts.every and done % opts.every == 0 and done < planned:
            stem, suffix = os.path.splitext(opts.out)
            snapshot(f"{stem}-{done:05d}{suffix}")

    snapshot(opts.out)
    clock.say(f"finished ({tally['discarded']} updates discarded)")

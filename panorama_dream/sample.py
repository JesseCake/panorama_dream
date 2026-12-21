"""Generate still test images, e.g. to check a freshly trained LoRA."""

import os
import time

from . import device as backends
from . import models


def execute(opts):
    chosen = backends.activate(opts.device)
    began = time.time()
    maker = models.still_maker(opts.base, chosen, opts.lora, opts.lora_scale)
    maker.set_progress_bar_config(disable=True)
    print(f"model ready in {time.time() - began:.1f}s")

    os.makedirs(opts.dest, exist_ok=True)
    label = os.path.splitext(os.path.basename(opts.lora))[0] if opts.lora else "base"
    for number in range(opts.seed, opts.seed + opts.count):
        began = time.time()
        picture = maker(opts.prompt, negative_prompt=opts.negative,
                        num_inference_steps=opts.steps, guidance_scale=opts.guidance,
                        generator=backends.noise_source(number)).images[0]
        where = os.path.join(opts.dest, f"{label}-{number}.png")
        picture.save(where)
        print(f"{where} ({time.time() - began:.1f}s)")

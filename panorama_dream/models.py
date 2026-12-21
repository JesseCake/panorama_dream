"""Building Stable Diffusion 1.5 pipelines (diffusers layout) with an optional LoRA."""

import torch


def _build(kind, weights_dir, precision):
    from diffusers import DPMSolverMultistepScheduler
    built = kind.from_pretrained(weights_dir, variant="fp16", torch_dtype=precision,
                                 safety_checker=None, feature_extractor=None,
                                 requires_safety_checker=False)
    built.scheduler = DPMSolverMultistepScheduler.from_config(built.scheduler.config)
    return built


def _adapter_layers(tensors, prefix):
    return {name[len(prefix):].rsplit(".lora_", 1)[0] for name in tensors if name.startswith(prefix)}


def _layers_with_adapter(network):
    return sum(1 for mod in network.modules() if hasattr(mod, "lora_A") and len(mod.lora_A) > 0)


def _merge_style(built, style_file, amount):
    """Load the LoRA, confirm every layer in the file actually landed, then fold
    it into the base weights once (no per-step adapter cost, ~10% faster)."""
    if not style_file:
        return
    from . import lorafile
    tensors, header = lorafile.read(style_file)
    if not lorafile.strength_is_baked(header):
        print(f"note: {style_file} doesn't record its trained strength; if images look "
              f"washed out, run convert-lora on it or set lora_scale to alpha/rank (often 0.5)")
    built.load_lora_weights(tensors)
    for prefix, network in (("unet.", built.unet), ("text_encoder.", built.text_encoder)):
        wanted, landed = len(_adapter_layers(tensors, prefix)), _layers_with_adapter(network)
        if landed != wanted:
            raise SystemExit(f"{style_file}: only {landed} of {wanted} {prefix[:-1]} LoRA layers loaded")
    print(f"LoRA {style_file}: {len(_adapter_layers(tensors, 'unet.'))} UNet + "
          f"{len(_adapter_layers(tensors, 'text_encoder.'))} text-encoder layers in place")
    built.fuse_lora(lora_scale=amount)
    built.unload_lora_weights()  # drops the adapter modules, keeps the merged weights


def still_maker(weights_dir, backend, style_file=None, amount=1.0):
    from diffusers import StableDiffusionPipeline
    built = _build(StableDiffusionPipeline, weights_dir, backend.half)
    _merge_style(built, style_file, amount)
    return built.to(backend.target)


def painters(weights_dir, backend, style_file=None, amount=1.0):
    """Two pipelines over one set of weights: an inpainter that extends the
    surface at its leading edges, and an img2img pass that keeps it morphing."""
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionInpaintPipeline
    from diffusers.image_processor import VaeImageProcessor
    morpher = _build(StableDiffusionImg2ImgPipeline, weights_dir, backend.half)
    _merge_style(morpher, style_file, amount)
    morpher.to(backend.target)
    extender = StableDiffusionInpaintPipeline(**morpher.components, requires_safety_checker=False)
    # diffusers thresholds inpaint masks to pure black/white by default, which
    # would shrink a soft gradient to a hard sliver; keep the gradient
    extender.mask_processor = VaeImageProcessor(vae_scale_factor=extender.vae_scale_factor,
                                                do_normalize=False, do_binarize=False,
                                                do_convert_grayscale=True)
    for each in (morpher, extender):
        each.set_progress_bar_config(disable=True)
    return extender, morpher

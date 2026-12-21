"""Fetch the Stable Diffusion 1.5 weights (fp16, diffusers layout) from
Hugging Face into a local folder. Needs huggingface_hub but not torch, so it
works before or without a GPU setup. Re-running only fetches what's missing.
"""

import os

SOURCE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LICENCE_TEXT = "https://huggingface.co/spaces/CompVis/stable-diffusion-license"

# only what the pipelines here load: fp16 weights, configs and the tokenizer;
# the safety checker and full-precision copies (several GB more) are skipped
WANTED = ["model_index.json", "*/config.json", "*/*.txt", "*/*.json", "*/*fp16.safetensors"]
UNWANTED = ["safety_checker/*", "feature_extractor/*"]

# what a usable copy must contain afterwards
ESSENTIAL = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/vocab.json", "tokenizer/merges.txt",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
]


def gaps(folder):
    return [part for part in ESSENTIAL
            if not os.path.isfile(os.path.join(folder, part))
            or os.path.getsize(os.path.join(folder, part)) == 0]


def execute(opts):
    folder = opts.dest
    missing = gaps(folder)
    if not missing and not opts.refresh:
        print(f"{folder}: SD 1.5 already complete, nothing to fetch")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub is not installed: pip install -r requirements.txt")
    if opts.source == SOURCE:
        print("Stable Diffusion 1.5 is licensed under CreativeML OpenRAIL-M. Downloading it means")
        print("accepting that licence, including its use restrictions, which also apply to")
        print("anything you make with it or derive from it (such as a trained LoRA). Read it at:")
        print(f"  {LICENCE_TEXT}")
        print()
    else:
        print(f"note: check the licence of {opts.source} on Hugging Face before using it")
    print(f"fetching {opts.source} into {folder} (about 2 GB the first time)")
    snapshot_download(opts.source, local_dir=folder,
                      allow_patterns=WANTED, ignore_patterns=UNWANTED)
    missing = gaps(folder)
    if missing:
        raise SystemExit(f"download incomplete, still missing: {', '.join(missing)}; "
                         "run the command again to resume")
    size = sum(os.path.getsize(os.path.join(root, name))
               for root, _, names in os.walk(folder) for name in names
               if not os.path.relpath(root, folder).startswith(".cache"))
    print(f"{folder}: SD 1.5 complete ({size / 1e9:.1f} GB)")

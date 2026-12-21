"""Reading and writing LoRA files.

Files written here are "strength-baked": the LoRA scale (alpha / rank) is
multiplied into the lora_B weights, so any loader applies them at their trained
strength at scale 1.0. Loaders that can't find alpha assume alpha == rank,
which for rank 32 / alpha 16 doubles the effect and washes images out.

Every key uses PEFT naming (lora_A / lora_B) behind a "unet." or
"text_encoder." prefix, the layout diffusers' load_lora_weights reads.
"""

from safetensors import safe_open
from safetensors.torch import load_file as read_tensors
from safetensors.torch import save_file as write_tensors

BAKED_FLAG = "panorama_dream.strength_baked"

# diffusers-style suffixes some files use for some or all layers
_LEGACY_SUFFIXES = {".lora.down.weight": ".lora_A.weight", ".lora.up.weight": ".lora_B.weight",
                    ".lora_linear_layer.down.weight": ".lora_A.weight",
                    ".lora_linear_layer.up.weight": ".lora_B.weight"}


def unify_names(tensors):
    """Give every key PEFT naming. A file mixing both styles otherwise loads
    only its PEFT-named layers and quietly drops the others."""
    renamed = {}
    for name, tensor in tensors.items():
        for legacy, modern in _LEGACY_SUFFIXES.items():
            if name.endswith(legacy):
                name = name[: -len(legacy)] + modern
                break
        renamed[name] = tensor
    return renamed


def write(target, groups_by_prefix, rank, alpha, extra=None):
    """groups_by_prefix: {"unet": tensors, "text_encoder": tensors}, keys unprefixed."""
    factor = alpha / rank
    flat = {}
    for prefix, tensors in groups_by_prefix.items():
        for name, tensor in tensors.items():
            if not name.endswith((".lora_A.weight", ".lora_B.weight")):
                raise SystemExit(f"unexpected LoRA key name, refusing to write: {name}")
            tensor = tensor.detach().cpu().float().contiguous()
            flat[f"{prefix}.{name}"] = tensor * factor if name.endswith(".lora_B.weight") else tensor
    header = {BAKED_FLAG: "1", "rank": str(rank), "alpha": str(alpha)}
    header.update({key: str(val) for key, val in (extra or {}).items()})
    write_tensors(flat, target, metadata=header)


def read(source):
    """Returns (tensors with unified names, header metadata)."""
    with safe_open(source, "pt") as handle:
        header = handle.metadata() or {}
    return unify_names(read_tensors(source)), header


def strength_is_baked(header):
    return header.get(BAKED_FLAG) == "1"


def convert(source, target, alpha, rank=None):
    """Rewrite an older LoRA file (mixed naming, alpha not applied) in this
    project's layout. Rank is taken from the weights unless given."""
    tensors, header = read(source)
    if strength_is_baked(header):
        raise SystemExit(f"{source} is already in panorama-dream layout")
    if rank is None:
        found = {tensor.shape[0] for name, tensor in tensors.items() if name.endswith(".lora_A.weight")}
        if len(found) != 1:
            raise SystemExit(f"mixed ranks {sorted(found)}: pass --rank")
        rank = found.pop()
    grouped = {}
    for name, tensor in tensors.items():
        prefix, remainder = name.split(".", 1)
        grouped.setdefault(prefix, {})[remainder] = tensor
    write(target, grouped, rank, alpha, {"converted_from": source})
    print(f"{target}: {len(tensors)} tensors, rank {rank}, alpha {alpha} "
          f"(strength x{alpha / rank:g} baked in)")

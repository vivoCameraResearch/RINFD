#!/usr/bin/env python3
"""
SOTA Inference & Benchmark Generation Script for RINFD SDXL (4-NFE LoRA).
Supports direct out-of-the-box loading of pre-merged 5-node Polyak-Ruppert
checkpoints (ckpt_model_swa5.pth, auto-detecting lora_rank & lora_alpha),
automatic single-pass function-space merging across [B/3, B] post-warmup
checkpoints via --run_dir, single-GPU or multi-GPU (torchrun) execution,
and COCO-5K / GenEval / both generation.
"""

import argparse
import glob
import json
import os
import pickle
import random
import re
import time
from typing import Optional

import numpy as np
import torch
from diffusers import LCMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer

LORA_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out",
    "ff.net.0.proj", "ff.net.2", "conv1", "conv2", "conv_shortcut",
    "downsamplers.0.conv", "upsamplers.0.conv", "time_emb_proj",
]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _resolve_single_ckpt_rank_alpha(
    pkg,
    lora_state: dict,
    default_rank: int,
    default_alpha: Optional[int],
    peft_default_alpha: int = 64,
    ckpt_path: str = "",
):
    if isinstance(pkg, dict) and "lora_rank" in pkg and pkg["lora_rank"] is not None:
        eff_rank = int(pkg["lora_rank"])
        if "lora_alpha" in pkg and pkg["lora_alpha"] is not None:
            eff_alpha = int(pkg["lora_alpha"])
        else:
            base_r = int(pkg.get("base_lora_rank", default_rank))
            base_a = int(
                default_alpha
                if default_alpha is not None
                else pkg.get("base_lora_alpha", peft_default_alpha)
            )
            eff_alpha = int(round(base_a * (eff_rank / float(base_r))))
    else:
        inferred_rank = None
        for k, v in lora_state.items():
            if isinstance(k, str) and "lora_A" in k and isinstance(v, torch.Tensor):
                inferred_rank = int(v.shape[0])
                break
        spec_alpha = None
        if isinstance(pkg, dict) and isinstance(pkg.get("spec"), dict):
            spec_alpha = pkg["spec"].get("lora_alpha")
        if inferred_rank is not None and inferred_rank != default_rank:
            eff_rank = inferred_rank
            base_a = int(
                default_alpha
                if default_alpha is not None
                else (spec_alpha if spec_alpha is not None else peft_default_alpha)
            )
            eff_alpha = int(round(base_a * (eff_rank / float(default_rank))))
        else:
            eff_rank = default_rank
            if default_alpha is not None:
                eff_alpha = int(default_alpha)
            elif spec_alpha is not None:
                eff_alpha = int(spec_alpha)
            else:
                eff_alpha = int(peft_default_alpha)

    if isinstance(pkg, dict) and pkg.get("ergodic_swa"):
        print(
            f"[SDXL Ergodic-SWA] Loaded pre-merged {pkg.get('ergodic_num_nodes')}-node "
            f"checkpoint {ckpt_path} (iters={pkg.get('ergodic_iters')}, "
            f"rank={eff_rank}, alpha={eff_alpha})"
        )
    return eff_rank, eff_alpha


def _resolve_ergodic_checkpoints(
    checkpoint_arg: Optional[str],
    run_dir: Optional[str],
    iters_arg: Optional[str],
    tail_start_fraction: float = 1.0 / 3.0,
    num_ergodic_nodes: int = 5,
) -> list:
    if checkpoint_arg:
        paths = [p.strip() for p in checkpoint_arg.split(",") if p.strip()]
        for p in paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Checkpoint not found: {p}")
        return paths
    if not run_dir:
        raise ValueError("Must provide either --checkpoint or --run_dir.")
    if iters_arg:
        iters = [int(x.strip()) for x in iters_arg.split(",") if x.strip()]
        paths = [os.path.join(run_dir, f"ckpt_model_{it}.pth") for it in iters]
        for p in paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Checkpoint not found: {p}")
        return paths

    found = []
    for p in glob.glob(os.path.join(run_dir, "ckpt_model_*.pth")):
        m = re.fullmatch(r"ckpt_model_(\d+)\.pth", os.path.basename(p))
        if m:
            found.append((int(m.group(1)), p))
    if not found:
        swa_fallback = os.path.join(run_dir, "ckpt_model_swa5.pth")
        if os.path.exists(swa_fallback):
            print(f"[SDXL Ergodic-SWA] Using pre-merged checkpoint {swa_fallback}")
            return [swa_fallback]
        raise FileNotFoundError(f"No ckpt_model_*.pth found in {run_dir}")
    found.sort(key=lambda x: x[0])
    max_iter = found[-1][0]
    min_tail_iter = int(round(max_iter * tail_start_fraction))
    tail = [(it, p) for it, p in found if it >= min_tail_iter]
    if not tail:
        tail = [found[-1]]
    if num_ergodic_nodes > 0 and len(tail) > num_ergodic_nodes:
        idxs = np.linspace(0, len(tail) - 1, num_ergodic_nodes)
        chosen = []
        used = set()
        for idx in np.round(idxs).astype(int):
            if idx not in used:
                used.add(idx)
                chosen.append(tail[idx])
        tail = chosen
    print(
        f"[SDXL Ergodic-SWA] Auto-selected {len(tail)} post-warmup checkpoints from {run_dir} "
        f"(max_iter={max_iter}, tail>={min_tail_iter}): {[it for it, _ in tail]}"
    )
    return [p for _, p in tail]


def _copy_sdxl_lora_state(peft_unet, lora_state: dict):
    matched = 0
    short_lookup = {
        k.replace("base_model.model.", "").replace(".default.", "."): v
        for k, v in lora_state.items()
    }
    with torch.no_grad():
        for name, param in peft_unet.named_parameters():
            if "lora_" in name:
                if name in lora_state:
                    param.copy_(lora_state[name].to(dtype=param.dtype))
                    matched += 1
                else:
                    short = name.replace("base_model.model.", "").replace(".default.", ".")
                    if short in short_lookup:
                        param.copy_(short_lookup[short].to(dtype=param.dtype))
                        matched += 1
    expected = sum(1 for n, _ in peft_unet.named_parameters() if "lora_" in n)
    if matched != expected:
        raise RuntimeError(f"Matched {matched}/{expected} SDXL LoRA tensors.")


def build_ergodic_sdxl_unet(
    sdxl_ckpt: str,
    ckpt_paths: list,
    rank: int = 64,
    alpha: Optional[int] = 64,
    dtype=torch.bfloat16,
):
    """Single-pass function-space Polyak-Ruppert merge: W_0 + (1/K) * sum_k DeltaW_k."""
    unet = UNet2DConditionModel.from_pretrained(sdxl_ckpt, subfolder="unet", torch_dtype=torch.float32)
    k_count = len(ckpt_paths)

    if k_count == 1:
        pkg = _torch_load(ckpt_paths[0])
        lora_state = pkg.get("online", pkg.get("model", pkg)) if isinstance(pkg, dict) else pkg
        eff_rank, eff_alpha = _resolve_single_ckpt_rank_alpha(
            pkg, lora_state, rank, alpha, peft_default_alpha=64, ckpt_path=ckpt_paths[0]
        )
        lcfg = LoraConfig(
            r=eff_rank,
            lora_alpha=eff_alpha,
            target_modules=LORA_TARGET_MODULES,
            init_lora_weights=True,
        )
        pu = get_peft_model(unet, lcfg)
        _copy_sdxl_lora_state(pu, lora_state)
        return pu.merge_and_unload().to(dtype=dtype).eval()

    eff_alpha = 64 if alpha is None else int(alpha)
    lcfg = LoraConfig(r=rank, lora_alpha=eff_alpha, target_modules=LORA_TARGET_MODULES, init_lora_weights=True)
    pu = get_peft_model(unet, lcfg)
    lora_modules = [m for m in pu.modules() if isinstance(m, LoraLayer)]
    base_weights_fp32 = {id(m): m.get_base_layer().weight.data.float().clone() for m in lora_modules}
    accum_deltas = {
        id(m): torch.zeros_like(m.get_base_layer().weight.data, dtype=torch.float32)
        for m in lora_modules
    }
    for idx, cp in enumerate(ckpt_paths):
        print(f"[SDXL Ergodic-SWA] ({idx+1}/{k_count}) Accumulating delta from {cp}")
        pkg = _torch_load(cp)
        lora_state = pkg.get("online", pkg.get("model", pkg)) if isinstance(pkg, dict) else pkg
        _copy_sdxl_lora_state(pu, lora_state)
        with torch.no_grad():
            for m in lora_modules:
                adapter = m.active_adapters[0] if hasattr(m, "active_adapters") else "default"
                delta = m.get_delta_weight(adapter).float().cpu()
                accum_deltas[id(m)].add_(delta, alpha=1.0 / float(k_count))

    with torch.no_grad():
        for m in lora_modules:
            m.get_base_layer().weight.data.copy_(base_weights_fp32[id(m)] + accum_deltas[id(m)])
    del base_weights_fp32, accum_deltas
    return pu.unload().to(dtype=dtype).eval()


def load_prompts(path: str, start_idx: int = 0, num_prompts: int = -1):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pkl":
        with open(path, "rb") as f:
            raw = pickle.load(f)
        prompts = [r["prompt"] if isinstance(r, dict) else str(r) for r in raw]
    else:
        with open(path, "r", encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip()]
    return prompts[start_idx:] if num_prompts < 0 else prompts[start_idx: start_idx + num_prompts]


def main():
    parser = argparse.ArgumentParser(description="SOTA SDXL 4-NFE Ergodic Inference (COCO-5K & GenEval)")
    parser.add_argument("--sdxl_ckpt", type=str, required=True, help="Path to pretrained SDXL base directory.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Single ckpt (e.g. ckpt_model_swa5.pth) or comma-separated ckpts.")
    parser.add_argument("--run_dir", type=str, default=None, help="Training save_path for auto [B/3, B] 5-node merge.")
    parser.add_argument("--iters", type=str, default=None, help="Optional comma-separated iters under --run_dir.")
    parser.add_argument("--tail_start_fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--num_ergodic_nodes", type=int, default=5)
    parser.add_argument("--save_merged_pt", type=str, default=None)
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA alpha (auto-detected from checkpoint; default 64 for SDXL).")
    parser.add_argument("--benchmark", type=str, default="coco5k", choices=["coco5k", "geneval", "both"])
    parser.add_argument("--prompts_file", type=str, default="datasets/coco2017/prompts.pkl")
    parser.add_argument("--geneval_metadata", type=str, default="geneval/prompts/evaluation_metadata.jsonl")
    parser.add_argument("--geneval_output_dir", type=str, default=None)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--num_prompts", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--folder_name", type=str, default="rinfd_sdxl_sota")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device)
    seed_everything(args.seed)

    ckpt_paths = _resolve_ergodic_checkpoints(
        args.checkpoint, args.run_dir, args.iters, args.tail_start_fraction, args.num_ergodic_nodes
    )
    unet = build_ergodic_sdxl_unet(args.sdxl_ckpt, ckpt_paths, args.lora_rank, args.lora_alpha, dtype=torch.bfloat16)
    if args.save_merged_pt and rank == 0:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_merged_pt)), exist_ok=True)
        torch.save({k: v.cpu() for k, v in unet.state_dict().items()}, args.save_merged_pt)
        print(f"[SDXL-SOTA] Saved merged ergodic UNet to {args.save_merged_pt}")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.sdxl_ckpt, unet=unet.to(device), torch_dtype=torch.bfloat16, use_safetensors=True
    ).to(device)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    save_dir = os.path.join(args.output_dir, args.folder_name)
    geneval_dir = args.geneval_output_dir or os.path.join(args.output_dir, f"{args.folder_name}_geneval")

    if args.benchmark in ("coco5k", "both"):
        os.makedirs(save_dir, exist_ok=True)
        prompts_all = load_prompts(args.prompts_file, args.start_idx, args.num_prompts)
        total_n = len(prompts_all)
        per_rank = (total_n + world_size - 1) // world_size
        r_start = rank * per_rank
        r_end = min(total_n, r_start + per_rank)
        print(f"[SDXL-SOTA Rank {rank}/{world_size}] COCO-5K shard [{args.start_idx + r_start}:{args.start_idx + r_end})")
        t0 = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(r_start, r_end, args.batch_size):
                j = min(i + args.batch_size, r_end)
                g_idxs = [args.start_idx + k for k in range(i, j)]
                if all(os.path.exists(os.path.join(save_dir, f"{gi:04d}.png")) for gi in g_idxs):
                    continue
                gen = [torch.Generator(device=device).manual_seed(args.seed + gi) for gi in g_idxs]
                imgs = pipe(prompts_all[i:j], num_inference_steps=4, guidance_scale=0.0, generator=gen).images
                for gi, im in zip(g_idxs, imgs):
                    im.save(os.path.join(save_dir, f"{gi:04d}.png"), "PNG")
                if ((j - r_start) % 200 == 0) or j == r_end:
                    print(f"[Rank {rank}] COCO-5K {j - r_start}/{r_end - r_start} ({time.time()-t0:.1f}s)")

    if args.benchmark in ("geneval", "both"):
        os.makedirs(geneval_dir, exist_ok=True)
        with open(args.geneval_metadata, "r", encoding="utf-8") as mf:
            geneval_metas = [json.loads(ln) for ln in mf if ln.strip()]
        total_ge = len(geneval_metas)
        per_rank_ge = (total_ge + world_size - 1) // world_size
        ge_start = rank * per_rank_ge
        ge_end = min(total_ge, ge_start + per_rank_ge)
        print(f"[SDXL-SOTA Rank {rank}/{world_size}] GenEval shard [{ge_start}:{ge_end}) -> {geneval_dir}")
        seed_everything(args.seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for idx, meta in enumerate(geneval_metas):
                if idx < ge_start or idx >= ge_end:
                    _ = torch.randn((4, 4, 128, 128), device=device, dtype=torch.bfloat16)
                    continue
                sub = os.path.join(geneval_dir, f"{idx:05d}")
                sdir = os.path.join(sub, "samples")
                if all(os.path.exists(os.path.join(sdir, f"{si:04d}.png")) for si in range(4)):
                    _ = torch.randn((4, 4, 128, 128), device=device, dtype=torch.bfloat16)
                    continue
                os.makedirs(sdir, exist_ok=True)
                with open(os.path.join(sub, "metadata.jsonl"), "w", encoding="utf-8") as fm:
                    fm.write(json.dumps(meta) + "\n")
                imgs4 = pipe([meta["prompt"]] * 4, num_inference_steps=4, guidance_scale=0.0).images
                for si, im_g in enumerate(imgs4):
                    im_g.save(os.path.join(sdir, f"{si:04d}.png"), "PNG")
                if ((idx - ge_start + 1) % 50 == 0) or (idx + 1 == ge_end):
                    print(f"[Rank {rank}] GenEval {idx - ge_start + 1}/{ge_end - ge_start} prompts done")


if __name__ == "__main__":
    main()

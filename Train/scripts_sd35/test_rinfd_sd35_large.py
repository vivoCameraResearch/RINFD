"""
Inference script for RINFD SD3.5 Large trained in **LoRA** mode.

Supports direct out-of-the-box loading of pre-merged 5-node Polyak-Ruppert
checkpoints (ckpt_model_swa5.pth, auto-detecting lora_rank & lora_alpha),
automatic single-pass function-space merging across [B/3, B] post-warmup
checkpoints via --run_dir, single-GPU or multi-GPU (torchrun) execution,
and COCO-5K / GenEval / both generation.

Sampling recipe is preserved (FlowMatchEulerX0Scheduler, 4 steps,
sigmas=[1.0, 0.9, 0.75, 0.5], guidance_scale=0.0).
"""

from diffusers import StableDiffusion3Pipeline, SD3Transformer2DModel
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput
import torch
import argparse
from torch.utils.data import Dataset
import numpy as np
import random
import os
import time
from typing import Union, Optional, Tuple
import pickle

import glob
import json
import re
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.tuners.lora import LoraLayer


LORA_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "to_out.0",
    "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
    "ff.net.0.proj", "ff.net.2",
    "ff_context.net.0.proj", "ff_context.net.2",
    "norm1.linear", "norm1_context.linear",
    "context_embedder",
]


class FlowMatchEulerX0Scheduler(FlowMatchEulerDiscreteScheduler):
    """Custom scheduler for Flow Matching with x0 prediction."""
    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
    ) -> Union[FlowMatchEulerDiscreteSchedulerOutput, Tuple]:
        if self.step_index is None:
            self._init_step_index(timestep)

        sample = sample.to(torch.float32)

        sigma = self.sigmas[self.step_index]
        sigma_next = self.sigmas[self.step_index + 1]

        x0 = sample - sigma * model_output

        noise = torch.randn_like(sample)
        prev_sample = (1 - sigma_next) * x0 + sigma_next * noise

        prev_sample = prev_sample.to(model_output.dtype)
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)

        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)


class PromptDataset(Dataset):
    def __init__(self, path, start_idx, num_prompts):
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pkl":
            with open(path, "rb") as f:
                prompts = pickle.load(f)
            if not isinstance(prompts, list):
                raise TypeError(
                    f"Expected the pickle file '{path}' to contain a list of "
                    f"prompts, but got {type(prompts).__name__}."
                )
            normalized = []
            for i, p in enumerate(prompts):
                if isinstance(p, str):
                    normalized.append(p)
                elif isinstance(p, dict) and "prompt" in p and isinstance(p["prompt"], str):
                    normalized.append(p["prompt"])
                else:
                    raise TypeError(
                        f"Prompt at index {i} in '{path}' is not a string "
                        f"(got {type(p).__name__})."
                    )
            prompts = normalized
        else:
            with open(path, "r", encoding="utf-8") as f:
                prompts = [line.strip() for line in f.readlines()]
            prompts = [p for p in prompts if p]

        if num_prompts is None or num_prompts < 0:
            self.prompts = prompts[start_idx:]
        else:
            self.prompts = prompts[start_idx:start_idx + num_prompts]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_dtype(name: str) -> torch.dtype:
    name = name.lower()
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(f"Unknown dtype: {name}")


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _strip_module_prefix(state_dict: dict) -> dict:
    if not isinstance(state_dict, dict):
        return state_dict
    if not any(isinstance(k, str) and k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {
        (k[len("module."):] if isinstance(k, str) and k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _looks_like_state_dict(d) -> bool:
    if not isinstance(d, dict) or not d:
        return False
    sample = list(d.values())[:8]
    return sum(1 for v in sample if isinstance(v, torch.Tensor)) >= max(1, len(sample) // 2)


def _extract_package_and_sd(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        from safetensors.torch import load_file
        return None, _strip_module_prefix(load_file(path, device="cpu"))
    obj = _torch_load(path)
    sd = None
    if isinstance(obj, dict):
        for k in ("generator_lora_peft", "model", "online", "ema_model", "state_dict", "module"):
            if k in obj and isinstance(obj[k], dict) and _looks_like_state_dict(obj[k]):
                sd = obj[k]
                break
        if sd is None and _looks_like_state_dict(obj):
            sd = obj
    if sd is None:
        sd = obj
    return obj, _strip_module_prefix(sd)


def _load_StateDict_for_peft(path: str) -> dict:
    _, sd = _extract_package_and_sd(path)
    return sd


def _resolve_single_ckpt_rank_alpha(
    pkg,
    lora_state: dict,
    default_rank: int,
    default_alpha: Optional[int],
    peft_default_alpha: int = 8,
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
        if isinstance(pkg, dict) and isinstance(pkg.get("refiner_spec"), dict):
            spec_alpha = pkg["refiner_spec"].get("lora_alpha")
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
            f"[Ergodic-SWA] Loaded pre-merged {pkg.get('ergodic_num_nodes')}-node "
            f"checkpoint {ckpt_path} (iters={pkg.get('ergodic_iters')}, "
            f"rank={eff_rank}, alpha={eff_alpha})"
        )
    return eff_rank, eff_alpha


def _is_lora_state_dict(state_dict: dict) -> bool:
    if not isinstance(state_dict, dict) or not state_dict:
        return False
    lora_markers = ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B")
    keys = [k for k in state_dict.keys() if isinstance(k, str)]
    if not keys:
        return False
    n_lora = sum(1 for k in keys if any(m in k for m in lora_markers))
    if n_lora == 0:
        return False
    if n_lora * 2 >= len(keys):
        return True
    if all(k.startswith("base_model.model.") for k in keys):
        return True
    return False


def _build_lora_config(rank: int, alpha) -> LoraConfig:
    kwargs = dict(
        r=rank,
        init_lora_weights="gaussian",
        target_modules=LORA_TARGET_MODULES,
    )
    if alpha is not None:
        kwargs["lora_alpha"] = alpha
    return LoraConfig(**kwargs)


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
            print(f"[Ergodic-SWA] Using pre-merged checkpoint {swa_fallback}")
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
        f"[Ergodic-SWA] Auto-selected {len(tail)} post-warmup checkpoints from {run_dir} "
        f"(max_iter={max_iter}, tail>={min_tail_iter}): {[it for it, _ in tail]}"
    )
    return [p for _, p in tail]


def _merge_ergodic_loras_into_transformer(
    transformer, ckpt_paths: list, lora_config: LoraConfig, preloaded_first_sd: Optional[dict] = None
):
    """Exact single-pass function-space Polyak-Ruppert average in FP32."""
    k_count = len(ckpt_paths)
    if k_count == 1:
        sd = preloaded_first_sd if preloaded_first_sd is not None else _load_StateDict_for_peft(ckpt_paths[0])
        pt = _load_lora_into_transformer(transformer, sd, lora_config)
        return pt.merge_and_unload()

    for param in transformer.parameters():
        param.data = param.data.float()
    peft_transformer = get_peft_model(transformer, lora_config)
    lora_modules = [m for m in peft_transformer.modules() if isinstance(m, LoraLayer)]
    base_weights_fp32 = {
        id(m): m.get_base_layer().weight.data.float().clone() for m in lora_modules
    }
    accum_deltas = {
        id(m): torch.zeros_like(m.get_base_layer().weight.data, dtype=torch.float32)
        for m in lora_modules
    }

    for idx, cp in enumerate(ckpt_paths):
        print(f"[Ergodic-SWA] ({idx+1}/{k_count}) Accumulating delta from {cp}")
        sd = preloaded_first_sd if (idx == 0 and preloaded_first_sd is not None) else _load_StateDict_for_peft(cp)
        res = set_peft_model_state_dict(peft_transformer, sd)
        if res is not None and hasattr(res, "missing_keys"):
            miss = [k for k in res.missing_keys if "lora_" in k]
            if miss:
                raise RuntimeError(f"Missing LoRA keys in {cp}: {miss[:5]}")
        with torch.no_grad():
            for m in lora_modules:
                adapter = m.active_adapters[0] if hasattr(m, "active_adapters") else "default"
                delta = m.get_delta_weight(adapter).float().cpu()
                accum_deltas[id(m)].add_(delta, alpha=1.0 / float(k_count))

    with torch.no_grad():
        for m in lora_modules:
            m.get_base_layer().weight.data.copy_(base_weights_fp32[id(m)] + accum_deltas[id(m)])

    del base_weights_fp32, accum_deltas
    return peft_transformer.unload()


def _load_lora_into_transformer(transformer, lora_state_dict: dict, lora_config: LoraConfig):
    peft_transformer = get_peft_model(transformer, lora_config)
    load_result = set_peft_model_state_dict(peft_transformer, lora_state_dict)
    if load_result is not None and hasattr(load_result, "missing_keys"):
        missing = list(load_result.missing_keys)
        unexpected = list(load_result.unexpected_keys)
        adapter_missing = [k for k in missing if "lora_" in k]
        print(
            f"[SD35-SOTA-LoRA] adapter missing keys ({len(adapter_missing)}): "
            f"{adapter_missing[:5]}{' ...' if len(adapter_missing) > 5 else ''}"
        )
        print(
            f"[SD35-SOTA-LoRA] unexpected keys ({len(unexpected)}): "
            f"{unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}"
        )
    return peft_transformer


if __name__ == "__main__":
    seed_everything(42)
    parser = argparse.ArgumentParser(
        description="Inference script for RINFD SD3.5 Large trained in LoRA mode."
    )
    parser.add_argument("--sd35_ckpt", type=str, required=True,
                        help="Path to SD3.5 Large checkpoint directory.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Single checkpoint path (e.g. ckpt_model_swa5.pth) OR comma-separated list of K checkpoints.")
    parser.add_argument("--run_dir", type=str, default=None,
                        help="Training save directory for automatic post-warmup checkpoint averaging.")
    parser.add_argument("--iters", type=str, default=None,
                        help="Optional comma-separated iteration numbers under --run_dir.")
    parser.add_argument("--tail_start_fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--num_ergodic_nodes", type=int, default=5)
    parser.add_argument("--save_merged_pt", type=str, default=None)
    parser.add_argument("--transformer_config", type=str, default=None)
    parser.add_argument("--lora_rank", type=int, default=64,
                        help="Base LoRA rank used during training (auto-detected from checkpoint metadata).")
    parser.add_argument("--lora_alpha", type=int, default=None,
                        help="LoRA alpha used during training (auto-detected from checkpoint metadata; PEFT default: 8).")
    parser.add_argument("--no_merge", action="store_true")
    parser.add_argument("--prompts_file", type=str, default="datasets/coco2017/prompts.pkl")
    parser.add_argument("--benchmark", type=str, default="coco5k",
                        choices=["coco5k", "geneval", "both"])
    parser.add_argument("--geneval_metadata", type=str,
                        default="geneval/prompts/evaluation_metadata.jsonl")
    parser.add_argument("--geneval_output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--num_prompts", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--folder_name", type=str, default="rinfd_sd35_large_sota")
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

    dtype = _resolve_dtype(args.dtype)
    if device.type != "cuda":
        raise ValueError(f"--device must be a CUDA device, got '{device}'.")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    save_folder = os.path.join(args.output_dir, args.folder_name)
    if args.benchmark in ("coco5k", "both"):
        os.makedirs(save_folder, exist_ok=True)
    geneval_dir = args.geneval_output_dir or os.path.join(args.output_dir, f"{args.folder_name}_geneval")
    if args.benchmark in ("geneval", "both"):
        os.makedirs(geneval_dir, exist_ok=True)

    # 1) Load base transformer with pretrained weights (FP32 when merging for exact algebra)
    if args.transformer_config:
        transformer_config_path = args.transformer_config
    else:
        transformer_config_path = os.path.join(args.sd35_ckpt, "transformer", "config.json")

    print(f"[SD35-SOTA-LoRA] using transformer_config = {transformer_config_path}")
    print(f"[SD35-SOTA-LoRA] loading base transformer from {args.sd35_ckpt}/transformer")

    from safetensors.torch import load_file as safetensors_load_file

    config = SD3Transformer2DModel.load_config(transformer_config_path)
    transformer = SD3Transformer2DModel.from_config(config)

    safetensors_files = glob.glob(os.path.join(args.sd35_ckpt, "transformer", "*.safetensors"))
    if safetensors_files:
        base_state_dict = {}
        for sf in sorted(safetensors_files):
            print(f"[SD35-SOTA-LoRA] loading shard: {os.path.basename(sf)}")
            shard_sd = safetensors_load_file(sf, device="cpu")
            base_state_dict.update(shard_sd)
        m, u = transformer.load_state_dict(base_state_dict, strict=False)
        print(f"[SD35-SOTA-LoRA] base weights loaded: {len(m)} missing, {len(u)} unexpected keys")
        del base_state_dict
    else:
        transformer = SD3Transformer2DModel.from_pretrained(
            args.sd35_ckpt,
            subfolder="transformer",
            torch_dtype=dtype if args.no_merge else torch.float32,
        )

    # 2) Resolve 1 (e.g. ckpt_model_swa5.pth) or K checkpoints and merge in FP32
    ckpt_paths = _resolve_ergodic_checkpoints(
        args.checkpoint,
        args.run_dir,
        args.iters,
        tail_start_fraction=args.tail_start_fraction,
        num_ergodic_nodes=args.num_ergodic_nodes,
    )
    first_pkg, first_sd = _extract_package_and_sd(ckpt_paths[0])

    if _is_lora_state_dict(first_sd):
        if len(ckpt_paths) == 1:
            eff_rank, eff_alpha = _resolve_single_ckpt_rank_alpha(
                first_pkg, first_sd, args.lora_rank, args.lora_alpha, peft_default_alpha=8, ckpt_path=ckpt_paths[0]
            )
            lora_config = _build_lora_config(eff_rank, eff_alpha)
            if args.no_merge:
                print(f"[SD35-SOTA-LoRA] Single checkpoint with --no_merge: {ckpt_paths[0]}")
                transformer = _load_lora_into_transformer(transformer, first_sd, lora_config)
            else:
                print(f"[SD35-SOTA-LoRA] Merging single checkpoint in FP32: {ckpt_paths[0]} (r={eff_rank}, alpha={eff_alpha})")
                transformer = _merge_ergodic_loras_into_transformer(
                    transformer, ckpt_paths, lora_config, preloaded_first_sd=first_sd
                )
        else:
            lora_config = _build_lora_config(args.lora_rank, args.lora_alpha)
            print(f"[SD35-SOTA-LoRA] Merging {len(ckpt_paths)} checkpoint(s) in function space...")
            transformer = _merge_ergodic_loras_into_transformer(
                transformer, ckpt_paths, lora_config, preloaded_first_sd=first_sd
            )
    else:
        if len(ckpt_paths) > 1:
            raise ValueError("Multi-checkpoint averaging expects LoRA checkpoints.")
        print("[SD35-SOTA-LoRA] Loading full transformer state_dict(strict=False).")
        m, u = transformer.load_state_dict(first_sd, strict=False)
        print(f"[SD35-SOTA-LoRA] missing ({len(m)}), unexpected ({len(u)})")

    transformer = transformer.to(dtype)
    transformer.eval()
    if args.save_merged_pt and rank == 0:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_merged_pt)), exist_ok=True)
        torch.save({k: v.cpu() for k, v in transformer.state_dict().items()}, args.save_merged_pt)
        print(f"[SD35-SOTA-LoRA] Saved merged ergodic transformer to {args.save_merged_pt}")

    # 3) Build pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.sd35_ckpt,
        transformer=transformer,
        torch_dtype=dtype,
    )
    pipe.scheduler = FlowMatchEulerX0Scheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()

    autocast_enabled = (dtype != torch.float32)

    # 4) COCO-5K generation
    if args.benchmark in ("coco5k", "both"):
        prompts_path = (
            args.prompts_file
            if os.path.isabs(args.prompts_file) or os.path.exists(args.prompts_file)
            else os.path.join(project_root, args.prompts_file)
        )
        full_ds = PromptDataset(prompts_path, args.start_idx, args.num_prompts)
        total_n = len(full_ds)
        per_rank = (total_n + world_size - 1) // world_size
        r_start = rank * per_rank
        r_end = min(total_n, r_start + per_rank)
        print(f"[SD35-SOTA Rank {rank}/{world_size}] COCO-5K shard [{args.start_idx + r_start}:{args.start_idx + r_end})")
        seed_everything(args.seed + rank * 10000)
        total_times = 0.0
        n_batches = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=autocast_enabled):
            for local_i in range(r_start, r_end, args.batch_size):
                local_j = min(local_i + args.batch_size, r_end)
                global_indices = [args.start_idx + k for k in range(local_i, local_j)]
                if all(os.path.exists(os.path.join(save_folder, f"{gi:04d}.png")) for gi in global_indices):
                    continue
                if world_size > 1:
                    seed_everything(args.seed + global_indices[0])
                batch_prompts = [full_ds[k] for k in range(local_i, local_j)]
                start_time = time.time()
                images = pipe(
                    batch_prompts,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    sigmas=[1.0, 0.9, 0.75, 0.5],
                ).images
                cur_time = time.time() - start_time
                total_times += cur_time
                n_batches += 1
                if n_batches % 25 == 0 or local_j == r_end:
                    print(f"[Rank {rank}] COCO {local_j - r_start}/{r_end - r_start}: avg={total_times/n_batches:.2f}s/batch")
                for gi, img in zip(global_indices, images):
                    img.save(os.path.join(save_folder, f"{gi:04d}.png"), "PNG")

    # 5) Official GenEval generation (553 prompts x 4 images = 2,212 PNGs + metadata.jsonl)
    if args.benchmark in ("geneval", "both"):
        with open(args.geneval_metadata, "r", encoding="utf-8") as mf:
            geneval_metas = [json.loads(ln) for ln in mf if ln.strip()]
        total_ge = len(geneval_metas)
        per_rank_ge = (total_ge + world_size - 1) // world_size
        ge_start = rank * per_rank_ge
        ge_end = min(total_ge, ge_start + per_rank_ge)
        print(f"[SD35-SOTA Rank {rank}/{world_size}] GenEval shard [{ge_start}:{ge_end}) -> {geneval_dir}")
        seed_everything(args.seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=autocast_enabled):
            for idx in range(ge_start, ge_end):
                meta = geneval_metas[idx]
                sub = os.path.join(geneval_dir, f"{idx:05d}")
                sdir = os.path.join(sub, "samples")
                if all(os.path.exists(os.path.join(sdir, f"{si:04d}.png")) for si in range(4)):
                    continue
                os.makedirs(sdir, exist_ok=True)
                with open(os.path.join(sub, "metadata.jsonl"), "w", encoding="utf-8") as fm:
                    fm.write(json.dumps(meta) + "\n")
                seed_everything(args.seed + idx)
                imgs4 = pipe(
                    [meta["prompt"]] * 4,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    sigmas=[1.0, 0.9, 0.75, 0.5],
                ).images
                for si, im_g in enumerate(imgs4):
                    im_g.save(os.path.join(sdir, f"{si:04d}.png"), "PNG")
                if ((idx - ge_start + 1) % 25 == 0) or (idx + 1 == ge_end):
                    print(f"[Rank {rank}] GenEval {idx - ge_start + 1}/{ge_end - ge_start} prompts done")

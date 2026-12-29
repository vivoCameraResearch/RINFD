"""Experiment A: held-out bridge-regression diagnostics for the R_real adapter.

What this script supports:
  * On a held-out slice of real image-text pairs, rebuild the exact T2D
    training construction: teacher reconstruction z_T = D_T^w(y_s^r),
    displacement Delta = z_r - z_T, and bridge queries
    y_t = alpha_t (z_T + a * Delta) + sigma_t * noise at bridge positions
    a in {0, 0.5, 1} and query timesteps {low, mid, high}.
  * Evaluate the trained correction adapter r_psi (bridge and/or a=0
    checkpoints) plus an untrained reference r_init = D_base^1 - D_T^w
    on *identical* queries and targets, and report per-cell
    NMSE = sum ||r - Delta||^2 / (sum ||Delta||^2 + eps) and the mean
    cosine between the predicted and target directions.

What it does NOT prove:
  * It cannot by itself certify that the correction is right on student
    queries (no ground truth there) -- pair it with the student-query
    diagnostics script.
  * At a = 1 the regression target is still the FULL Delta, not zero.
    Do not read "residual at the real endpoint" as a correctness signal.

The holdout is approximate: training consumed shuffled epochs of the same
LMDB.  Use --skip/--count to pick a slice and report the choice honestly.


python scripts_sdxl/diag_t2d_heldout_bridge.py   --config configs/sdxl/sdxl_senseflow.yaml   --adapter-bridge path_to_model_data/save/sdxl_lora_refiner_0903_full_cfg/ckpt_lora_real_9000.pth   --adapter-a0 path_to_model_data/save/sdxl_
lora_refiner_0904_a0/ckpt_lora_real_9000.pth   --include-init --num-samples 256 --num-noise 3
   --output-dir path_to_output_dir
"""

import argparse
import json
import os
import os.path as osp
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from diffusers import DDIMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, default_collate
from transformers import AutoTokenizer

_REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from senseflow.data.senseflow_dataset import SDImageDatasetLMDBwoTokenizer
from senseflow.trainer.lora_refiner.trainer_sdxl_senseflow_lora_refiner_0905 import (  # noqa: E501
    _canonicalize_lora_key,
    compute_sdxl_condition,
    encode_prompt,
    import_model_class_from_model_name_or_path,
)

_DEFAULT_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out",
    "ff.net.0.proj", "ff.net.2", "conv1", "conv2",
    "conv_shortcut", "downsamplers.0.conv", "upsamplers.0.conv",
    "time_emb_proj",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Held-out T2D bridge regression diagnostics."
    )
    parser.add_argument("--config", required=True, help="Trainer YAML config.")
    parser.add_argument(
        "--adapter-bridge", required=True,
        help="Path to ckpt_lora_real_<iter>.pth trained with bridge sampling.",
    )
    parser.add_argument(
        "--adapter-a0", default=None,
        help="Optional ckpt_lora_real_<iter>.pth trained with a=0 "
             "(source_only) queries.",
    )
    parser.add_argument(
        "--include-init", action="store_true",
        help="Also evaluate the untrained reference r_init = D_base^1 - D_T^w.",
    )
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument(
        "--skip", type=int, default=0,
        help="Skip the first K dataset items (approximate holdout slice).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--source-timestep", type=int, default=150,
        help="Fixed timestep used to build z_T (and hence Delta) per sample.",
    )
    parser.add_argument(
        "--anchors", default="0,0.25,0.5,0.75,1.0",
        help="Comma-separated bridge positions a.",
    )
    parser.add_argument(
        "--timesteps", default="50,250,450",
        help="Comma-separated query timesteps (low/mid/high).",
    )
    parser.add_argument("--num-noise", type=int, default=3)
    parser.add_argument(
        "--teacher-guidance", type=float, default=8.0,
        help="Teacher CFG w used for z_T and for the adapter-side base term, "
             "matching the training route.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_lora_config(config):
    lora = config.get("model", {}).get("lora", config.get("lora", {}))
    return LoraConfig(
        r=int(lora.get("rank", 64)),
        lora_alpha=int(lora.get("alpha", lora.get("rank", 64))),
        target_modules=lora.get("target_modules", _DEFAULT_TARGET_MODULES),
        init_lora_weights=True,
        lora_dropout=float(lora.get("dropout", 0.0)),
    )


def run_unet(model, latents, timesteps, condition, guidance=1.0):
    """CFG wrapper identical to the trainer's _run_unet."""
    batch_size = latents.shape[0]
    if not torch.is_tensor(guidance):
        guidance = torch.full(
            (batch_size,), float(guidance),
            device=latents.device, dtype=torch.float32,
        )
    use_cfg = bool((guidance != 1.0).any().item())
    if use_cfg:
        model_latents = torch.cat([latents, latents], dim=0)
        model_timesteps = torch.cat([timesteps, timesteps], dim=0)
        prompt_embeds = torch.cat(
            [
                condition["uncond_prompt_embeds"],
                condition["prompt_embeds"],
            ],
            dim=0,
        )
        added_cond_kwargs = {
            key: torch.cat(
                [
                    condition["uncond_added_cond_kwargs"][key],
                    value,
                ],
                dim=0,
            )
            for key, value in condition["added_cond_kwargs"].items()
        }
    else:
        model_latents = latents
        model_timesteps = timesteps
        prompt_embeds = condition["prompt_embeds"]
        added_cond_kwargs = condition["added_cond_kwargs"]
    output = model(
        model_latents,
        model_timesteps.long(),
        prompt_embeds,
        added_cond_kwargs=added_cond_kwargs,
    ).sample
    if use_cfg:
        output_uncond, output_cond = output.chunk(2)
        scale = guidance.view(
            batch_size, *([1] * (output.ndim - 1))
        ).to(output.dtype)
        output = output_uncond + scale * (output_cond - output_uncond)
    return output.float()


class Diagnostics:
    """Frozen SDXL backbone + one swappable PEFT LoRA adapter."""

    def __init__(self, config, device):
        teacher_path = config["paths"]["pretrained_model"]
        self.device = device

        self.scheduler = DDIMScheduler.from_pretrained(
            teacher_path, subfolder="scheduler"
        )
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(
            device, dtype=torch.float32
        )

        tokenizer_one = AutoTokenizer.from_pretrained(
            teacher_path, subfolder="tokenizer", use_fast=False
        )
        tokenizer_two = AutoTokenizer.from_pretrained(
            teacher_path, subfolder="tokenizer_2", use_fast=False
        )
        encoder_cls_one = import_model_class_from_model_name_or_path(
            teacher_path, subfolder="text_encoder"
        )
        encoder_cls_two = import_model_class_from_model_name_or_path(
            teacher_path, subfolder="text_encoder_2"
        )
        self.text_encoders = [
            encoder_cls_one.from_pretrained(
                teacher_path, subfolder="text_encoder"
            ),
            encoder_cls_two.from_pretrained(
                teacher_path, subfolder="text_encoder_2"
            ),
        ]
        self.tokenizers = [tokenizer_one, tokenizer_two]
        for encoder in self.text_encoders:
            encoder.eval().requires_grad_(False).to(device)
        with torch.no_grad():
            empty_prompt, empty_pooled = encode_prompt(
                [""], self.text_encoders, self.tokenizers
            )
        self.empty_prompt_embeds = empty_prompt.detach().to(device)
        self.empty_pooled_prompt_embeds = empty_pooled.detach().to(device)

        unet = UNet2DConditionModel.from_pretrained(
            teacher_path, subfolder="unet", torch_dtype=torch.float32
        )
        unet.requires_grad_(False)
        self.refiner = get_peft_model(
            unet, build_lora_config(config)
        ).to(device).eval().requires_grad_(False)
        try:
            self.refiner.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    def condition(self, batch):
        return compute_sdxl_condition(
            batch,
            self.text_encoders,
            self.tokenizers,
            self.empty_prompt_embeds,
            self.empty_pooled_prompt_embeds,
            self.device,
        )

    def _alpha_sigma(self, timesteps, ndim):
        alpha_bar = self.alphas_cumprod[timesteps.long()].float()
        alpha = alpha_bar.clamp_min(1.0e-12).sqrt()
        sigma = (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        while alpha.ndim < ndim:
            alpha = alpha.unsqueeze(-1)
            sigma = sigma.unsqueeze(-1)
        return alpha, sigma

    def add_noise(self, clean, noise, timesteps):
        alpha, sigma = self._alpha_sigma(timesteps, clean.ndim)
        return alpha * clean.float() + sigma * noise.float()

    def x0_from_epsilon(self, noisy, epsilon, timesteps):
        # FP64 algebra at small alpha, matching the trainer.
        alpha_bar = self.alphas_cumprod[timesteps.long()].double()
        alpha = alpha_bar.clamp_min(1.0e-24).sqrt()
        sigma = (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        while alpha.ndim < noisy.ndim:
            alpha = alpha.unsqueeze(-1)
            sigma = sigma.unsqueeze(-1)
        x0 = (
            noisy.double() - sigma * epsilon.double()
        ) / alpha.clamp_min(1.0e-12)
        return x0.float()

    def teacher_x0(self, noisy, timesteps, condition, guidance):
        """Frozen-teacher endpoint D_T^w (adapter disabled)."""
        with torch.no_grad(), self.refiner.disable_adapter():
            epsilon = run_unet(
                self.refiner, noisy, timesteps, condition, guidance
            )
        return self.x0_from_epsilon(noisy, epsilon, timesteps)

    def adapted_x0(self, noisy, timesteps, condition):
        """Adapter endpoint at guidance 1.0 (current LoRA weights)."""
        with torch.no_grad():
            epsilon = run_unet(
                self.refiner, noisy, timesteps, condition, guidance=1.0
            )
        return self.x0_from_epsilon(noisy, epsilon, timesteps)

    def load_adapter(self, ckpt_path):
        package = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        online = package["online"]
        parameters = {
            name: parameter
            for name, parameter in self.refiner.named_parameters()
            if "lora_" in name
        }
        canonical_index = {
            _canonicalize_lora_key(name): (name, parameter)
            for name, parameter in parameters.items()
        }
        loaded = 0
        with torch.no_grad():
            for name, tensor in online.items():
                if name in parameters:
                    target = parameters[name]
                else:
                    key = _canonicalize_lora_key(name)
                    if key not in canonical_index:
                        raise RuntimeError(
                            f"Checkpoint LoRA key {name!r} not found in model."
                        )
                    target = canonical_index[key][1]
                if tuple(tensor.shape) != tuple(target.shape):
                    raise RuntimeError(
                        f"Shape mismatch for {name}: {tuple(tensor.shape)} "
                        f"vs {tuple(target.shape)}."
                    )
                target.copy_(
                    tensor.to(device=target.device, dtype=target.dtype)
                )
                loaded += 1
        expected = len(parameters)
        if loaded != expected:
            raise RuntimeError(
                f"Loaded {loaded}/{expected} LoRA tensors from {ckpt_path}."
            )
        return package.get("role", ""), package.get("spec", {})

    def reset_adapter(self, config):
        """Re-initialize LoRA weights (PEFT default: B = 0, adapted = base)."""
        self.refiner = get_peft_model(
            UNet2DConditionModel.from_pretrained(
                config["paths"]["pretrained_model"],
                subfolder="unet",
                torch_dtype=torch.float32,
            ).requires_grad_(False),
            build_lora_config(config),
        ).to(self.device).eval().requires_grad_(False)
        try:
            self.refiner.enable_xformers_memory_efficient_attention()
        except Exception:
            pass


class CellStats:
    __slots__ = (
        "sq_err", "sq_target", "cos_sum", "flow_abs_sum",
        "target_abs_sum", "count",
    )

    def __init__(self):
        self.sq_err = 0.0
        self.sq_target = 0.0
        self.cos_sum = 0.0
        self.flow_abs_sum = 0.0
        self.target_abs_sum = 0.0
        self.count = 0

    def update(self, flow, target):
        flat_flow = flow.flatten(1)
        flat_target = target.flatten(1)
        self.sq_err += float(
            (flat_flow - flat_target).square().sum().item()
        )
        self.sq_target += float(flat_target.square().sum().item())
        flow_norm = flat_flow.norm(dim=1).clamp_min(1.0e-12)
        target_norm = flat_target.norm(dim=1).clamp_min(1.0e-12)
        cosine = (
            (flat_flow * flat_target).sum(dim=1) / (flow_norm * target_norm)
        )
        self.cos_sum += float(cosine.sum().item())
        self.flow_abs_sum += float(flow.abs().sum().item())
        self.target_abs_sum += float(target.abs().sum().item())
        self.count += flat_flow.shape[0]

    def metrics(self):
        return {
            "nmse": self.sq_err / (self.sq_target + 1.0e-12),
            "cosine": self.cos_sum / max(self.count, 1),
            "flow_abs": self.flow_abs_sum / max(self.count, 1),
            "target_abs": self.target_abs_sum / max(self.count, 1),
            "count": self.count,
        }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    diag = Diagnostics(config, device)

    dataset = SDImageDatasetLMDBwoTokenizer(
        dataset_path=config["paths"]["dataset"]
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=default_collate,
    )

    anchors = [float(value) for value in args.anchors.split(",")]
    query_timesteps = [int(value) for value in args.timesteps.split(",")]
    guidance = float(args.teacher_guidance)
    teacher_guidance_tensor = torch.full(
        (args.batch_size,), guidance, device=device, dtype=torch.float32
    )

    # Adapter evaluation order: the untrained reference MUST run first,
    # before any trained weights overwrite the freshly initialized LoRA.
    adapters = []
    if args.include_init:
        adapters.append(("init", None))
    adapters.append(("bridge", args.adapter_bridge))
    if args.adapter_a0:
        adapters.append(("a0", args.adapter_a0))

    # Precompute all queries per batch so every adapter sees identical
    # (noisy, base_x0, Delta) triples.
    cells_by_key = {}
    stats = {
        adapter_name: {
            (a, t): CellStats() for a in anchors for t in query_timesteps
        }
        for adapter_name, _ in adapters
    }

    collected = 0
    skipped = 0
    start_time = time.time()
    print(
        f"Evaluating {args.num_samples} held-out samples "
        f"(skip={args.skip}); anchors={anchors}; "
        f"query timesteps={query_timesteps}; noise draws={args.num_noise}; "
        f"teacher CFG={guidance:.2f}"
    )

    for batch in loader:
        if skipped < args.skip:
            skipped += batch["images"].shape[0] if "images" in batch else \
                batch["image"].shape[0]
            continue
        key = "images" if "images" in batch else "image"
        real_x0 = batch[key].to(device=device, dtype=torch.float32)
        if real_x0.ndim != 4 or real_x0.shape[1] != 4:
            raise ValueError(f"Unexpected latent shape {tuple(real_x0.shape)}")
        batch_size = real_x0.shape[0]
        if collected + batch_size > args.num_samples:
            real_x0 = real_x0[: args.num_samples - collected]
            condition = diag.condition(
                {name: (
                    [value for value in values][: real_x0.shape[0]]
                    if isinstance(values, list)
                    else values[: real_x0.shape[0]]
                ) for name, values in batch.items() if name != key}
            )
            batch_size = real_x0.shape[0]
        else:
            condition = diag.condition(
                {
                    name: values
                    for name, values in batch.items()
                    if name != key
                }
            )

        source_timesteps = torch.full(
            (batch_size,), args.source_timestep,
            device=device, dtype=torch.long,
        )
        source_noise = torch.randn_like(real_x0)
        noisy_real = diag.add_noise(
            real_x0, source_noise, source_timesteps
        )
        with torch.no_grad():
            teacher_clean = diag.teacher_x0(
                noisy_real, source_timesteps, condition, guidance
            )
        delta = (real_x0 - teacher_clean).detach()

        batch_cells = []
        for anchor in anchors:
            bridge_clean = (teacher_clean + anchor * delta).detach()
            for timestep in query_timesteps:
                timesteps = torch.full(
                    (batch_size,), timestep,
                    device=device, dtype=torch.long,
                )
                base_x0s = []
                noises = []
                for _ in range(args.num_noise):
                    noise = torch.randn_like(bridge_clean).detach()
                    noisy = diag.add_noise(
                        bridge_clean, noise, timesteps
                    ).detach()
                    with torch.no_grad():
                        base_x0 = diag.teacher_x0(
                            noisy, timesteps, condition, guidance
                        ).detach()
                    noises.append(noisy)
                    base_x0s.append(base_x0)
                batch_cells.append(
                    (anchor, timestep, noises, base_x0s, delta)
                )

        for adapter_name, ckpt_path in adapters:
            if ckpt_path is None:
                pass  # freshly initialized adapter (must be evaluated first)
            else:
                role, _ = diag.load_adapter(ckpt_path)
                print(f"loaded adapter {adapter_name!r} ({role})")
            for anchor, timestep, noises, base_x0s, cell_delta in batch_cells:
                timesteps = torch.full(
                    (batch_size,), timestep,
                    device=device, dtype=torch.long,
                )
                cell_stats = stats[adapter_name][(anchor, timestep)]
                for noisy, base_x0 in zip(noises, base_x0s):
                    with torch.no_grad():
                        adapted = diag.adapted_x0(
                            noisy, timesteps, condition
                        )
                    flow = (adapted - base_x0).detach()
                    cell_stats.update(flow, cell_delta)
            if ckpt_path is not None and adapter_name != adapters[-1][0]:
                # Only the init adapter is order-sensitive; trained adapters
                # fully overwrite the LoRA weights on load.
                pass

        collected += batch_size
        print(
            f"processed {collected}/{args.num_samples} samples "
            f"({time.time() - start_time:.1f}s elapsed)"
        )
        if collected >= args.num_samples:
            break

    if collected < args.num_samples:
        print(
            f"WARNING: only {collected} samples available after skip."
        )

    results = {
        "config": {
            "num_samples": collected,
            "skip": args.skip,
            "source_timestep": args.source_timestep,
            "anchors": anchors,
            "query_timesteps": query_timesteps,
            "num_noise": args.num_noise,
            "teacher_guidance": guidance,
            "seed": args.seed,
            "adapters": {
                name: path for name, path in adapters
            },
        },
        "metrics": {
            adapter_name: {
                f"a={anchor},t={timestep}": cell.metrics()
                for (anchor, timestep), cell in adapter_stats.items()
            }
            for adapter_name, adapter_stats in stats.items()
        },
        "note": (
            "At a=1 the regression target is the full displacement Delta, "
            "not zero. NMSE<1 means the adapter beats predicting zero flow; "
            "compare 'init' to separate learned corrections from the "
            "guidance-mismatch baseline D_base^1 - D_T^w."
        ),
    }

    output_path = osp.join(args.output_dir, "heldout_bridge_regression.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"saved metrics to {output_path}")

    # Heatmaps: one row per adapter, columns = query timestep, rows = anchor.
    adapter_names = [name for name, _ in adapters]
    num_rows = len(adapter_names)
    num_cols = len(query_timesteps)
    figure, axes = plt.subplots(
        num_rows, num_cols, figsize=(4.0 * num_cols, 3.2 * num_rows),
        squeeze=False,
    )
    for row, adapter_name in enumerate(adapter_names):
        for col, timestep in enumerate(query_timesteps):
            axis = axes[row][col]
            matrix = np.zeros((len(anchors), 1))
            cosines = np.zeros(len(anchors))
            for anchor_index, anchor in enumerate(anchors):
                metrics = stats[adapter_name][(anchor, timestep)].metrics()
                matrix[anchor_index, 0] = metrics["nmse"]
                cosines[anchor_index] = metrics["cosine"]
            image = axis.imshow(matrix, cmap="viridis", aspect="auto")
            axis.set_xticks([0])
            axis.set_xticklabels([f"t={timestep}"])
            axis.set_yticks(range(len(anchors)))
            axis.set_yticklabels([f"a={a:g}" for a in anchors])
            for anchor_index, anchor in enumerate(anchors):
                metrics = stats[adapter_name][(anchor, timestep)].metrics()
                axis.text(
                    0, anchor_index,
                    f"NMSE {metrics['nmse']:.3f}\ncos {metrics['cosine']:.3f}",
                    ha="center", va="center", color="white", fontsize=9,
                )
            if row == 0:
                axis.set_title(f"query t={timestep}")
            if col == 0:
                axis.set_ylabel(f"{adapter_name}\nbridge position a")
            figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure_path = osp.join(args.output_dir, "heldout_bridge_heatmap.png")
    figure.savefig(figure_path, dpi=180)
    print(f"saved heatmap to {figure_path}")

    for adapter_name in adapter_names:
        print(f"\n=== adapter: {adapter_name} ===")
        print(f"{'a':>5} {'t':>6} {'NMSE':>10} {'cos':>8} {'|r|':>10} {'|D|':>10}")
        for anchor in anchors:
            for timestep in query_timesteps:
                metrics = stats[adapter_name][(anchor, timestep)].metrics()
                print(
                    f"{anchor:>5g} {timestep:>6d} {metrics['nmse']:>10.4f} "
                    f"{metrics['cosine']:>8.4f} {metrics['flow_abs']:>10.4f} "
                    f"{metrics['target_abs']:>10.4f}"
                )


if __name__ == "__main__":
    main()

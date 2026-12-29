"""Experiment B: student-query diagnostics for the transferred R_real adapter.

Protocol:
  1. Load the trained student generator LoRA (ckpt_model_<iter>.pth) and run
     the 4-step student sampling on a fixed prompt batch, recording the
     predicted endpoint x0 at every segment (t = 999/749/499/249).
  2. Probe each recorded x0 with the SAME query construction used during
     training injection: y = alpha_t x0 + sigma_t noise, t in {low,mid,high},
     several fixed probe noises.
  3. Evaluate the bridge-trained and a=0-trained R_real adapters on those
     *identical* student states (same noises, same teacher base D_T^w) and
     report:
       * per-sample correction RMS (median, P95) -- checks for blow-ups;
       * direction consistency across probe noises -- query-noise
         sensitivity;
       * cross-adapter cosine between the two corrections on the same
         query -- how much bridge training changes the transferred field;
       * RMS(h) / RMS(x0) -- relative magnitude.

Interpretation caveats (state them in any appendix text):
  * Student generations have no paired ground-truth residual; a same-caption
    real image is NOT a valid target here.
  * Small corrections are stable by construction (zero correction is also
    stable); read this table together with the held-out bridge regression
    experiment, never alone.

Recommended pairing: --gen-ckpt from the bridge run, adapters = bridge and
a=0 checkpoints; both are probed on the same generator states.

python scripts_sdxl/diag_t2d_student_query.py \
  --config configs/sdxl/sdxl_senseflow.yaml \
  --gen-ckpt path_to_model_data/save/sdxl_lora_refiner_0903_full_cfg/ckpt_model_9000.pth \
  --adapter-bridge path_to_model_data/save/sdxl_lora_refiner_0903_full_cfg/ckpt_lora_real_9000.pth \
  --adapter-a0 path_to_model_data/save/sdxl_lora_refiner_0904_a0/ckpt_lora_real_9000.pth \
  --num-prompts 64 --num-probe-noise 4 \
  --output-dir path_to_output_dir
"""

import argparse
import itertools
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
        description="Student-query T2D correction diagnostics."
    )
    parser.add_argument("--config", required=True, help="Trainer YAML config.")
    parser.add_argument(
        "--gen-ckpt", required=True,
        help="Student generator checkpoint ckpt_model_<iter>.pth whose "
             "states are probed (use the bridge-run student).",
    )
    parser.add_argument(
        "--adapter-bridge", required=True,
        help="ckpt_lora_real_<iter>.pth trained with bridge sampling.",
    )
    parser.add_argument(
        "--adapter-a0", default=None,
        help="Optional ckpt_lora_real_<iter>.pth trained with a=0 "
             "(source_only) queries.",
    )
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument(
        "--prompt-skip", type=int, default=0,
        help="Skip the first K dataset items when choosing prompts.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--probe-timesteps", default="50,250,450",
        help="Comma-separated probe timesteps on the recorded endpoints.",
    )
    parser.add_argument("--num-probe-noise", type=int, default=4)
    parser.add_argument(
        "--teacher-guidance", type=float, default=8.0,
        help="Teacher CFG w for the adapter-side base term (training route).",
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


def load_lora_state(peft_model, ckpt_path, label):
    package = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    online = package["online"]
    parameters = {
        name: parameter
        for name, parameter in peft_model.named_parameters()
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
                        f"{label}: checkpoint LoRA key {name!r} missing."
                    )
                target = canonical_index[key][1]
            if tuple(tensor.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"{label}: shape mismatch for {name}."
                )
            target.copy_(
                tensor.to(device=target.device, dtype=target.dtype)
            )
            loaded += 1
    if loaded != len(parameters):
        raise RuntimeError(
            f"{label}: loaded {loaded}/{len(parameters)} LoRA tensors."
        )
    return package.get("role", "")


def run_unet(model, latents, timesteps, condition, guidance=1.0):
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
            [condition["uncond_prompt_embeds"], condition["prompt_embeds"]],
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
    """Frozen SDXL backbone with a swappable PEFT LoRA adapter."""

    def __init__(self, config, device):
        teacher_path = config["paths"]["pretrained_model"]
        self.device = device
        self.latent_resolution = int(
            config.get("model", {}).get("latent_resolution", 128)
        )
        self.num_train_timesteps = 1000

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
        with torch.no_grad(), self.refiner.disable_adapter():
            epsilon = run_unet(
                self.refiner, noisy, timesteps, condition, guidance
            )
        return self.x0_from_epsilon(noisy, epsilon, timesteps)

    def adapted_x0(self, noisy, timesteps, condition):
        with torch.no_grad():
            epsilon = run_unet(
                self.refiner, noisy, timesteps, condition, guidance=1.0
            )
        return self.x0_from_epsilon(noisy, epsilon, timesteps)

    def load_adapter(self, ckpt_path):
        return load_lora_state(self.refiner, ckpt_path, "R_real")


def sample_student_endpoints(
    diag, generator, prompts_batches, denoising_step_list
):
    """Run 4-step student sampling; record x0 at every segment.

    Returns a list of dicts with the endpoint predictions and the segment
    timestep, one entry per (batch, segment).
    """
    endpoints = []
    for condition in prompts_batches:
        batch_size = condition["prompt_embeds"].shape[0]
        noisy = torch.randn(
            (
                batch_size,
                4,
                diag.latent_resolution,
                diag.latent_resolution,
            ),
            device=diag.device,
            dtype=torch.float32,
        )
        for step_index, timestep_value in enumerate(denoising_step_list):
            timesteps = torch.full(
                (batch_size,), int(timestep_value),
                device=diag.device, dtype=torch.long,
            )
            with torch.no_grad():
                epsilon = run_unet(
                    generator, noisy, timesteps, condition, guidance=1.0
                )
                x0 = diag.x0_from_epsilon(noisy, epsilon, timesteps)
            endpoints.append(
                {
                    "segment": step_index,
                    "timestep": int(timestep_value),
                    "x0": x0.detach().clone(),
                    "condition": condition,
                }
            )
            if step_index < len(denoising_step_list) - 1:
                next_value = int(denoising_step_list[step_index + 1])
                next_timesteps = torch.full(
                    (batch_size,), next_value,
                    device=diag.device, dtype=torch.long,
                )
                noise = torch.randn_like(x0)
                noisy = diag.add_noise(x0, noise, next_timesteps)
    return endpoints


def flatten_norm(vector):
    return vector.norm(dim=1).clamp_min(1.0e-12)


def pairwise_direction_consistency(flows):
    """Mean pairwise cosine between corrections from different probe noises.

    flows: list of [B, C, H, W] tensors, one per probe noise.
    """
    flat = [flow.flatten(1) for flow in flows]
    pair_scores = []
    for first, second in itertools.combinations(flat, 2):
        cosine = (first * second).sum(dim=1) / (
            flatten_norm(first) * flatten_norm(second)
        )
        pair_scores.append(cosine)
    if not pair_scores:
        return torch.zeros(1, device=flows[0].device)
    return torch.stack(pair_scores, dim=0).mean(dim=0)


def cross_adapter_cosine(flow_a, flow_b):
    flat_a = flow_a.flatten(1)
    flat_b = flow_b.flatten(1)
    return (flat_a * flat_b).sum(dim=1) / (
        flatten_norm(flat_a) * flatten_norm(flat_b)
    )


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

    model_config = config.get("model", {})
    num_denoising_step = int(model_config.get("num_denoising_step", 4))
    denoising_timestep = int(model_config.get("denoising_timestep", 1000))
    step_interval = denoising_timestep // num_denoising_step
    denoising_step_list = list(
        range(denoising_timestep - 1, 0, -step_interval)
    )[:num_denoising_step]
    print(f"student denoising anchors: {denoising_step_list}")

    probe_timesteps = [
        int(value) for value in args.probe_timesteps.split(",")
    ]
    guidance = float(args.teacher_guidance)

    # Student generator (frozen teacher backbone + trained generator LoRA).
    generator = get_peft_model(
        UNet2DConditionModel.from_pretrained(
            config["paths"]["pretrained_model"],
            subfolder="unet",
            torch_dtype=torch.float32,
        ).requires_grad_(False),
        build_lora_config(config),
    ).to(device).eval().requires_grad_(False)
    try:
        generator.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    load_lora_state(generator, args.gen_ckpt, "Generator")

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

    prompts_batches = []
    collected = 0
    skipped = 0
    for batch in loader:
        batch_size = batch["caption"].shape[0] if torch.is_tensor(
            batch["caption"]
        ) else len(batch["caption"])
        if skipped < args.prompt_skip:
            skipped += batch_size
            continue
        take = min(batch_size, args.num_prompts - collected)
        if take <= 0:
            break
        trimmed = {
            name: (
                [value for value in values][:take]
                if isinstance(values, list)
                else values[:take]
            )
            for name, values in batch.items()
        }
        prompts_batches.append(diag.condition(trimmed))
        collected += take
        if collected >= args.num_prompts:
            break
    if collected < args.num_prompts:
        print(f"WARNING: only {collected} prompts available.")
    print(f"probing {collected} student generations")

    start_time = time.time()
    endpoints = sample_student_endpoints(
        diag, generator, prompts_batches, denoising_step_list
    )
    print(
        f"sampled student endpoints "
        f"({time.time() - start_time:.1f}s elapsed)"
    )

    # Build the query cells once: identical noisy inputs and teacher base
    # endpoints for every adapter.
    adapter_specs = [
        ("bridge", args.adapter_bridge),
        ("a0", args.adapter_a0),
    ]
    adapter_specs = [
        (name, path) for name, path in adapter_specs if path
    ]

    cells = []
    for entry in endpoints:
        x0 = entry["x0"]
        condition = entry["condition"]
        batch_size = x0.shape[0]
        for timestep in probe_timesteps:
            timesteps = torch.full(
                (batch_size,), timestep,
                device=device, dtype=torch.long,
            )
            noises = []
            base_x0s = []
            for _ in range(args.num_probe_noise):
                noise = torch.randn_like(x0).detach()
                noisy = diag.add_noise(x0, noise, timesteps).detach()
                with torch.no_grad():
                    base_x0 = diag.teacher_x0(
                        noisy, timesteps, condition, guidance
                    ).detach()
                noises.append(noisy)
                base_x0s.append(base_x0)
            cells.append(
                {
                    "segment": entry["segment"],
                    "segment_timestep": entry["timestep"],
                    "probe_timestep": timestep,
                    "noises": noises,
                    "base_x0s": base_x0s,
                    "x0_rms": x0.detach().square().mean(
                        dim=(1, 2, 3)
                    ).sqrt(),
                    "condition": condition,
                }
            )

    # Evaluate adapters sequentially on the shared cells; keep the per-cell
    # corrections to compute cross-adapter agreement afterwards.
    corrections = {name: [] for name, _ in adapter_specs}
    for adapter_name, ckpt_path in adapter_specs:
        role = diag.load_adapter(ckpt_path)
        print(f"loaded adapter {adapter_name!r} ({role})")
        for cell in cells:
            batch_size = cell["noises"][0].shape[0]
            timesteps = torch.full(
                (batch_size,), cell["probe_timestep"],
                device=device, dtype=torch.long,
            )
            flows = []
            for noisy, base_x0 in zip(cell["noises"], cell["base_x0s"]):
                with torch.no_grad():
                    adapted = diag.adapted_x0(
                        noisy, timesteps, cell["condition"]
                    )
                flows.append((adapted - base_x0).detach())
            corrections[adapter_name].append(flows)
        print(
            f"adapter {adapter_name!r} evaluated "
            f"({time.time() - start_time:.1f}s elapsed)"
        )

    # Aggregate statistics.
    summary = {}
    rms_samples = {name: {} for name, _ in adapter_specs}
    for adapter_index, (adapter_name, _) in enumerate(adapter_specs):
        for cell_index, cell in enumerate(cells):
            flows = corrections[adapter_name][cell_index]
            key = (
                f"seg{cell['segment']}_t{cell['segment_timestep']}"
                f"/probe{cell['probe_timestep']}"
            )
            # Per-sample RMS per probe noise, then per-sample median.
            rms_matrix = torch.stack(
                [
                    flow.square().mean(dim=(1, 2, 3)).sqrt()
                    for flow in flows
                ],
                dim=0,
            )  # [K, B]
            rms_median = rms_matrix.median(dim=0).values
            rms_p95 = torch.quantile(
                rms_matrix.reshape(-1).float(), 0.95
            )
            consistency = pairwise_direction_consistency(flows)
            ratio = rms_matrix / cell["x0_rms"].clamp_min(1.0e-12)
            stats_entry = {
                "rms_median": float(rms_median.mean().item()),
                "rms_median_p95_across_samples": float(
                    torch.quantile(rms_median.float(), 0.95).item()
                ),
                "rms_p95_all": float(rms_p95.item()),
                "direction_consistency_mean": float(
                    consistency.mean().item()
                ),
                "rms_over_x0rms_median": float(
                    ratio.median(dim=0).values.mean().item()
                ),
                "num_samples": int(rms_matrix.shape[1]),
                "num_probe_noise": int(rms_matrix.shape[0]),
            }
            if adapter_index > 0:
                other_name = adapter_specs[0][0]
                other_flows = corrections[other_name][cell_index]
                cross = torch.stack(
                    [
                        cross_adapter_cosine(flow, other_flow)
                        for flow, other_flow in zip(flows, other_flows)
                    ],
                    dim=0,
                ).mean()
                stats_entry[
                    f"cosine_vs_{other_name}"
                ] = float(cross.mean().item())
            summary.setdefault(adapter_name, {})[key] = stats_entry
            rms_samples[adapter_name].setdefault(
                (cell["segment"], cell["probe_timestep"]), []
            ).extend(rms_matrix.reshape(-1).cpu().tolist())

    results = {
        "config": {
            "num_prompts": collected,
            "prompt_skip": args.prompt_skip,
            "denoising_step_list": denoising_step_list,
            "probe_timesteps": probe_timesteps,
            "num_probe_noise": args.num_probe_noise,
            "teacher_guidance": guidance,
            "seed": args.seed,
            "gen_ckpt": args.gen_ckpt,
            "adapters": {name: path for name, path in adapter_specs},
        },
        "metrics": summary,
        "interpretation_notes": [
            "Corrections are evaluated on identical student states, noises, "
            "and teacher base endpoints.",
            "Student generations have no ground-truth residual; low RMS or "
            "high stability alone is NOT evidence of correctness. Read this "
            "table together with the held-out bridge regression experiment.",
            "rms_over_x0rms_median compares the correction magnitude with "
            "the endpoint magnitude; large values indicate possible "
            "amplification after transfer.",
        ],
    }

    output_path = osp.join(args.output_dir, "student_query_diagnostics.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"saved metrics to {output_path}")

    # Box plot of per-sample correction RMS grouped by segment & adapter.
    segments = sorted({segment for segment, _ in rms_samples[
        adapter_specs[0][0]
    ]})
    probe_values = sorted({
        probe for _, probe in rms_samples[adapter_specs[0][0]]
    })
    figure, axes = plt.subplots(
        len(segments), len(probe_values),
        figsize=(5.0 * len(probe_values), 3.5 * len(segments)),
        squeeze=False,
    )
    for row, segment in enumerate(segments):
        for col, probe in enumerate(probe_values):
            axis = axes[row][col]
            data = []
            labels = []
            for adapter_name, _ in adapter_specs:
                values = rms_samples[adapter_name].get(
                    (segment, probe), []
                )
                if values:
                    data.append(values)
                    labels.append(adapter_name)
            if not data:
                axis.set_visible(False)
                continue
            axis.boxplot(data, tick_labels=labels)
            axis.set_yscale("log")
            axis.set_title(
                f"segment {segment} / probe t={probe}"
            )
            axis.set_ylabel("correction RMS")
            axis.grid(alpha=0.3)
    figure.tight_layout()
    figure_path = osp.join(args.output_dir, "student_query_rms_box.png")
    figure.savefig(figure_path, dpi=180)
    print(f"saved box plot to {figure_path}")

    for adapter_name, _ in adapter_specs:
        print(f"\n=== adapter: {adapter_name} ===")
        print(
            f"{'cell':>24} {'rms_med':>10} {'rms_p95':>10} "
            f"{'dir_cons':>9} {'rms/x0':>9}"
        )
        for key, stats_entry in summary[adapter_name].items():
            cosine_key = [
                name for name in stats_entry if name.startswith("cosine_vs")
            ]
            extra = (
                f" {stats_entry[cosine_key[0]]:>8.4f}"
                if cosine_key
                else ""
            )
            print(
                f"{key:>24} {stats_entry['rms_median']:>10.4f} "
                f"{stats_entry['rms_p95_all']:>10.4f} "
                f"{stats_entry['direction_consistency_mean']:>9.4f} "
                f"{stats_entry['rms_over_x0rms_median']:>9.4f}"
                f"{extra}"
            )


if __name__ == "__main__":
    main()

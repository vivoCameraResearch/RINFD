import contextlib
import copy
import functools
import math
import os
import os.path as osp
import random
import re
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, default_collate
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PretrainedConfig

from senseflow.data.senseflow_dataset import SDImageDatasetLMDBwoTokenizer
from senseflow.utils import instantiate_from_config


_LORA_ADAPTER_SLOT_RE = re.compile(
    r"(?P<prefix>(?:^|\.)(?:lora_A|lora_B|lora_embedding_A|"
    r"lora_embedding_B|lora_magnitude_vector))"
    r"\.[^.]+(?P<suffix>\.(?:weight|bias)$)"
)


def _canonicalize_lora_key(name):
    """Normalize PEFT/FSDP LoRA names without changing tensor layout."""
    key = str(name).replace("._fsdp_wrapped_module.", ".")
    while key.startswith("_fsdp_wrapped_module."):
        key = key[len("_fsdp_wrapped_module."):]
    while key.startswith("module."):
        key = key[len("module."):]
    if "base_model.model." in key:
        key = key.split("base_model.model.", 1)[1]
    return _LORA_ADAPTER_SLOT_RE.sub(
        lambda match: match.group("prefix") + match.group("suffix"), key
    )


class DotSafeParameterDict(nn.Module):
    """Parameter container whose public LoRA keys may contain dots."""

    def __init__(self):
        super().__init__()
        self._external = {}

    def __setitem__(self, key, value):
        if key in self._external:
            with torch.no_grad():
                self._external[key].copy_(value)
            return
        sanitized = key.replace(".", "__dot__")
        if sanitized in self._parameters:
            raise KeyError(f"Sanitized LoRA key collision: {key!r}")
        self.register_parameter(sanitized, value)
        self._external[key] = value

    def __getitem__(self, key):
        return self._external[key]

    def __contains__(self, key):
        return key in self._external

    def __iter__(self):
        return iter(self._external)

    def __len__(self):
        return len(self._external)

    def keys(self):
        return self._external.keys()

    def values(self):
        return self._external.values()

    def items(self):
        return self._external.items()


class OffsetBatchSampler:
    """Batch a sampler while skipping already-consumed batches cheaply.

    Skipped indices are enumerated but never handed to DataLoader workers, so
    resume does not reread an entire partial LMDB epoch.
    """

    def __init__(self, sampler, batch_size, drop_last=False):
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.start_batch = 0

    @property
    def full_num_batches(self):
        quotient, remainder = divmod(len(self.sampler), self.batch_size)
        return quotient + int(bool(remainder) and not self.drop_last)

    def __len__(self):
        return max(0, self.full_num_batches - int(self.start_batch))

    def __iter__(self):
        batch, batch_index = [], 0
        for index in self.sampler:
            batch.append(index)
            if len(batch) == self.batch_size:
                if batch_index >= self.start_batch:
                    yield batch
                batch, batch_index = [], batch_index + 1
        if batch and not self.drop_last and batch_index >= self.start_batch:
            yield batch


def _collect_fsdp_ignored_lora_modules(root_module, named_lora_params):
    """Keep LoRA leaves replicated while FSDP shards the frozen backbone."""
    if not named_lora_params:
        return ()
    module_by_name = dict(root_module.named_modules())
    root_name_by_id = {
        id(parameter): name for name, parameter in root_module.named_parameters()
    }
    target_name_by_id = {
        id(parameter): name for name, parameter in named_lora_params.items()
    }
    if len(target_name_by_id) != len(named_lora_params):
        raise RuntimeError("Aliased LoRA Parameter objects are unsupported.")

    ignored, ignored_ids, covered = [], set(), set()
    for parameter_name, parameter in named_lora_params.items():
        if id(parameter) not in root_name_by_id or "." not in parameter_name:
            raise RuntimeError(
                f"Cannot resolve LoRA owner before FSDP: {parameter_name!r}"
            )
        owner_name = parameter_name.rsplit(".", 1)[0]
        owner = module_by_name.get(owner_name)
        if owner is None or owner is root_module:
            raise RuntimeError(f"Unsafe LoRA owner: {owner_name!r}")
        if id(parameter) not in {
            id(candidate) for candidate in owner.parameters(recurse=False)
        }:
            raise RuntimeError(
                f"{owner_name!r} does not directly own {parameter_name!r}"
            )
        if id(owner) in ignored_ids:
            continue
        subtree = list(owner.parameters(recurse=True))
        extras = [
            root_name_by_id.get(id(candidate), "<unnamed>")
            for candidate in subtree
            if id(candidate) not in target_name_by_id
        ]
        buffers = list(owner.named_buffers(recurse=True))
        if extras or buffers:
            raise RuntimeError(
                f"Refusing mixed FSDP ignored module {owner_name!r}; "
                f"extra_parameters={extras[:8]}, "
                f"buffers={[name for name, _ in buffers[:8]]}"
            )
        ignored.append(owner)
        ignored_ids.add(id(owner))
        covered.update(id(candidate) for candidate in subtree)

    missing = sorted(
        target_name_by_id[parameter_id]
        for parameter_id in set(target_name_by_id) - covered
    )
    if missing:
        raise RuntimeError(f"FSDP ignored modules missed LoRA tensors: {missing[:8]}")
    return tuple(ignored)


def _swd_1d(pred_vectors, target_vectors, num_projections):
    if (
        pred_vectors.ndim != 2
        or target_vectors.ndim != 2
        or pred_vectors.shape != target_vectors.shape
        or pred_vectors.shape[0] == 0
    ):
        raise ValueError(
            "SWD inputs must have the same non-empty [N, D] shape; got "
            f"{tuple(pred_vectors.shape)} and {tuple(target_vectors.shape)}."
        )
    projections = torch.randn(
        pred_vectors.shape[1],
        int(num_projections),
        device=pred_vectors.device,
        dtype=pred_vectors.dtype,
    )
    projections = projections / projections.norm(
        dim=0, keepdim=True
    ).clamp_min(1.0e-8)
    pred_projected = pred_vectors @ projections
    target_projected = target_vectors @ projections
    pred_sorted, _ = pred_projected.sort(dim=0)
    target_sorted, _ = target_projected.sort(dim=0)
    return (pred_sorted - target_sorted).abs().mean()


### Plain SWD ablation
# def freq_decomposed_swd_loss(
#     prediction,
#     target,
#     patch_size,
#     num_projections,
#     num_patches_sample,
#     low_weight,
#     mid_weight,
#     high_weight,
# ):
#     """Plain patch SWD ablation; original signature kept for compatibility.

#     Matches raw patches without centering, pooling, or frequency weights.
#     Reuses the existing _swd_1d implementation.
#     """
#     prediction = prediction.float()
#     target = target.detach().float()

#     if prediction.shape != target.shape or prediction.ndim != 4:
#         raise ValueError(
#             "Generator/real SWD inputs must share [B,C,H,W], got "
#             f"{tuple(prediction.shape)} and {tuple(target.shape)}."
#         )

#     if patch_size <= 0 or num_projections <= 0:
#         raise ValueError("patch_size and num_projections must be positive.")

#     batch_size, channels, height, width = prediction.shape
#     patch_rows = height // patch_size
#     patch_cols = width // patch_size

#     # Preserve the original fallback and its projection count.
#     if patch_rows == 0 or patch_cols == 0:
#         pred_vectors = prediction.permute(0, 2, 3, 1).reshape(
#             -1, channels
#         )
#         target_vectors = target.permute(0, 2, 3, 1).reshape(
#             -1, channels
#         )
#         return _swd_1d(
#             pred_vectors, target_vectors, num_projections
#         )

#     def make_patches(value):
#         value = value.unfold(
#             2, patch_size, patch_size
#         ).unfold(
#             3, patch_size, patch_size
#         )
#         value = value.contiguous().view(
#             batch_size,
#             channels,
#             patch_rows * patch_cols,
#             patch_size,
#             patch_size,
#         )
#         return value.permute(0, 2, 1, 3, 4).reshape(
#             batch_size * patch_rows * patch_cols,
#             channels,
#             patch_size,
#             patch_size,
#         )

#     pred_patches = make_patches(prediction)
#     target_patches = make_patches(target)

#     total_patches = pred_patches.shape[0]
#     if num_patches_sample > 0 and total_patches > num_patches_sample:
#         indices = torch.randperm(
#             total_patches, device=prediction.device
#         )[:num_patches_sample]
#         pred_patches = pred_patches[indices]
#         target_patches = target_patches[indices]

#     # Plain SWD: flatten raw patches, retaining their means.
#     pred_vectors = pred_patches.reshape(pred_patches.shape[0], -1)
#     target_vectors = target_patches.reshape(target_patches.shape[0], -1)

#     # Original FD implementation uses low + high, and mid when patch_size >= 4.
#     num_descriptors = 3 if patch_size >= 4 else 2
#     plain_num_projections = int(num_projections) * num_descriptors

#     return _swd_1d(
#         pred_vectors,
#         target_vectors,
#         plain_num_projections,
#     )

### FD-SWD
def freq_decomposed_swd_loss(
    prediction,
    target,
    patch_size,
    num_projections,
    num_patches_sample,
    low_weight,
    mid_weight,
    high_weight,
):
    """Frequency-decomposed latent SWD using shared projections."""
    prediction = prediction.float()
    target = target.detach().float()
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Generator/real SWD inputs must share [B,C,H,W], got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    batch_size, channels, height, width = prediction.shape
    patch_rows, patch_cols = height // patch_size, width // patch_size
    if patch_rows == 0 or patch_cols == 0:
        pred_vectors = prediction.permute(0, 2, 3, 1).reshape(-1, channels)
        target_vectors = target.permute(0, 2, 3, 1).reshape(-1, channels)
        return _swd_1d(pred_vectors, target_vectors, num_projections)

    def make_patches(value):
        value = value.unfold(2, patch_size, patch_size).unfold(
            3, patch_size, patch_size
        )
        value = value.contiguous().view(
            batch_size,
            channels,
            patch_rows * patch_cols,
            patch_size,
            patch_size,
        )
        return value.permute(0, 2, 1, 3, 4).reshape(
            batch_size * patch_rows * patch_cols,
            channels,
            patch_size,
            patch_size,
        )

    pred_patches = make_patches(prediction)
    target_patches = make_patches(target)
    total_patches = pred_patches.shape[0]
    if num_patches_sample > 0 and total_patches > num_patches_sample:
        indices = torch.randperm(
            total_patches, device=prediction.device
        )[:num_patches_sample]
        pred_patches = pred_patches[indices]
        target_patches = target_patches[indices]

    pred_low = pred_patches.mean(dim=(2, 3))
    target_low = target_patches.mean(dim=(2, 3))
    pred_centered = pred_patches - pred_low[:, :, None, None]
    target_centered = target_patches - target_low[:, :, None, None]
    pred_high = pred_centered.reshape(pred_centered.shape[0], -1)
    target_high = target_centered.reshape(target_centered.shape[0], -1)
    loss = float(low_weight) * _swd_1d(
        pred_low, target_low, num_projections
    )
    loss = loss + float(high_weight) * _swd_1d(
        pred_high, target_high, num_projections
    )
    if patch_size >= 4:
        pred_mid = F.avg_pool2d(
            pred_centered, kernel_size=2, stride=2
        ).reshape(pred_centered.shape[0], -1)
        target_mid = F.avg_pool2d(
            target_centered, kernel_size=2, stride=2
        ).reshape(target_centered.shape[0], -1)
        loss = loss + float(mid_weight) * _swd_1d(
            pred_mid, target_mid, num_projections
        )
    return loss


def multiscale_freq_decomposed_swd_loss(
    prediction,
    target,
    patch_sizes=(8, 4),
    patch_weights=(1.0, 0.3),
    num_projections=1024,
    num_patches_sample=0,
    low_weight=0.5,
    mid_weight=0.7,
    high_weight=1.0,
):
    if len(patch_sizes) != len(patch_weights) or not patch_sizes:
        raise ValueError("SWD patch_sizes/patch_weights must be non-empty pairs.")
    loss = torch.zeros((), device=prediction.device, dtype=torch.float32)
    for patch_size, patch_weight in zip(patch_sizes, patch_weights):
        loss = loss + float(patch_weight) * freq_decomposed_swd_loss(
            prediction,
            target,
            patch_size=int(patch_size),
            num_projections=int(num_projections),
            num_patches_sample=int(num_patches_sample),
            low_weight=float(low_weight),
            mid_weight=float(mid_weight),
            high_weight=float(high_weight),
        )
    return loss


def import_model_class_from_model_name_or_path(
    pretrained_model_name_or_path,
    revision=None,
    subfolder="text_encoder",
):
    config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path,
        subfolder=subfolder,
        revision=revision,
    )
    architecture = config.architectures[0]
    if architecture == "CLIPTextModel":
        from transformers import CLIPTextModel
        return CLIPTextModel
    if architecture == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection
        return CLIPTextModelWithProjection
    raise ValueError(f"Unsupported SDXL text encoder: {architecture}")


@torch.no_grad()
def encode_prompt(prompt_batch, text_encoders, tokenizers):
    """Encode SDXL prompts with the two native CLIP encoders."""
    captions = []
    for caption in prompt_batch:
        if isinstance(caption, str):
            captions.append(caption)
        elif isinstance(caption, (list, tuple, np.ndarray)):
            captions.append(str(caption[0]))
        else:
            captions.append(str(caption))
    prompt_embeds_list = []
    pooled_prompt_embeds = None
    for tokenizer, text_encoder in zip(tokenizers, text_encoders):
        text_inputs = tokenizer(
            captions,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        output = text_encoder(
            text_inputs.input_ids.to(text_encoder.device),
            output_hidden_states=True,
        )
        pooled_prompt_embeds = output[0]
        prompt_embeds_list.append(output.hidden_states[-2])
    prompt_embeds = torch.cat(prompt_embeds_list, dim=-1)
    return prompt_embeds, pooled_prompt_embeds.reshape(len(captions), -1)


def _transpose_pair_batch(values):
    """Convert default_collate's pair representation to a [B,2] tensor."""
    if torch.is_tensor(values):
        value = values.long()
        if value.ndim == 2 and value.shape[-1] == 2:
            return value
        if value.ndim == 2 and value.shape[0] == 2:
            return value.transpose(0, 1).contiguous()
    value = torch.as_tensor(list(map(list, zip(*values))), dtype=torch.long)
    return value


@torch.no_grad()
def compute_sdxl_condition(
    batch,
    text_encoders,
    tokenizers,
    empty_prompt_embeds,
    empty_pooled_prompt_embeds,
    device,
):
    captions = batch["caption"]
    prompt_embeds, pooled_prompt_embeds = encode_prompt(
        captions, text_encoders, tokenizers
    )
    original_sizes = _transpose_pair_batch(batch["orig_size"])
    crop_coords = _transpose_pair_batch(batch["crop_coords"])
    target_sizes = torch.tensor(
        [[1024, 1024]], dtype=torch.long
    ).expand(len(captions), -1)
    time_ids = torch.cat(
        [original_sizes, crop_coords, target_sizes], dim=-1
    ).to(device=device, dtype=prompt_embeds.dtype)
    batch_size = prompt_embeds.shape[0]
    return {
        "prompt_embeds": prompt_embeds.to(device),
        "uncond_prompt_embeds": empty_prompt_embeds.expand(
            batch_size, -1, -1
        ).to(device),
        "added_cond_kwargs": {
            "text_embeds": pooled_prompt_embeds.to(device),
            "time_ids": time_ids,
        },
        "uncond_added_cond_kwargs": {
            "text_embeds": empty_pooled_prompt_embeds.expand(
                batch_size, -1
            ).to(device),
            "time_ids": time_ids,
        },
    }


class Trainer:
    """LoRA-only SDXL SenseFlow trainer with asymmetric dual refiners."""

    def __init__(self, config_path, save_path):
        self.config = self._load_config(config_path)
        self.save_path = osp.abspath(save_path)

    @staticmethod
    def _load_config(config_path):
        if not osp.exists(config_path):
            raise FileNotFoundError(config_path)
        with open(config_path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def setup(self):
        self._init_distributed()
        self._init_seed()
        self._init_runtime_config()
        self._init_resume()
        self._build_models()
        self._build_dataloaders()
        self._build_optimizers()
        self._build_lr_schedulers()
        self._reset_counters()
        if self.resume:
            self._load_checkpoint()

    def _init_distributed(self):
        self.rank = int(os.environ["RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(self.local_rank)
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        self.device = torch.device("cuda", self.local_rank)

    def _init_seed(self):
        self.seed = int(self.config["train"]["seed"])
        rank_seed = self.seed + self.rank
        os.environ["PYTHONHASHSEED"] = str(rank_seed)
        random.seed(rank_seed)
        np.random.seed(rank_seed)
        torch.manual_seed(rank_seed)
        torch.cuda.manual_seed(rank_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _init_runtime_config(self):
        train_config = self.config["train"]
        model_config = self.config.get("model", {})
        dual_config = model_config.get(
            "dual_refiner", self.config.get("dual_refiner", {})
        )
        t2d_config = dual_config.get("t2d_flow", {})
        swd_config = dual_config.get(
            "generator_swd", dual_config.get("residual_swd", {})
        )

        self.log_interval = int(train_config.get("log_interval", 10))
        self.image_log_interval = int(
            train_config.get("image_log_interval", 100)
        )
        self.save_interval = int(train_config.get("save_interval", 3000))
        self.num_total_iters = int(
            dual_config.get("num_total_iters", train_config["iter_num"])
        )
        self.GD = int(train_config.get("generator_update_interval", 5))
        self.refiner_accumulation_steps = int(
            dual_config.get("gradient_accumulation_steps", 2)
        )
        self.generator_accumulation_steps = int(
            dual_config.get("generator_accumulation_steps", 2)
        )
        self.global_batch_size = int(
            train_config.get("global_batch_size", self.world_size)
        )
        self.num_workers = int(train_config.get("num_workers", 32))
        self.max_grad_norm = float(dual_config.get("max_grad_norm", 1.0))
        self.backward_simulation_probability = float(
            model_config.get("backward_simulation_probability", 0.5)
        )

        self.denoising_timestep = int(
            model_config.get("denoising_timestep", 1000)
        )
        self.num_denoising_step = int(
            model_config.get("num_denoising_step", 2)   # 蒸馏成为几步的generator
        )
        self.num_train_timesteps = 1000
        self.latent_channel = 4
        self.latent_resolution = int(model_config.get("latent_resolution", 128))
        self.weight_dtype = torch.float32
        self.compute_dtype = torch.bfloat16
        self.generator_gradient_checkpointing = bool(
            model_config.get("generator_gradient_checkpointing", False)
        )
        # SDXL is substantially smaller than the FLUX/SD3.5 backbones.  Keep
        # Refiner checkpointing optional (off by default) to avoid replaying
        # every endpoint VJP forward when the available memory can hold it.
        self.refiner_gradient_checkpointing = bool(
            model_config.get("refiner_gradient_checkpointing", False)
        )

        self.refiner_gen_weight = float(
            dual_config.get("gen_weight", dual_config.get("train_weight", 1.0))
        )
        self.refiner_real_weight = float(
            dual_config.get("real_weight", dual_config.get("train_weight", 1.0))
        )
        self.dmd_weight = float(dual_config.get("dmd_weight", 1.0))
        self.isg_weight = float(
            dual_config.get("rc_isg_weight", dual_config.get("isg_weight", 0.2))
        )
        self.dmd_normalizer_eps = float(
            dual_config.get("dmd_normalizer_eps", 1.0e-5)
        )
        # The original teacher-targeted DMD remains unchanged.  Real-data
        # supervision enters only through the independent T2D-flow path below.
        self.t2d_flow_weight = float(t2d_config.get("weight", 0.25))    # default 0.25，可以将其设置为0做消融
        self.t2d_flow_scale = float(t2d_config.get("scale", 1.0))
        self.t2d_flow_warmup_updates = int(
            t2d_config.get("warmup_updates", 300)
        )
        self.t2d_flow_min_timestep = int(
            t2d_config.get("min_timestep", 20)
        )
        self.t2d_flow_max_timestep = int(
            t2d_config.get("max_timestep", 500)
        )
        # Source-only ablation: keep the query-noising and target unchanged.
        self.t2d_flow_source_only = bool(
            t2d_config.get("source_only", False)
        )
        self.t2d_flow_anchor_probability = float(
            t2d_config.get("anchor_probability", 0.5)
        )
        self.t2d_flow_bridge_noise_std = float(
            t2d_config.get("bridge_noise_std", 0.0)
        )
        self.t2d_flow_max_dmd_ratio = float(
            t2d_config.get("max_dmd_ratio", 0.3)
        )
        # Decouple CFG from the real-data correction.  The T2D-flow base
        # reference (teacher reconstruction) uses this low guidance instead of
        # the DMD teacher CFG.  With base_guidance=1.0 the learned flow
        # (real - teacher@low_cfg) carries only genuine texture/structure
        # corrections, not a negative-CFG component that would otherwise
        # suppress the classifier-free guidance effect driven by DMD.
        self.t2d_flow_base_guidance = float(
            t2d_config.get("base_guidance", 1.0)
        )
        # Principled 4-point SOTA Bridge-T2D settings:
        #   1) base_guidance=1.0 matched across reconstruction, bridge base & student injection (g_w == 0)
        #   2) residual_bridge_target + zero_dc: (1 - a) * ZeroDC(z_real - z_T)
        #   3) snr_balanced_rreal_loss: population-normalized clamped-SNR bridge MSE
        #   4) student_snr_modulation: continuous sqrt(alpha_bar_t) / mean(sqrt(alpha_bar)) physical scaling
        self.t2d_flow_residual_bridge_target = bool(
            t2d_config.get("residual_bridge_target", True)
        )
        self.t2d_flow_zero_dc = bool(
            t2d_config.get("zero_dc", True)
        )
        self.t2d_flow_snr_balanced_rreal_loss = bool(
            t2d_config.get("snr_balanced_rreal_loss", True)
        )
        self.t2d_flow_snr_weight_min = float(
            t2d_config.get("snr_weight_min", 0.2)
        )
        self.t2d_flow_snr_weight_max = float(
            t2d_config.get("snr_weight_max", 5.0)
        )
        self.t2d_flow_student_snr_modulation = bool(
            t2d_config.get("student_snr_modulation", True)
        )
        # Automatic in-training exact function-space Polyak-Ruppert ergodic save.
        self.t2d_flow_save_final_swa = bool(
            t2d_config.get("save_final_swa", True)
        )
        self.t2d_flow_swa_num_nodes = int(
            t2d_config.get("swa_num_nodes", 5)
        )
        self.t2d_flow_swa_tail_start_fraction = float(
            t2d_config.get("swa_tail_start_fraction", 1.0 / 3.0)
        )
        self.t2d_flow_swa_filename = str(
            t2d_config.get("swa_filename", "ckpt_model_swa5.pth")
        )

        self.min_train_timestep = int(
            dual_config.get("min_train_timestep", 20)
        )
        self.max_train_timestep = int(
            dual_config.get("max_train_timestep", 980)
        )
        self.dmd_teacher_guidance = float(
            dual_config.get("dmd_teacher_guidance", 8.0)
        )
        self.dmd_teacher_random_guidance = bool(
            dual_config.get("dmd_teacher_random_guidance", False)
        )
        self.dmd_teacher_guidance_min = float(
            dual_config.get("dmd_teacher_guidance_min", 3.0)
        )
        self.dmd_teacher_guidance_max = float(
            dual_config.get("dmd_teacher_guidance_max", 10.0)
        )
        self.isg_guidance_min = float(
            dual_config.get("isg_guidance_min", 3.0)
        )
        self.isg_guidance_max = float(
            dual_config.get("isg_guidance_max", 15.0)
        )

        self.generator_swd_weight = float(swd_config.get("weight", 0.25))    # 0.25
        self.generator_swd_num_projections = int(
            swd_config.get("num_projections", 1024)
        )
        self.generator_swd_num_patches_sample = int(
            swd_config.get("num_patches_sample", 0)
        )
        self.generator_swd_patch_sizes = tuple(
            int(value) for value in swd_config.get("patch_sizes", (8, 4))
        )
        self.generator_swd_patch_weights = tuple(
            float(value)
            for value in swd_config.get("patch_weights", (1.0, 0.3))
        )
        self.generator_swd_low_weight = float(
            swd_config.get("low_weight", 0.5)
        )
        self.generator_swd_mid_weight = float(
            swd_config.get("mid_weight", 0.7)
        )
        self.generator_swd_high_weight = float(
            swd_config.get("high_weight", 1.0)
        )
        self.use_8bit_adamw = bool(
            self.config["optimizer"].get("use_8bit_adamw", False)
        )
        self._validate_runtime_config()

    def _validate_runtime_config(self):
        positive = {
            "generator_update_interval": self.GD,
            "refiner_accumulation_steps": self.refiner_accumulation_steps,
            "generator_accumulation_steps": self.generator_accumulation_steps,
            "global_batch_size": self.global_batch_size,
            "num_total_iters": self.num_total_iters,
            "save_interval": self.save_interval,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if self.log_interval <= 0 or self.image_log_interval <= 0:
            raise ValueError("log_interval and image_log_interval must be positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        if self.global_batch_size % self.world_size != 0:
            raise ValueError("global_batch_size must be divisible by world_size.")
        if not 0.0 <= self.backward_simulation_probability <= 1.0:
            raise ValueError("backward_simulation_probability must be in [0,1].")
        if not (
            0 <= self.min_train_timestep
            < self.max_train_timestep
            < self.num_train_timesteps
        ):
            raise ValueError("The DMD/refiner timestep interval is invalid.")
        if self.dmd_teacher_guidance < 1.0:
            raise ValueError("SDXL DMD Teacher CFG must be at least 1.")
        if not (
            1.0
            <= self.dmd_teacher_guidance_min
            <= self.dmd_teacher_guidance_max
        ):
            raise ValueError(
                "DMD Teacher guidance interval must satisfy 1 <= min <= max."
            )
        if not 1.0 <= self.isg_guidance_min <= self.isg_guidance_max:
            raise ValueError("ISG guidance interval must satisfy 1 <= min <= max.")
        for name, value in {
            "dmd_weight": self.dmd_weight,
            "isg_weight": self.isg_weight,
            "t2d_flow_weight": self.t2d_flow_weight,
            "generator_swd_weight": self.generator_swd_weight,
            "refiner_gen_weight": self.refiner_gen_weight,
            "refiner_real_weight": self.refiner_real_weight,
        }.items():
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if (
            self.dmd_weight
            + self.isg_weight
            + self.t2d_flow_weight
            + self.generator_swd_weight
        ) <= 0.0:
            raise ValueError("At least one Generator loss must be enabled.")
        if self.t2d_flow_scale < 0.0:
            raise ValueError("t2d_flow.scale must be non-negative.")
        if self.t2d_flow_warmup_updates < 0:
            raise ValueError("t2d_flow.warmup_updates must be non-negative.")
        if not (
            0 <= self.t2d_flow_min_timestep
            <= self.t2d_flow_max_timestep
            < self.num_train_timesteps
        ):
            raise ValueError("t2d_flow timestep interval is invalid.")
        if not 0.0 <= self.t2d_flow_anchor_probability <= 1.0:
            raise ValueError("t2d_flow.anchor_probability must be in [0,1].")
        if self.t2d_flow_bridge_noise_std < 0.0:
            raise ValueError("t2d_flow.bridge_noise_std must be non-negative.")
        if self.t2d_flow_max_dmd_ratio < 0.0:
            raise ValueError("t2d_flow.max_dmd_ratio must be non-negative.")
        if self.t2d_flow_base_guidance < 1.0:
            raise ValueError("t2d_flow.base_guidance must be at least 1.0.")
        if not (
            0.0 < self.t2d_flow_snr_weight_min <= self.t2d_flow_snr_weight_max
        ):
            raise ValueError(
                "t2d_flow SNR weight bounds must satisfy 0 < min <= max."
            )
        if self.t2d_flow_swa_num_nodes < 0:
            raise ValueError("t2d_flow.swa_num_nodes must be non-negative.")
        if not 0.0 <= self.t2d_flow_swa_tail_start_fraction <= 1.0:
            raise ValueError(
                "t2d_flow.swa_tail_start_fraction must be in [0, 1]."
            )
        if (
            not self.generator_swd_patch_sizes
            or len(self.generator_swd_patch_sizes)
            != len(self.generator_swd_patch_weights)
        ):
            raise ValueError("SWD patch sizes and weights must be paired.")
        if self.generator_swd_num_projections <= 0:
            raise ValueError("generator_swd.num_projections must be positive.")
        if self.generator_swd_num_patches_sample < 0:
            raise ValueError("generator_swd.num_patches_sample must be >= 0.")
        if any(value <= 0 for value in self.generator_swd_patch_sizes):
            raise ValueError("generator_swd patch sizes must be positive.")
        if any(value < 0.0 for value in self.generator_swd_patch_weights):
            raise ValueError("generator_swd patch weights must be non-negative.")
        if any(
            value < 0.0
            for value in (
                self.generator_swd_low_weight,
                self.generator_swd_mid_weight,
                self.generator_swd_high_weight,
            )
        ):
            raise ValueError("generator_swd frequency weights must be non-negative.")
        if self.generator_swd_weight > 0.0 and (
            sum(self.generator_swd_patch_weights) <= 0.0
            or (
                self.generator_swd_low_weight
                + self.generator_swd_mid_weight
                + self.generator_swd_high_weight
            )
            <= 0.0
        ):
            raise ValueError("Enabled generator_swd needs positive weights.")
        generator_period = self.GD * self.generator_accumulation_steps
        for label, value in (
            ("save_interval", self.save_interval),
            ("num_total_iters", self.num_total_iters),
        ):
            if value % self.refiner_accumulation_steps != 0:
                raise ValueError(
                    f"{label} must end a Refiner accumulation window."
                )
            if value % generator_period != 0:
                raise ValueError(
                    f"{label} must end a Generator accumulation window."
                )

    def _init_resume(self):
        self.resume = False
        self.last_iter = 0
        if self.rank == 0:
            os.makedirs(self.save_path, exist_ok=True)
        dist.barrier()
        last_iter_path = osp.join(self.save_path, "last_iter")
        if not osp.exists(last_iter_path):
            return
        with open(last_iter_path, encoding="utf-8") as handle:
            self.last_iter = int(handle.read().strip())
        self.resume = True
        self.resume_model_path = osp.join(
            self.save_path, f"ckpt_model_{self.last_iter}.pth"
        )
        self.resume_lora_gen_path = osp.join(
            self.save_path, f"ckpt_lora_gen_{self.last_iter}.pth"
        )
        self.resume_lora_real_path = osp.join(
            self.save_path, f"ckpt_lora_real_{self.last_iter}.pth"
        )
        self.resume_training_path = osp.join(
            self.save_path, f"ckpt_training_{self.last_iter}.pth"
        )
        self.resume_rng_path = osp.join(
            self.save_path,
            f"ckpt_rng_rank{self.rank}_{self.last_iter}.pth",
        )

    @staticmethod
    def _cycle_dataloader(
        dataloader, sampler, batch_sampler, consumed_batches=0
    ):
        batches_per_epoch = batch_sampler.full_num_batches
        if batches_per_epoch <= 0:
            raise RuntimeError("The distributed dataloader has no batches.")
        epoch, first_batch = divmod(
            int(consumed_batches), batches_per_epoch
        )
        while True:
            sampler.set_epoch(epoch)
            batch_sampler.start_batch = first_batch
            for batch in dataloader:
                yield batch
            epoch += 1
            first_batch = 0

    def _build_dataloaders(self):
        dataset = SDImageDatasetLMDBwoTokenizer(
            dataset_path=self.config["paths"]["dataset"]
        )
        self.dataset_size = len(dataset)
        batch_size = self.global_batch_size // self.world_size
        persistent = self.num_workers > 0
        denoising_sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            seed=self.seed,
        )
        real_sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            seed=self.seed,
        )
        # DataLoader iterator construction samples a worker base seed.  Keep
        # that bookkeeping off the global Torch RNG so resuming does not shift
        # the random stream used by diffusion timesteps/noise/CFG branches.
        self.denoising_loader_generator = torch.Generator()
        self.denoising_loader_generator.manual_seed(self.seed)
        self.real_loader_generator = torch.Generator()
        self.real_loader_generator.manual_seed(self.seed)
        common = dict(
            dataset=dataset,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=persistent,
            collate_fn=default_collate,
        )
        denoising_batch_sampler = OffsetBatchSampler(
            denoising_sampler, batch_size=batch_size, drop_last=False
        )
        real_batch_sampler = OffsetBatchSampler(
            real_sampler, batch_size=batch_size, drop_last=False
        )
        self.checkpoint_spec["data"] = {
            "dataset_path": str(self.config["paths"]["dataset"]),
            "dataset_size": self.dataset_size,
            "global_batch_size": self.global_batch_size,
            "per_rank_batch_size": batch_size,
            "world_size": self.world_size,
            "batches_per_epoch": denoising_batch_sampler.full_num_batches,
            "resume_position": "derived_from_completed_outer_iterations",
        }
        denoising_loader = DataLoader(
            batch_sampler=denoising_batch_sampler,
            generator=self.denoising_loader_generator,
            **common,
        )
        real_loader = DataLoader(
            batch_sampler=real_batch_sampler,
            generator=self.real_loader_generator,
            **common,
        )
        self.denoising_dataloader = self._cycle_dataloader(
            denoising_loader,
            denoising_sampler,
            denoising_batch_sampler,
            consumed_batches=self.last_iter,
        )
        self.real_dataloader = self._cycle_dataloader(
            real_loader,
            real_sampler,
            real_batch_sampler,
            consumed_batches=self.last_iter,
        )
        self.batch_size = batch_size

    @staticmethod
    def _canonical_parameter_index(named_parameters, label):
        index = {}
        for name, parameter in named_parameters.items():
            canonical = _canonicalize_lora_key(name)
            if canonical in index:
                raise RuntimeError(
                    f"Duplicate canonical key in {label}: {canonical}"
                )
            index[canonical] = (name, parameter)
        return index

    def _build_models(self):
        teacher_path = self.config["paths"]["pretrained_model"]
        model_config = self.config.get("model", {})
        lora_config_dict = model_config.get("lora", self.config.get("lora", {}))
        rank = int(lora_config_dict.get("rank", 64))
        alpha = int(lora_config_dict.get("alpha", rank))
        target_modules = lora_config_dict.get(
            "target_modules",
            [
                "to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out",
                "ff.net.0.proj", "ff.net.2", "conv1", "conv2",
                "conv_shortcut", "downsamplers.0.conv", "upsamplers.0.conv",
                "time_emb_proj",
            ],
        )
        self.lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            init_lora_weights=lora_config_dict.get("init_lora_weights", True),
            lora_dropout=float(lora_config_dict.get("dropout", 0.0)),
        )

        self.noise_scheduler = DDIMScheduler.from_pretrained(
            teacher_path, subfolder="scheduler"
        )
        prediction_type = str(
            getattr(self.noise_scheduler.config, "prediction_type", "epsilon")
        )
        if prediction_type != "epsilon":
            raise ValueError(
                "SDXL T2D-flow derives every field in epsilon parameterization; "
                f"scheduler prediction_type={prediction_type!r}."
            )
        if int(self.noise_scheduler.config.num_train_timesteps) != 1000:
            raise ValueError("This trainer expects the native 1000-step SDXL scheduler.")
        self.alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            self.device, dtype=torch.float32
        )
        step_interval = self.denoising_timestep // self.num_denoising_step
        anchors = list(
            range(self.denoising_timestep - 1, 0, -step_interval)
        )[: self.num_denoising_step]
        if len(anchors) != self.num_denoising_step:
            raise RuntimeError("Could not construct the requested SDXL anchors.")
        self.denoising_step_list = torch.tensor(
            anchors, device=self.device, dtype=torch.long
        )

        # Training consumes precomputed latents.  Only rank 0 needs a VAE for
        # periodic visualization; keeping four unused FP32 VAEs wastes memory.
        self.vae = None
        scaling_factor = torch.zeros(
            (), device=self.device, dtype=torch.float32
        )
        if self.rank == 0:
            self.vae = AutoencoderKL.from_pretrained(
                teacher_path, subfolder="vae", torch_dtype=torch.float32
            ).to(self.device)
            self.vae.eval().requires_grad_(False)
            scaling_factor.fill_(float(self.vae.config.scaling_factor))
            try:
                self.vae.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        dist.broadcast(scaling_factor, src=0)
        self.scaling_factor = float(scaling_factor.item())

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
        encoder_one = encoder_cls_one.from_pretrained(
            teacher_path, subfolder="text_encoder"
        )
        encoder_two = encoder_cls_two.from_pretrained(
            teacher_path, subfolder="text_encoder_2"
        )
        self.text_encoders = [encoder_one, encoder_two]
        self.tokenizers = [tokenizer_one, tokenizer_two]
        for encoder in self.text_encoders:
            encoder.eval().requires_grad_(False).to(self.device)
        with torch.no_grad():
            empty_prompt, empty_pooled = encode_prompt(
                [""], self.text_encoders, self.tokenizers
            )
        self.empty_prompt_embeds = empty_prompt.detach().to(self.device)
        self.empty_pooled_prompt_embeds = empty_pooled.detach().to(self.device)

        generator = UNet2DConditionModel.from_pretrained(
            teacher_path, subfolder="unet", torch_dtype=self.weight_dtype
        )
        generator.requires_grad_(False)
        if self.generator_gradient_checkpointing:
            generator.enable_gradient_checkpointing()
        generator = get_peft_model(generator, copy.deepcopy(self.lora_config))
        for name, parameter in generator.named_parameters():
            parameter.requires_grad_("lora_" in name)
        generator = generator.to(self.device).train()
        try:
            generator.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        self.generator_peft = generator
        self.generator_lora_params = {
            name: parameter
            for name, parameter in generator.named_parameters()
            if "lora_" in name
        }
        if not self.generator_lora_params:
            raise RuntimeError("The SDXL Generator has no LoRA parameters.")
        generator_index = self._canonical_parameter_index(
            self.generator_lora_params, "Generator LoRA"
        )

        refiner = UNet2DConditionModel.from_pretrained(
            teacher_path, subfolder="unet", torch_dtype=self.weight_dtype
        )
        refiner.requires_grad_(False)
        if self.refiner_gradient_checkpointing:
            refiner.enable_gradient_checkpointing()
        refiner = get_peft_model(refiner, copy.deepcopy(self.lora_config))
        for name, parameter in refiner.named_parameters():
            parameter.requires_grad_("lora_" in name)
        refiner = refiner.to(self.device).train()
        try:
            refiner.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        self.refiner_peft = refiner
        self.refiner_staging_params = {
            name: parameter
            for name, parameter in refiner.named_parameters()
            if "lora_" in name
        }
        refiner_index = self._canonical_parameter_index(
            self.refiner_staging_params, "Refiner staging LoRA"
        )
        if set(generator_index) != set(refiner_index):
            raise RuntimeError("Generator and Refiner LoRA layouts differ.")
        shape_mismatch = [
            key for key in generator_index
            if generator_index[key][1].shape != refiner_index[key][1].shape
        ]
        if shape_mismatch:
            raise RuntimeError(
                f"Generator/Refiner LoRA shapes differ: {shape_mismatch[:8]}"
            )

        self.lora_gen_params = DotSafeParameterDict().to(self.device)
        self.lora_real_params = DotSafeParameterDict().to(self.device)
        for name, staging_parameter in self.refiner_staging_params.items():
            canonical = _canonicalize_lora_key(name)
            generator_parameter = generator_index[canonical][1]
            self.lora_gen_params[name] = nn.Parameter(
                generator_parameter.detach().float().clone()
            )
            self.lora_real_params[name] = nn.Parameter(
                staging_parameter.detach().float().clone()
            )
        self.lora_gen_params.to(self.device)
        self.lora_real_params.to(self.device)

        nonzero_dropout = []
        for model_name, module_root in (
            ("Generator", generator), ("Refiner", refiner)
        ):
            nonzero_dropout.extend(
                (f"{model_name}.{name}", float(module.p))
                for name, module in module_root.named_modules()
                if isinstance(module, nn.Dropout) and float(module.p) != 0.0
            )
        if nonzero_dropout:
            raise ValueError(
                "Staged endpoint gradients require deterministic Generator "
                f"forwards; non-zero dropout: {nonzero_dropout[:8]}"
            )

        auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy, min_num_params=1_000_000
        )
        fsdp_mp = MixedPrecision(
            param_dtype=self.compute_dtype,
            reduce_dtype=self.compute_dtype,
            buffer_dtype=self.compute_dtype,
            cast_forward_inputs=True,
        )
        generator_ignored = _collect_fsdp_ignored_lora_modules(
            generator, self.generator_lora_params
        )
        refiner_ignored = _collect_fsdp_ignored_lora_modules(
            refiner, self.refiner_staging_params
        )
        self.model = FSDP(
            generator,
            device_id=self.local_rank,
            sharding_strategy=torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=auto_wrap_policy,
            use_orig_params=True,
            mixed_precision=fsdp_mp,
            ignored_modules=generator_ignored,
        )
        self.refiner_model = FSDP(
            refiner,
            device_id=self.local_rank,
            sharding_strategy=torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=auto_wrap_policy,
            use_orig_params=True,
            mixed_precision=fsdp_mp,
            ignored_modules=refiner_ignored,
        )
        refiner_parameter_ids = {
            id(parameter) for parameter in self.refiner_model.parameters()
        }
        stale_refiner_parameters = [
            name for name, parameter in self.refiner_staging_params.items()
            if id(parameter) not in refiner_parameter_ids
        ]
        if stale_refiner_parameters:
            raise RuntimeError(
                "Refiner staging references became stale after FSDP: "
                f"{stale_refiner_parameters[:8]}"
            )
        self._current_adapter = None
        self._broadcast_trainable_parameters()
        initial_gap = torch.zeros((), device=self.device, dtype=torch.float32)
        for refiner_name, rgen_parameter in self.lora_gen_params.items():
            canonical = _canonicalize_lora_key(refiner_name)
            generator_parameter = generator_index[canonical][1]
            initial_gap = torch.maximum(
                initial_gap,
                (
                    rgen_parameter.detach().float()
                    - generator_parameter.detach().float()
                ).abs().max(),
            )
        dist.all_reduce(initial_gap, op=dist.ReduceOp.MAX)
        if initial_gap.item() != 0.0:
            raise RuntimeError(
                "R_gen must initialize exactly from Generator LoRA; "
                f"global max gap={initial_gap.item():.3e}."
            )
        self.switch_lora("gen")

        self.checkpoint_spec = self._make_checkpoint_spec(
            teacher_path, rank, alpha, target_modules
        )
        if self.rank == 0:
            dmd_guidance = (
                f"U({self.dmd_teacher_guidance_min:.2f},"
                f"{self.dmd_teacher_guidance_max:.2f})"
                if self.dmd_teacher_random_guidance
                else f"{self.dmd_teacher_guidance:.2f}"
            )
            print(
                "SDXL low/mid T2D flow: R_gen=online fake field; "
                "DMD/ISG=frozen-Teacher baseline; "
                f"source-only={self.t2d_flow_source_only}; "
                f"FD-SWD weight={self.generator_swd_weight:.4f}; "
                f"T2D scale={self.t2d_flow_scale:.3f}, "
                f"max-DMD-ratio={self.t2d_flow_max_dmd_ratio:.3f}; "
                f"matched DMD/T2D Teacher CFG={dmd_guidance}; "
                "no GAN/IDA/EMA."
            )

    def _make_checkpoint_spec(self, teacher_path, rank, alpha, target_modules):
        return {
            "seed": self.seed,
            "architecture": "UNet2DConditionModel",
            "teacher_model": str(teacher_path),
            "scheduler_class": type(self.noise_scheduler).__name__,
            "prediction_type": "epsilon",
            "num_total_iters": self.num_total_iters,
            "generator_update_interval": self.GD,
            "backward_simulation_probability": (
                self.backward_simulation_probability
            ),
            "four_step_anchors": self.denoising_step_list.cpu().tolist(),
            "generator_gradient_checkpointing": (
                self.generator_gradient_checkpointing
            ),
            "refiner_gradient_checkpointing": (
                self.refiner_gradient_checkpointing
            ),
            "lora_rank": int(rank),
            "lora_alpha": int(alpha),
            "target_modules": sorted(map(str, target_modules)),
            "generator": "LoRA_only",
            "R_gen": {
                "complete_field": "Teacher+LoRA_gen",
                "target": "generator_distribution_epsilon",
                "guidance": 1.0,
                "dmd_role": "fake_field",
            },
            "DMD_teacher_guidance": (
                [
                    self.dmd_teacher_guidance_min,
                    self.dmd_teacher_guidance_max,
                ]
                if self.dmd_teacher_random_guidance
                else self.dmd_teacher_guidance
            ),
            "DMD_timestep_support": [
                self.min_train_timestep,
                self.max_train_timestep,
            ],
            "DMD_normalizer_eps": self.dmd_normalizer_eps,
            "ISG_teacher_guidance": [
                self.isg_guidance_min,
                self.isg_guidance_max,
            ],
            "R_real": {
                "role": "content_aligned_teacher_to_data_flow",
                "conditioning": "matched_base_guidance_decoupled_from_CFG",
                "teacher_guidance": self.t2d_flow_base_guidance,
                "target": "(1-a)*zero_dc(real_x0-teacher_reconstruction_x0)",
                "residual_bridge_target": self.t2d_flow_residual_bridge_target,
                "zero_dc": self.t2d_flow_zero_dc,
                "snr_balanced_rreal_loss": self.t2d_flow_snr_balanced_rreal_loss,
                "student_snr_modulation": self.t2d_flow_student_snr_modulation,
                # Omit the new key for the default route so existing bridge
                # checkpoints retain their exact manifest compatibility.
                **({"bridge_source_only": True} if self.t2d_flow_source_only else {}),
                "bridge_anchor_probability": self.t2d_flow_anchor_probability,
                "bridge_noise_std": self.t2d_flow_bridge_noise_std,
                "timestep_support": [
                    self.t2d_flow_min_timestep,
                    self.t2d_flow_max_timestep,
                ],
                "generator_scale": self.t2d_flow_scale,
                "generator_warmup_updates": self.t2d_flow_warmup_updates,
                "max_dmd_ratio": self.t2d_flow_max_dmd_ratio,
                "dmd_isg_route": "independent",
            },
            "generator_losses": {
                "DMD": self.dmd_weight,
                "ISG": self.isg_weight,
                "low_mid_T2D_flow": self.t2d_flow_weight,
                "generated_real_FD_SWD": self.generator_swd_weight,
            },
            "refiner_loss_weights": {
                "R_gen": self.refiner_gen_weight,
                "R_real": self.refiner_real_weight,
            },
            "FD_SWD": {
                "num_projections": self.generator_swd_num_projections,
                "num_patches_sample": self.generator_swd_num_patches_sample,
                "patch_sizes": list(self.generator_swd_patch_sizes),
                "patch_weights": list(self.generator_swd_patch_weights),
                "low_weight": self.generator_swd_low_weight,
                "mid_weight": self.generator_swd_mid_weight,
                "high_weight": self.generator_swd_high_weight,
            },
            "accumulation": {
                "generator": self.generator_accumulation_steps,
                "R_gen": self.refiner_accumulation_steps,
                "R_real": self.refiner_accumulation_steps,
            },
            "optimizer": {
                "class": "AdamW8bit" if self.use_8bit_adamw else "AdamW",
                "beta1": float(self.config["optimizer"]["beta1"]),
                "beta2": float(self.config["optimizer"]["beta2"]),
                "eps": float(self.config["optimizer"]["eps"]),
                "weight_decay": float(
                    self.config["optimizer"]["weight_decay"]
                ),
                "max_grad_norm": self.max_grad_norm,
            },
            "lr_scheduler_config": copy.deepcopy(
                self.config["lr_scheduler"]
            ),
            "refiner_lr_scheduler_config": copy.deepcopy(
                self.config.get(
                    "refiner_lr_scheduler", self.config["lr_scheduler"]
                )
            ),
            "forbidden": ["GAN", "IDA", "EMA", "R_real_in_DMD", "R_real_in_ISG"],
        }

    def _build_optimizers(self):
        optimizer_config = self.config["optimizer"]
        optimizer_kwargs = dict(
            lr=1.0,
            betas=(
                float(optimizer_config["beta1"]),
                float(optimizer_config["beta2"]),
            ),
            eps=float(optimizer_config["eps"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
        if self.use_8bit_adamw:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        else:
            optimizer_cls = torch.optim.AdamW
        model_parameter_ids = {id(parameter) for parameter in self.model.parameters()}
        stale = [
            name for name, parameter in self.generator_lora_params.items()
            if id(parameter) not in model_parameter_ids
        ]
        if stale:
            raise RuntimeError(
                f"Generator optimizer would own stale LoRA tensors: {stale[:8]}"
            )
        self.optimizer = optimizer_cls(
            list(self.generator_lora_params.values()), **optimizer_kwargs
        )
        self.optimizer_refiner_gen = optimizer_cls(
            list(self.lora_gen_params.values()), **optimizer_kwargs
        )
        self.optimizer_refiner_real = optimizer_cls(
            list(self.lora_real_params.values()), **optimizer_kwargs
        )

    def _build_lr_schedulers(self):
        scheduler_config = self.config["lr_scheduler"]
        refiner_config = self.config.get(
            "refiner_lr_scheduler", scheduler_config
        )
        self.lr_scheduler = LambdaLR(
            self.optimizer,
            lr_lambda=instantiate_from_config(scheduler_config).schedule,
        )
        self.refiner_gen_lr_scheduler = LambdaLR(
            self.optimizer_refiner_gen,
            lr_lambda=instantiate_from_config(refiner_config).schedule,
        )
        self.refiner_real_lr_scheduler = LambdaLR(
            self.optimizer_refiner_real,
            lr_lambda=instantiate_from_config(refiner_config).schedule,
        )

    def _reset_counters(self):
        self.current_iter = self.last_iter
        self.generator_microbatches = 0
        self.generator_windows = 0
        self.generator_updates = 0
        self.generator_skipped_updates = 0
        self.refiner_gen_microbatches = 0
        self.refiner_real_microbatches = 0
        self.refiner_gen_windows = 0
        self.refiner_real_windows = 0
        self.refiner_gen_updates = 0
        self.refiner_real_updates = 0
        self.refiner_gen_skipped_updates = 0
        self.refiner_real_skipped_updates = 0

    def _condition(self, batch):
        return compute_sdxl_condition(
            batch,
            self.text_encoders,
            self.tokenizers,
            self.empty_prompt_embeds,
            self.empty_pooled_prompt_embeds,
            self.device,
        )

    @staticmethod
    def _batch_latents(batch, device):
        key = "images" if "images" in batch else "image"
        latents = batch[key].to(device=device, dtype=torch.float32)
        if latents.ndim != 4 or latents.shape[1] != 4:
            raise ValueError(
                "SDXL T2D-flow expects precomputed [B,4,H,W] VAE latents; "
                f"got {tuple(latents.shape)} from {key!r}."
            )
        return latents

    def _alpha_sigma(self, timesteps, ndim):
        alpha_bar = self.alphas_cumprod[timesteps.long()].float()
        alpha = alpha_bar.clamp_min(1.0e-12).sqrt()
        sigma = (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        while alpha.ndim < ndim:
            alpha = alpha.unsqueeze(-1)
            sigma = sigma.unsqueeze(-1)
        return alpha, sigma

    def _add_noise(self, clean_latents, noise, timesteps):
        alpha, sigma = self._alpha_sigma(timesteps, clean_latents.ndim)
        return alpha * clean_latents.float() + sigma * noise.float()

    def _x0_from_epsilon(self, noisy_latents, epsilon, timesteps):
        # At t=980/999, z_t and sigma*epsilon nearly cancel before division
        # by a small alpha.  Match the established SDXL implementation and do
        # this algebra in FP64; casting BF16 outputs to FP32 is not sufficient.
        alpha_bar = self.alphas_cumprod[timesteps.long()].double()
        alpha = alpha_bar.clamp_min(1.0e-24).sqrt()
        sigma = (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        while alpha.ndim < noisy_latents.ndim:
            alpha = alpha.unsqueeze(-1)
            sigma = sigma.unsqueeze(-1)
        x0 = (
            noisy_latents.double() - sigma * epsilon.double()
        ) / alpha.clamp_min(1.0e-12)
        return x0.float()

    def _transition(self, x0, epsilon, timesteps):
        return self._add_noise(x0, epsilon, timesteps)

    def _run_unet(self, model, latents, timesteps, condition, guidance=1.0):
        batch_size = latents.shape[0]
        if not torch.is_tensor(guidance):
            guidance = torch.full(
                (batch_size,),
                float(guidance),
                device=latents.device,
                dtype=torch.float32,
            )
        else:
            guidance = guidance.to(
                device=latents.device, dtype=torch.float32
            ).reshape(-1)
            if guidance.numel() == 1:
                guidance = guidance.expand(batch_size)
            elif guidance.numel() != batch_size:
                raise ValueError("CFG scale must be scalar or batch-sized.")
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
                    [condition["uncond_added_cond_kwargs"][key], value],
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
        return output

    @contextlib.contextmanager
    def _compute_context(self, enabled=True):
        with torch.autocast(
            device_type="cuda", dtype=self.compute_dtype, enabled=enabled
        ):
            yield

    def _teacher_epsilon(
        self, latents, timesteps, condition, guidance=1.0
    ):
        if not hasattr(self.refiner_peft, "disable_adapter"):
            raise RuntimeError(
                "PEFT disable_adapter() is required to isolate the Teacher."
            )
        with self.refiner_peft.disable_adapter():
            return self._run_unet(
                self.refiner_model,
                latents,
                timesteps,
                condition,
                guidance,
            )

    def _zero_dc_flow(self, flow):
        """Remove 1x1 global per-channel DC cast while preserving 100% of multi-scale spatial contrast & color."""
        if not self.t2d_flow_zero_dc:
            return flow
        return flow - flow.mean(dim=(2, 3), keepdim=True)

    def _rreal_snr_weights(self, query_timesteps):
        """Population-normalized clamped-SNR weights over [min_timestep, max_timestep] (unbiased even at per-rank bs=1)."""
        t_support = torch.arange(
            self.t2d_flow_min_timestep,
            self.t2d_flow_max_timestep + 1,
            device=self.device,
            dtype=torch.long,
        )
        support_abar = self.alphas_cumprod[t_support].float()
        support_snr_mean = (
            (support_abar / (1.0 - support_abar).clamp_min(1.0e-4))
            .clamp(
                min=self.t2d_flow_snr_weight_min,
                max=self.t2d_flow_snr_weight_max,
            )
            .mean()
            .clamp_min(1.0e-6)
        )
        q_abar = self.alphas_cumprod[query_timesteps.long()].float()
        q_snr = (
            q_abar / (1.0 - q_abar).clamp_min(1.0e-4)
        ).clamp(
            min=self.t2d_flow_snr_weight_min,
            max=self.t2d_flow_snr_weight_max,
        )
        return q_snr / support_snr_mean

    def switch_lora(self, adapter_name):
        parameter_set = getattr(self, f"lora_{adapter_name}_params")
        if set(parameter_set.keys()) != set(self.refiner_staging_params):
            raise RuntimeError(f"Incomplete Refiner adapter: {adapter_name}")
        with torch.no_grad():
            for name, staging_parameter in self.refiner_staging_params.items():
                staging_parameter.copy_(
                    parameter_set[name].to(
                        device=staging_parameter.device,
                        dtype=staging_parameter.dtype,
                    )
                )
        self._current_adapter = adapter_name

    def _refiner_epsilon(
        self, adapter_name, latents, timesteps, condition, guidance=1.0
    ):
        if self._current_adapter != adapter_name:
            self.switch_lora(adapter_name)
        return self._run_unet(
            self.refiner_model,
            latents,
            timesteps,
            condition,
            guidance,
        )

    def _broadcast_trainable_parameters(self):
        if self.world_size == 1:
            return
        with torch.no_grad():
            for parameter in self.generator_lora_params.values():
                dist.broadcast(parameter, src=0)
            for parameter_set in (
                self.lora_gen_params, self.lora_real_params
            ):
                for parameter in parameter_set.values():
                    dist.broadcast(parameter, src=0)

    def _sample_shared_scalar(self, low, high=None, integer=False):
        dtype = torch.long if integer else torch.float32
        value = torch.zeros(1, device=self.device, dtype=dtype)
        if self.rank == 0:
            if integer:
                value.random_(int(low), int(high))
            elif high is None:
                value.fill_(float(low))
            else:
                value.uniform_(float(low), float(high))
        dist.broadcast(value, src=0)
        return value[0]

    def _sample_teacher_guidance(self):
        """Sample the Teacher CFG shared by all ranks.

        DMD and T2D use this same policy so both losses are expressed relative
        to the same guided-Teacher distribution.
        """
        if self.dmd_teacher_random_guidance:
            return float(
                self._sample_shared_scalar(
                    self.dmd_teacher_guidance_min,
                    self.dmd_teacher_guidance_max,
                ).item()
            )
        return self.dmd_teacher_guidance

    def _sample_backward_simulation(self):
        value = self._sample_shared_scalar(0.0, 1.0)
        return bool(value.item() < self.backward_simulation_probability)

    def _sample_generator_state(self, condition, data_latents):
        """Return one rank-consistent SDXL segment input and its anchor."""
        selected_index = int(
            self._sample_shared_scalar(
                0, self.num_denoising_step, integer=True
            ).item()
        )
        batch_size = data_latents.shape[0]
        selected_timestep = int(self.denoising_step_list[selected_index].item())
        selected_timesteps = torch.full(
            (batch_size,),
            selected_timestep,
            device=self.device,
            dtype=torch.long,
        )
        backward_simulation = self._sample_backward_simulation()
        if not backward_simulation:
            noise = torch.randn_like(data_latents)
            noisy = self._add_noise(data_latents, noise, selected_timesteps)
            if selected_timestep == self.num_train_timesteps - 1:
                noisy = noise
            return noisy, selected_timesteps, selected_index, False

        noisy = torch.randn_like(data_latents)
        with torch.no_grad(), self._compute_context():
            for step_index in range(selected_index):
                timestep = int(self.denoising_step_list[step_index].item())
                timesteps = torch.full(
                    (batch_size,), timestep, device=self.device, dtype=torch.long
                )
                epsilon = self._run_unet(
                    self.model, noisy, timesteps, condition, guidance=1.0
                )
                x0 = self._x0_from_epsilon(noisy, epsilon, timesteps)
                next_timestep = int(
                    self.denoising_step_list[step_index + 1].item()
                )
                next_timesteps = torch.full(
                    (batch_size,),
                    next_timestep,
                    device=self.device,
                    dtype=torch.long,
                )
                noisy = self._transition(
                    x0, torch.randn_like(x0), next_timesteps
                ).to(data_latents.dtype)
        return noisy.detach(), selected_timesteps, selected_index, True

    def _generator_forward(self, noisy, timesteps, condition, requires_grad):
        context = contextlib.nullcontext() if requires_grad else torch.no_grad()
        with context, self._compute_context():
            epsilon = self._run_unet(
                self.model, noisy, timesteps, condition, guidance=1.0
            )
        x0 = self._x0_from_epsilon(noisy, epsilon, timesteps)
        return epsilon, x0

    def _compute_rgen_loss(self, generated_x0, condition):
        """Fit Teacher+R_gen to the current Generator endpoint distribution."""
        batch_size = generated_x0.shape[0]
        timesteps = torch.randint(
            self.min_train_timestep,
            self.max_train_timestep + 1,
            (batch_size,),
            device=self.device,
            dtype=torch.long,
        )
        target_epsilon = torch.randn_like(generated_x0, dtype=torch.float32)
        noisy = self._add_noise(
            generated_x0.detach().float(), target_epsilon, timesteps
        )
        self.refiner_model.zero_grad(set_to_none=True)
        self.switch_lora("gen")
        with self._compute_context():
            predicted_epsilon = self._refiner_epsilon(
                "gen", noisy, timesteps, condition, guidance=1.0
            )
        loss = F.mse_loss(
            predicted_epsilon.float(), target_epsilon.float()
        )
        predicted_x0 = self._x0_from_epsilon(
            noisy, predicted_epsilon, timesteps
        )
        return self.refiner_gen_weight * loss, {
            "R_gen_loss": loss.detach(),
            "R_gen_epsilon_error": (
                predicted_epsilon.detach().float() - target_epsilon
            ).abs().mean(),
            "R_gen_x0_error": (
                predicted_x0.detach() - generated_x0.detach().float()
            ).abs().mean(),
        }

    def _sample_t2d_timesteps(self, batch_size):
        return torch.randint(
            self.t2d_flow_min_timestep,
            self.t2d_flow_max_timestep + 1,
            (batch_size,),
            device=self.device,
            dtype=torch.long,
        )

    def _compute_rreal_loss(self, real_x0, condition):
        """Fit R_real on the matched-guidance (w0=base_guidance) bridge to the remaining Zero-DC displacement.

        1) Matched-guidance reference (w0 = base_guidance = 1.0) across reconstruction,
           bridge reference, and R_real adapter so g_w == 0 identically.
        2) Geometrically exact remaining displacement (1 - a) * ZeroDC(z_real - z_T),
           vanishing on real endpoints (a=1) while removing only 1x1 global color cast.
        3) Population-normalized clamped-SNR weighting across query timesteps [20, 500].
        """
        batch_size = real_x0.shape[0]
        base_guidance = self.t2d_flow_base_guidance
        source_timesteps = self._sample_t2d_timesteps(batch_size)
        source_noise = torch.randn_like(real_x0, dtype=torch.float32)
        noisy_real = self._add_noise(
            real_x0.detach().float(), source_noise, source_timesteps
        )
        with torch.no_grad(), torch.autocast(
            device_type="cuda", enabled=False
        ):
            teacher_epsilon = self._teacher_epsilon(
                noisy_real.float(),
                source_timesteps,
                condition,
                guidance=base_guidance,
            ).float()
            teacher_clean = self._x0_from_epsilon(
                noisy_real, teacher_epsilon, source_timesteps
            )
            raw_displacement = real_x0.detach().float() - teacher_clean

            bridge_alpha = torch.rand(
                (batch_size, 1, 1, 1),
                device=self.device,
                dtype=torch.float32,
            )
            anchor_prob = self.t2d_flow_anchor_probability
            if anchor_prob > 0.0:
                selector = torch.rand_like(bridge_alpha)
                bridge_alpha = torch.where(
                    selector < 0.5 * anchor_prob,
                    torch.zeros_like(bridge_alpha),
                    torch.where(
                        selector < anchor_prob,
                        torch.ones_like(bridge_alpha),
                        bridge_alpha,
                    ),
                )
            # Override after sampling to preserve the original RNG draws.
            if self.t2d_flow_source_only:
                bridge_alpha = torch.zeros_like(bridge_alpha)
            bridge_clean = teacher_clean + bridge_alpha * raw_displacement
            if self.t2d_flow_bridge_noise_std > 0.0:
                bridge_clean = bridge_clean + (
                    self.t2d_flow_bridge_noise_std
                    * torch.randn_like(bridge_clean)
                )

            centered_displacement = self._zero_dc_flow(raw_displacement)
            if self.t2d_flow_residual_bridge_target:
                target_full = (1.0 - bridge_alpha) * centered_displacement
            else:
                target_full = centered_displacement

            query_timesteps = self._sample_t2d_timesteps(batch_size)
            query_noise = torch.randn_like(real_x0, dtype=torch.float32)
            noisy_bridge = self._add_noise(
                bridge_clean, query_noise, query_timesteps
            )
            base_epsilon = self._teacher_epsilon(
                noisy_bridge.float(),
                query_timesteps,
                condition,
                guidance=base_guidance,
            ).float()
            base_x0 = self._x0_from_epsilon(
                noisy_bridge, base_epsilon, query_timesteps
            )

        self.refiner_model.zero_grad(set_to_none=True)
        self.switch_lora("real")
        with torch.autocast(device_type="cuda", enabled=False):
            adapted_epsilon = self._refiner_epsilon(
                "real",
                noisy_bridge.float(),
                query_timesteps,
                condition,
                guidance=base_guidance,
            ).float()
            adapted_x0 = self._x0_from_epsilon(
                noisy_bridge, adapted_epsilon, query_timesteps
            )
            predicted_flow = adapted_x0 - base_x0.detach()
            per_sample_mse = (
                predicted_flow.float() - target_full.float()
            ).square().mean(dim=(1, 2, 3))
            if self.t2d_flow_snr_balanced_rreal_loss:
                snr_w = self._rreal_snr_weights(query_timesteps)
                loss = (snr_w * per_sample_mse).mean()
            else:
                loss = per_sample_mse.mean()

        return self.refiner_real_weight * loss, {
            "R_real_loss": loss.detach(),
            "R_real_flow_error": (
                predicted_flow.detach() - target_full
            ).abs().mean(),
            "R_real_flow_abs": predicted_flow.detach().abs().mean(),
            "R_real_target_abs": target_full.abs().mean(),
            "R_real_bridge_alpha_mean": bridge_alpha.detach().mean(),
            "R_real_teacher_guidance": torch.tensor(
                base_guidance, device=self.device
            ),
            "teacher_clean": teacher_clean.detach(),
            "bridge_clean": bridge_clean.detach(),
            "bridge_plus_predicted_flow": (
                bridge_clean + predicted_flow.detach()
            ).detach(),
        }

    def _compute_dmd_loss(
        self, generated_x0, condition, teacher_guidance=None
    ):
        """Original teacher-targeted DMD with online R_gen fake tracking."""
        batch_size = generated_x0.shape[0]
        timesteps = torch.randint(
            self.min_train_timestep,
            self.max_train_timestep + 1,
            (batch_size,),
            device=self.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(generated_x0, dtype=torch.float32)
        noisy = self._add_noise(generated_x0.detach(), noise, timesteps)
        if teacher_guidance is None:
            teacher_guidance = self._sample_teacher_guidance()
        with torch.no_grad(), self._compute_context():
            fake_epsilon = self._refiner_epsilon(
                "gen", noisy, timesteps, condition, guidance=1.0
            ).float()
            teacher_epsilon = self._teacher_epsilon(
                noisy,
                timesteps,
                condition,
                guidance=teacher_guidance,
            ).float()
            fake_x0 = self._x0_from_epsilon(noisy, fake_epsilon, timesteps)
            teacher_x0 = self._x0_from_epsilon(
                noisy, teacher_epsilon, timesteps
            )
            reduce_dims = tuple(range(1, generated_x0.ndim))
            p_teacher = generated_x0.detach().float() - teacher_x0
            p_fake = generated_x0.detach().float() - fake_x0
            normalizer = p_teacher.abs().mean(
                dim=reduce_dims, keepdim=True
            ).clamp_min(self.dmd_normalizer_eps)
            dmd_gradient = torch.nan_to_num(
                (p_teacher - p_fake) / normalizer,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        target = (generated_x0.float() - dmd_gradient.detach()).detach()
        loss = 0.5 * F.mse_loss(generated_x0.float(), target)
        return loss, {
            "DMD_loss": loss.detach(),
            "DMD_gradient_abs": dmd_gradient.detach().abs().mean(),
            "DMD_gradient_norm": dmd_gradient.detach().norm(),
            "DMD_normalizer_min": normalizer.detach().min(),
            "DMD_field_gap": (
                fake_x0.detach() - teacher_x0.detach()
            ).abs().mean(),
            "DMD_teacher_guidance": torch.tensor(
                teacher_guidance, device=self.device
            ),
            "DMD_fake_x0": fake_x0.detach(),
            "DMD_teacher_x0": teacher_x0.detach(),
            "_DMD_gradient": dmd_gradient.detach(),
        }

    def _sample_isg_midpoint(self, current_timestep, previous_timestep):
        margin = 20
        low = int(previous_timestep) + margin
        high = int(current_timestep) - margin + 1
        if low < high:
            return int(self._sample_shared_scalar(low, high, integer=True).item())
        return (int(current_timestep) + int(previous_timestep)) // 2

    def _compute_isg_loss(
        self,
        noisy,
        current_timesteps,
        selected_index,
        generator_epsilon,
        condition,
    ):
        """Baseline two-segment ISG with a frozen-Teacher first segment."""
        batch_size = noisy.shape[0]
        current_timestep = int(
            self.denoising_step_list[selected_index].item()
        )
        if selected_index == self.num_denoising_step - 1:
            previous_timestep = 0
        else:
            previous_timestep = int(
                self.denoising_step_list[selected_index + 1].item()
            )
        midpoint = self._sample_isg_midpoint(
            current_timestep, previous_timestep
        )
        midpoint_timesteps = torch.full(
            (batch_size,), midpoint, device=self.device, dtype=torch.long
        )
        previous_timesteps = torch.full(
            (batch_size,),
            previous_timestep,
            device=self.device,
            dtype=torch.long,
        )
        guidance = float(
            self._sample_shared_scalar(
                self.isg_guidance_min, self.isg_guidance_max
            ).item()
        )
        with torch.no_grad(), self._compute_context():
            teacher_epsilon = self._teacher_epsilon(
                noisy,
                current_timesteps,
                condition,
                guidance=guidance,
            )
            teacher_x0 = self._x0_from_epsilon(
                noisy, teacher_epsilon, current_timesteps
            )
            midpoint_latents = self._transition(
                teacher_x0,
                teacher_epsilon,
                midpoint_timesteps,
            ).to(noisy.dtype)
            midpoint_epsilon = self._run_unet(
                self.model,
                midpoint_latents,
                midpoint_timesteps,
                condition,
                guidance=1.0,
            )
            midpoint_x0 = self._x0_from_epsilon(
                midpoint_latents, midpoint_epsilon, midpoint_timesteps
            )
            target_previous = self._transition(
                midpoint_x0, midpoint_epsilon, previous_timesteps
            )
        direct_x0 = self._x0_from_epsilon(
            noisy, generator_epsilon, current_timesteps
        )
        direct_previous = self._transition(
            direct_x0, generator_epsilon, previous_timesteps
        )
        difference = direct_previous.float() - target_previous.detach().float()
        delta = 1.0e-3
        loss = (
            torch.sqrt(difference.square() + delta * delta) - delta
        ).mean()
        return loss, {
            "ISG_loss": loss.detach(),
            "ISG_guidance": torch.tensor(guidance, device=self.device),
            "ISG_midpoint": torch.tensor(midpoint, device=self.device),
            "ISG_target_previous": target_previous.detach(),
            "ISG_direct_previous": direct_previous.detach(),
        }

    def _t2d_flow_weight(self):
        if self.t2d_flow_weight <= 0.0:
            return 0.0
        warmup = self.t2d_flow_warmup_updates
        if warmup <= 0:
            return self.t2d_flow_weight
        progress = min(1.0, self.refiner_real_updates / float(warmup))
        return self.t2d_flow_weight * progress

    def _compute_t2d_flow_loss(
        self,
        generated_x0,
        condition,
        reference_gradient=None,
        effective_weight=1.0,
        teacher_guidance=None,
        student_timesteps=None,
    ):
        """Inject matched-guidance (w0=1.0), Zero-DC, student-SNR-modulated T2D correction across all 4 steps."""
        batch_size = generated_x0.shape[0]
        base_guidance = self.t2d_flow_base_guidance
        timesteps = self._sample_t2d_timesteps(batch_size)
        probe_noise = torch.randn_like(generated_x0, dtype=torch.float32)
        noisy = self._add_noise(
            generated_x0.detach().float(), probe_noise, timesteps
        )
        self.switch_lora("real")
        with torch.no_grad(), torch.autocast(
            device_type="cuda", enabled=False
        ):
            adapted_epsilon = self._refiner_epsilon(
                "real",
                noisy.float(),
                timesteps,
                condition,
                guidance=base_guidance,
            ).float()
            base_epsilon = self._teacher_epsilon(
                noisy.float(),
                timesteps,
                condition,
                guidance=base_guidance,
            ).float()
            adapted_x0 = self._x0_from_epsilon(
                noisy, adapted_epsilon, timesteps
            )
            base_x0 = self._x0_from_epsilon(
                noisy, base_epsilon, timesteps
            )
            raw_flow = adapted_x0 - base_x0
            centered_flow = self._zero_dc_flow(raw_flow)
            if (
                self.t2d_flow_student_snr_modulation
                and student_timesteps is not None
            ):
                stu_alpha = (
                    self.alphas_cumprod[student_timesteps.long()]
                    .float()
                    .clamp_min(1.0e-12)
                    .sqrt()
                )
                anchor_alpha_mean = (
                    self.alphas_cumprod[self.denoising_step_list.long()]
                    .float()
                    .clamp_min(1.0e-12)
                    .sqrt()
                    .mean()
                    .clamp_min(1.0e-6)
                )
                step_mod = (stu_alpha / anchor_alpha_mean).view(-1, 1, 1, 1)
            else:
                step_mod = 1.0
            proposed_step = (self.t2d_flow_scale * step_mod) * centered_flow

            reduce_dims = tuple(range(1, proposed_step.ndim))
            step_rms_before = proposed_step.square().mean(
                dim=reduce_dims, keepdim=True
            ).sqrt()
            clip_scale = torch.ones_like(step_rms_before)
            if (
                reference_gradient is not None
                and self.t2d_flow_max_dmd_ratio > 0.0
            ):
                reference_rms = reference_gradient.detach().float().square().mean(
                    dim=reduce_dims, keepdim=True
                ).sqrt()
                allowed_rms = (
                    self.t2d_flow_max_dmd_ratio
                    * self.dmd_weight
                    * reference_rms
                )
                weighted_step_rms = abs(float(effective_weight)) * step_rms_before
                clip_scale = torch.minimum(
                    clip_scale,
                    allowed_rms
                    / weighted_step_rms.clamp_min(self.dmd_normalizer_eps),
                )
            proposed_step = torch.nan_to_num(
                proposed_step * clip_scale,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            # target = z_G + step, hence dL/dz_G = -step and gradient descent
            # moves the generated endpoint along the learned T2D direction.
            t2d_gradient = -proposed_step

        target = (generated_x0.float() - t2d_gradient).detach()
        loss = 0.5 * F.mse_loss(generated_x0.float(), target)
        return loss, {
            "T2D_flow_loss": loss.detach(),
            "T2D_raw_flow_abs": raw_flow.detach().abs().mean(),
            "T2D_step_rms_before": step_rms_before.detach().mean(),
            "T2D_clip_scale": clip_scale.detach().mean(),
            "T2D_gradient_abs": t2d_gradient.detach().abs().mean(),
            "T2D_gradient_norm": t2d_gradient.detach().norm(),
            "T2D_teacher_guidance": torch.tensor(
                base_guidance, device=self.device
            ),
        }

    def _compute_swd_loss(self, generated_x0, real_x0):
        return multiscale_freq_decomposed_swd_loss(
            generated_x0,
            real_x0,
            patch_sizes=self.generator_swd_patch_sizes,
            patch_weights=self.generator_swd_patch_weights,
            num_projections=self.generator_swd_num_projections,
            num_patches_sample=self.generator_swd_num_patches_sample,
            low_weight=self.generator_swd_low_weight,
            mid_weight=self.generator_swd_mid_weight,
            high_weight=self.generator_swd_high_weight,
        )

    def _accumulate_staging_lora_gradients(self, adapter_name):
        target_parameters = getattr(self, f"lora_{adapter_name}_params")
        missing = []
        with torch.no_grad():
            for name, staging_parameter in self.refiner_staging_params.items():
                if staging_parameter.grad is None:
                    missing.append(name)
                    continue
                gradient = staging_parameter.grad.detach().float()
                if target_parameters[name].grad is None:
                    target_parameters[name].grad = gradient.clone()
                else:
                    target_parameters[name].grad.add_(gradient)
        missing_flag = torch.tensor(
            int(bool(missing)), device=self.device, dtype=torch.int32
        )
        dist.all_reduce(missing_flag, op=dist.ReduceOp.MAX)
        if missing_flag.item():
            detail = missing[:8] or ["missing on another rank"]
            raise RuntimeError(
                f"R_{adapter_name} staging LoRA has missing gradients: {detail}"
            )
        self.refiner_model.zero_grad(set_to_none=True)

    @staticmethod
    def _copy_flat_gradient(parameters, flat_gradient):
        offset = 0
        for parameter in parameters:
            numel = parameter.grad.numel()
            parameter.grad.copy_(
                flat_gradient.narrow(0, offset, numel).view_as(parameter.grad)
            )
            offset += numel

    def _reduce_gradient_bucket(self, parameters, microbatches):
        flat_gradient = torch.cat(
            [parameter.grad.reshape(-1) for parameter in parameters]
        )
        flat_gradient.div_(float(microbatches))
        dist.all_reduce(flat_gradient, op=dist.ReduceOp.SUM)
        flat_gradient.div_(float(self.world_size))
        self._copy_flat_gradient(parameters, flat_gradient)

    def _synchronize_gradients(
        self,
        named_parameters,
        microbatches,
        label,
        max_bucket_bytes=25 * 1024 * 1024,
    ):
        named_parameters = sorted(list(named_parameters), key=lambda item: item[0])
        if not named_parameters or microbatches <= 0:
            raise RuntimeError(f"{label} has no accumulated gradient.")
        missing = [
            name for name, parameter in named_parameters
            if parameter.grad is None
        ]
        missing_flag = torch.tensor(
            int(bool(missing)), device=self.device, dtype=torch.int32
        )
        dist.all_reduce(missing_flag, op=dist.ReduceOp.MAX)
        if missing_flag.item():
            detail = missing[:8] or ["missing on another rank"]
            raise RuntimeError(f"{label} has missing gradients: {detail}")
        local_count = torch.tensor(
            microbatches, device=self.device, dtype=torch.long
        )
        minimum, maximum = local_count.clone(), local_count.clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        if minimum.item() != maximum.item():
            raise RuntimeError(
                f"{label} accumulation differs across ranks: "
                f"{minimum.item()} vs {maximum.item()}"
            )

        grouped = {}
        for _, parameter in named_parameters:
            grouped.setdefault(
                (parameter.grad.device, parameter.grad.dtype), []
            ).append(parameter)
        for parameters in grouped.values():
            bucket, bucket_bytes = [], 0
            for parameter in parameters:
                gradient_bytes = (
                    parameter.grad.numel() * parameter.grad.element_size()
                )
                if bucket and bucket_bytes + gradient_bytes > max_bucket_bytes:
                    self._reduce_gradient_bucket(bucket, microbatches)
                    bucket, bucket_bytes = [], 0
                bucket.append(parameter)
                bucket_bytes += gradient_bytes
            if bucket:
                self._reduce_gradient_bucket(bucket, microbatches)

        finite = torch.ones((), device=self.device, dtype=torch.int32)
        for _, parameter in named_parameters:
            finite.mul_(torch.isfinite(parameter.grad).all().to(torch.int32))
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        return bool(finite.item())

    def _step_generator_if_ready(self):
        self.generator_microbatches += 1
        if self.generator_microbatches < self.generator_accumulation_steps:
            return False
        self.generator_windows += 1
        finite = self._synchronize_gradients(
            self.generator_lora_params.items(),
            self.generator_microbatches,
            "Generator LoRA",
        )
        stepped = False
        if finite:
            torch.nn.utils.clip_grad_norm_(
                list(self.generator_lora_params.values()), self.max_grad_norm
            )
            self.optimizer.step()
            self.lr_scheduler.step()
            self.generator_updates += 1
            stepped = True
        else:
            self.generator_skipped_updates += 1
            if self.rank == 0:
                print("Skipped Generator LoRA update: non-finite gradients.")
        self.optimizer.zero_grad(set_to_none=True)
        self.generator_microbatches = 0
        return stepped

    def _step_refiner_if_ready(self, adapter_name):
        counter_name = f"refiner_{adapter_name}_microbatches"
        microbatches = getattr(self, counter_name)
        if microbatches < self.refiner_accumulation_steps:
            return False
        setattr(
            self,
            f"refiner_{adapter_name}_windows",
            getattr(self, f"refiner_{adapter_name}_windows") + 1,
        )
        parameter_set = getattr(self, f"lora_{adapter_name}_params")
        optimizer = getattr(self, f"optimizer_refiner_{adapter_name}")
        scheduler = getattr(self, f"refiner_{adapter_name}_lr_scheduler")
        finite = self._synchronize_gradients(
            parameter_set.items(),
            microbatches,
            f"R_{adapter_name} LoRA",
        )
        stepped = False
        if finite:
            torch.nn.utils.clip_grad_norm_(
                list(parameter_set.values()), self.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            setattr(
                self,
                f"refiner_{adapter_name}_updates",
                getattr(self, f"refiner_{adapter_name}_updates") + 1,
            )
            stepped = True
        else:
            setattr(
                self,
                f"refiner_{adapter_name}_skipped_updates",
                getattr(self, f"refiner_{adapter_name}_skipped_updates") + 1,
            )
            if self.rank == 0:
                print(f"Skipped R_{adapter_name} LoRA update: non-finite gradients.")
        optimizer.zero_grad(set_to_none=True)
        setattr(self, counter_name, 0)
        return stepped

    def train(self):
        """Run SDXL DMD/ISG with low/mid T2D-flow and optional FD-SWD."""
        self.model.train()
        self.refiner_model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer_refiner_gen.zero_grad(set_to_none=True)
        self.optimizer_refiner_real.zero_grad(set_to_none=True)
        self.refiner_model.zero_grad(set_to_none=True)
        if self.last_iter > self.num_total_iters:
            raise RuntimeError(
                f"Checkpoint iter {self.last_iter} exceeds "
                f"num_total_iters={self.num_total_iters}."
            )
        progress = tqdm(
            range(self.last_iter + 1, self.num_total_iters + 1),
            initial=self.last_iter,
            total=self.num_total_iters,
            desc="SDXL low/mid T2D-flow",
            dynamic_ncols=True,
            disable=self.rank != 0,
        )
        interval_start = time.time()
        interval_steps = 0
        for current_iter in progress:
            self.current_iter = int(current_iter)
            compute_generator_gradient = current_iter % self.GD == 0
            denoising_batch = next(self.denoising_dataloader)
            real_batch = next(self.real_dataloader)
            denoising_condition = self._condition(denoising_batch)
            real_condition = self._condition(real_batch)
            denoising_x0 = self._batch_latents(denoising_batch, self.device)
            real_x0 = self._batch_latents(real_batch, self.device)
            noisy, timesteps, selected_index, simulated = (
                self._sample_generator_state(
                    denoising_condition, denoising_x0
                )
            )

            t2d_weight = self._t2d_flow_weight()
            t2d_log = {}

            generator_epsilon, generated_x0 = self._generator_forward(
                noisy,
                timesteps,
                denoising_condition,
                requires_grad=compute_generator_gradient,
            )
            generator_loss = torch.zeros((), device=self.device)
            dmd_log, isg_log = {}, {}
            dmd_loss = torch.zeros((), device=self.device)
            isg_loss = torch.zeros((), device=self.device)
            t2d_loss = torch.zeros((), device=self.device)
            swd_loss = torch.zeros((), device=self.device)
            did_generator_step = False
            if compute_generator_gradient:
                teacher_guidance = None
                if self.dmd_weight > 0.0 or t2d_weight > 0.0:
                    teacher_guidance = self._sample_teacher_guidance()
                if self.dmd_weight > 0.0:
                    dmd_loss, dmd_log = self._compute_dmd_loss(
                        generated_x0,
                        denoising_condition,
                        teacher_guidance=teacher_guidance,
                    )
                if t2d_weight > 0.0:
                    t2d_loss, t2d_log = self._compute_t2d_flow_loss(
                        generated_x0,
                        denoising_condition,
                        reference_gradient=dmd_log.get("_DMD_gradient"),
                        effective_weight=t2d_weight,
                        teacher_guidance=teacher_guidance,
                        student_timesteps=timesteps,
                    )
                if self.isg_weight > 0.0:
                    isg_loss, isg_log = self._compute_isg_loss(
                        noisy,
                        timesteps,
                        selected_index,
                        generator_epsilon,
                        denoising_condition,
                    )
                if self.generator_swd_weight > 0.0:
                    swd_loss = self._compute_swd_loss(
                        generated_x0, real_x0
                    )
                generator_loss = (
                    self.dmd_weight * dmd_loss
                    + self.isg_weight * isg_loss
                    + t2d_weight * t2d_loss
                    + self.generator_swd_weight * swd_loss
                )
                if not generator_loss.requires_grad:
                    raise RuntimeError(
                        "This Generator turn has no active differentiable "
                        "DMD, ISG, T2D-flow, or FD-SWD signal."
                    )
                generator_loss.backward()
                did_generator_step = self._step_generator_if_ready()

            generated_detached = generated_x0.detach().float()

            rgen_loss, rgen_log = self._compute_rgen_loss(
                generated_detached, denoising_condition
            )
            rgen_loss.backward()
            self._accumulate_staging_lora_gradients("gen")
            self.refiner_gen_microbatches += 1
            did_rgen_step = self._step_refiner_if_ready("gen")

            rreal_loss, rreal_log = self._compute_rreal_loss(
                real_x0.detach(), real_condition
            )
            rreal_loss.backward()
            self._accumulate_staging_lora_gradients("real")
            self.refiner_real_microbatches += 1
            did_rreal_step = self._step_refiner_if_ready("real")

            interval_steps += 1
            if current_iter % self.log_interval == 0:
                torch.cuda.synchronize(self.device)
                elapsed = time.time() - interval_start
                average_time = elapsed / max(interval_steps, 1)
                interval_start = time.time()
                interval_steps = 0
                if self.rank == 0:
                    self._print_log(
                        current_iter=current_iter,
                        generator_loss=generator_loss,
                        dmd_loss=dmd_loss,
                        isg_loss=isg_loss,
                        t2d_loss=t2d_loss,
                        t2d_weight=t2d_weight,
                        swd_loss=swd_loss,
                        rgen_loss=rgen_loss,
                        rreal_loss=rreal_loss,
                        dmd_log=dmd_log,
                        isg_log=isg_log,
                        t2d_log=t2d_log,
                        rgen_log=rgen_log,
                        rreal_log=rreal_log,
                        selected_index=selected_index,
                        simulated=simulated,
                        average_time=average_time,
                        did_generator_step=did_generator_step,
                        did_rgen_step=did_rgen_step,
                        did_rreal_step=did_rreal_step,
                    )
                    progress.set_postfix(
                        G=f"{float(generator_loss.detach()):.3e}",
                        DMD=f"{float(dmd_loss.detach()):.2e}",
                        ISG=f"{float(isg_loss.detach()):.2e}",
                        R_gen=f"{float(rgen_loss.detach()):.2e}",
                        R_real=f"{float(rreal_loss.detach()):.2e}",
                    )
            if current_iter % self.image_log_interval == 0:
                if self.rank == 0:
                    self._save_image_log(
                        current_iter,
                        selected_index,
                        generated_detached,
                        real_x0.detach(),
                        rreal_log,
                        denoising_batch["caption"],
                    )
            if current_iter % self.save_interval == 0:
                self.save(current_iter)
        if self.rank == 0:
            progress.close()
        if (
            self.num_total_iters > self.last_iter
            and self.num_total_iters % self.save_interval != 0
        ):
            self.save(self.num_total_iters)
        if self.t2d_flow_save_final_swa:
            self._save_final_swa()

    @staticmethod
    def _scalar(value):
        if torch.is_tensor(value):
            return float(value.detach().float().cpu())
        return float(value)

    def _print_log(self, **values):
        dmd_log = values["dmd_log"]
        isg_log = values["isg_log"]
        t2d_log = values["t2d_log"]
        rgen_log = values["rgen_log"]
        rreal_log = values["rreal_log"]
        print(
            f"iter {values['current_iter']}/{self.num_total_iters}, "
            f"G: {self._scalar(values['generator_loss']):.6f}, "
            f"DMD: {self._scalar(values['dmd_loss']):.3e}, "
            f"ISG: {self._scalar(values['isg_loss']):.3e}, "
            f"T2D-flow: {self._scalar(values['t2d_loss']):.3e}"
            f"*{values['t2d_weight']:.4f}, "
            f"SWD: {self._scalar(values['swd_loss']):.3e}, "
            f"R_gen loss: {self._scalar(values['rgen_loss']):.6f}, "
            f"R_real loss: {self._scalar(values['rreal_loss']):.6f}, "
            f"Rgen eps/x0 err: "
            f"{self._scalar(rgen_log['R_gen_epsilon_error']):.3e}/"
            f"{self._scalar(rgen_log['R_gen_x0_error']):.3e}, "
            f"Rreal flow err/pred/target: "
            f"{self._scalar(rreal_log['R_real_flow_error']):.3e}/"
            f"{self._scalar(rreal_log['R_real_flow_abs']):.3e}/"
            f"{self._scalar(rreal_log['R_real_target_abs']):.3e}, "
            f"Rreal CFG: "
            f"{self._scalar(rreal_log['R_real_teacher_guidance']):.2f}, "
            f"DMD |g|/gap: "
            f"{self._scalar(dmd_log.get('DMD_gradient_abs', 0.0)):.3e}/"
            f"{self._scalar(dmd_log.get('DMD_field_gap', 0.0)):.3e}, "
            f"DMD CFG: "
            f"{self._scalar(dmd_log.get('DMD_teacher_guidance', 0.0)):.2f}, "
            f"T2D flow/clip: "
            f"{self._scalar(t2d_log.get('T2D_raw_flow_abs', 0.0)):.3e}/"
            f"{self._scalar(t2d_log.get('T2D_clip_scale', 0.0)):.3e}, "
            f"T2D CFG: "
            f"{self._scalar(t2d_log.get('T2D_teacher_guidance', 0.0)):.2f}, "
            f"ISG CFG/mid: "
            f"{self._scalar(isg_log.get('ISG_guidance', 0.0)):.2f}/"
            f"{self._scalar(isg_log.get('ISG_midpoint', 0.0)):.0f}, "
            f"T2D |grad|: "
            f"{self._scalar(t2d_log.get('T2D_gradient_abs', 0.0)):.3e}, "
            f"segment: {values['selected_index']} "
            f"({'sim' if values['simulated'] else 'data'}), "
            f"updates G/Rg/Rr: "
            f"{self.generator_updates}/{self.refiner_gen_updates}/"
            f"{self.refiner_real_updates}, "
            f"micro G/Rg/Rr: "
            f"{self.generator_microbatches}/"
            f"{self.refiner_gen_microbatches}/"
            f"{self.refiner_real_microbatches}, "
            f"lr: {self.optimizer.param_groups[0]['lr']:.2e}/"
            f"{self.optimizer_refiner_gen.param_groups[0]['lr']:.2e}/"
            f"{self.optimizer_refiner_real.param_groups[0]['lr']:.2e}, "
            f"step flags G/Rg/Rr: "
            f"{int(values['did_generator_step'])}/"
            f"{int(values['did_rgen_step'])}/"
            f"{int(values['did_rreal_step'])}, "
            f"iter time avg: {values['average_time']:.3f}"
        )

    @torch.no_grad()
    def _decode_latent(self, latent):
        if self.vae is None:
            raise RuntimeError("Only rank 0 owns the image-logging VAE.")
        image = self.vae.decode(
            latent.float() / self.scaling_factor
        ).sample
        image = (image.clamp(-1.0, 1.0) + 1.0) * 127.5
        return image.round().to(torch.uint8)

    def _save_image_log(
        self,
        current_iter,
        selected_index,
        generated_x0,
        real_x0,
        rreal_log,
        captions,
    ):
        """Save generated/real and content-aligned T2D-flow diagnostics."""
        tensors = [generated_x0[:1], real_x0[:1]]
        labels = ["generated_z0", "real_z0"]
        for key, label in (
            ("teacher_clean", "teacher_probe_z0"),
            ("bridge_clean", "T2D_bridge_z0"),
            ("bridge_plus_predicted_flow", "bridge_plus_T2D_flow"),
        ):
            if key in rreal_log:
                tensors.append(rreal_log[key][:1])
                labels.append(label)
        decoded = [self._decode_latent(tensor)[0] for tensor in tensors]
        arrays = [
            value.permute(1, 2, 0).cpu().numpy() for value in decoded
        ]
        grid = np.concatenate(arrays, axis=1)
        output_dir = osp.join(self.save_path, "image_log_t2d_flow")
        os.makedirs(output_dir, exist_ok=True)
        selected_timestep = int(
            self.denoising_step_list[selected_index].item()
        )
        output_path = osp.join(
            output_dir,
            f"{current_iter}-{selected_timestep}.png",
        )
        Image.fromarray(grid).save(output_path)
        label_path = osp.splitext(output_path)[0] + ".txt"
        caption = captions[0] if len(captions) else ""
        with open(label_path, "w", encoding="utf-8") as handle:
            handle.write(" | ".join(labels) + "\n")
            handle.write(str(caption) + "\n")
        print(f"saved SDXL T2D-flow image log: {output_path}")

    @staticmethod
    def _parameter_state(parameter_dict):
        return {
            name: parameter.detach().float().cpu().clone()
            for name, parameter in parameter_dict.items()
        }

    @staticmethod
    def _load_parameter_state(parameter_dict, state, label):
        if set(parameter_dict.keys()) != set(state):
            missing = sorted(set(parameter_dict.keys()) - set(state))
            extra = sorted(set(state) - set(parameter_dict.keys()))
            raise RuntimeError(
                f"{label} checkpoint keys differ; missing={missing[:8]}, "
                f"extra={extra[:8]}"
            )
        with torch.no_grad():
            for name, parameter in parameter_dict.items():
                source = state[name]
                if tuple(source.shape) != tuple(parameter.shape):
                    raise RuntimeError(
                        f"{label} shape mismatch for {name}: "
                        f"{tuple(source.shape)} vs {tuple(parameter.shape)}"
                    )
                parameter.copy_(
                    source.to(device=parameter.device, dtype=parameter.dtype)
                )

    @staticmethod
    def _atomic_torch_save(payload, path):
        temporary = path + ".tmp"
        torch.save(payload, temporary)
        os.replace(temporary, path)

    @staticmethod
    def _torch_load(path):
        # PyTorch 2.6 defaults to weights_only=True, which rejects Python and
        # NumPy RNG tuples.  Older releases do not expose this keyword.
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")

    def _counter_state(self):
        return {
            name: int(getattr(self, name))
            for name in (
                "current_iter",
                "generator_microbatches",
                "generator_windows",
                "generator_updates",
                "generator_skipped_updates",
                "refiner_gen_microbatches",
                "refiner_real_microbatches",
                "refiner_gen_windows",
                "refiner_real_windows",
                "refiner_gen_updates",
                "refiner_real_updates",
                "refiner_gen_skipped_updates",
                "refiner_real_skipped_updates",
            )
        }

    def _rng_state(self):
        return {
            "rank": self.rank,
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(self.device),
        }

    def _assert_checkpoint_boundary(self):
        pending = {
            "generator": self.generator_microbatches,
            "R_gen": self.refiner_gen_microbatches,
            "R_real": self.refiner_real_microbatches,
        }
        if any(pending.values()):
            raise RuntimeError(
                "Refusing to checkpoint pending gradient accumulation: "
                f"{pending}"
            )

    def _save_final_swa(self):
        """Save exact K-node function-space Polyak-Ruppert average as block-concatenated rank-(K*r) LoRA."""
        dist.barrier()
        if self.rank == 0:
            found = []
            for fname in os.listdir(self.save_path):
                match = re.fullmatch(r"ckpt_model_(\d+)\.pth", fname)
                if match:
                    it = int(match.group(1))
                    if 0 < it <= self.num_total_iters:
                        found.append((it, osp.join(self.save_path, fname)))
            found.sort(key=lambda item: item[0])
            if not found:
                print(
                    f"[SDXL Ergodic-SWA] No numeric ckpt_model_<iter>.pth found in {self.save_path}; skipping."
                )
            else:
                max_iter = found[-1][0]
                min_tail_iter = int(
                    round(max_iter * self.t2d_flow_swa_tail_start_fraction)
                )
                tail = [(it, p) for it, p in found if it >= min_tail_iter]
                if not tail:
                    tail = [found[-1]]
                if (
                    self.t2d_flow_swa_num_nodes > 0
                    and len(tail) > self.t2d_flow_swa_num_nodes
                ):
                    raw_idxs = np.round(
                        np.linspace(0, len(tail) - 1, self.t2d_flow_swa_num_nodes)
                    ).astype(int)
                    chosen, used = [], set()
                    for idx in raw_idxs:
                        idx_int = int(idx)
                        if idx_int not in used:
                            used.add(idx_int)
                            chosen.append(tail[idx_int])
                    tail = chosen

                sds = []
                selected_iters = []
                for it, path in tail:
                    pkg = self._torch_load(path)
                    self._verify_checkpoint_package(pkg, "generator_lora")
                    sds.append(pkg["online"])
                    selected_iters.append(it)

                keys = list(sds[0].keys())
                for sd in sds[1:]:
                    if set(sd.keys()) != set(keys):
                        raise RuntimeError(
                            "Inconsistent LoRA keys across ergodic checkpoints."
                        )

                k_count = len(tail)
                base_rank = int(self.lora_config.r)
                base_alpha = int(self.lora_config.lora_alpha)
                scale_factor = 1.0 / math.sqrt(float(k_count))
                concat_sd = {}
                for key in keys:
                    if "lora_A" in key:
                        concat_sd[key] = torch.cat(
                            [sd[key].detach().float().cpu() * scale_factor for sd in sds],
                            dim=0,
                        )
                    elif "lora_B" in key:
                        concat_sd[key] = torch.cat(
                            [sd[key].detach().float().cpu() * scale_factor for sd in sds],
                            dim=1,
                        )
                    else:
                        raise RuntimeError(
                            f"Unexpected non-LoRA-A/B key during ergodic merge: {key}"
                        )

                swa_path = osp.join(self.save_path, self.t2d_flow_swa_filename)
                swa_package = {
                    "role": "generator_lora",
                    "ergodic_swa": True,
                    "ergodic_num_nodes": k_count,
                    "ergodic_iters": selected_iters,
                    "lora_rank": k_count * base_rank,
                    "lora_alpha": k_count * base_alpha,
                    "base_lora_rank": base_rank,
                    "base_lora_alpha": base_alpha,
                    "online": concat_sd,
                    "model": concat_sd,
                    "spec": self.checkpoint_spec,
                }
                self._atomic_torch_save(swa_package, swa_path)
                print(
                    f"saved {k_count}-node ergodic averaged checkpoint to {swa_path} "
                    f"(iters={selected_iters}, rank={k_count * base_rank}, "
                    f"alpha={k_count * base_alpha})"
                )
        dist.barrier()

    def save(self, save_iter):
        self._assert_checkpoint_boundary()
        model_path = osp.join(
            self.save_path, f"ckpt_model_{save_iter}.pth"
        )
        gen_path = osp.join(
            self.save_path, f"ckpt_lora_gen_{save_iter}.pth"
        )
        real_path = osp.join(
            self.save_path, f"ckpt_lora_real_{save_iter}.pth"
        )
        training_path = osp.join(
            self.save_path, f"ckpt_training_{save_iter}.pth"
        )
        rng_path = osp.join(
            self.save_path, f"ckpt_rng_rank{self.rank}_{save_iter}.pth"
        )
        self._atomic_torch_save(self._rng_state(), rng_path)
        # Do not publish last_iter until every rank's RNG continuation exists.
        dist.barrier()
        if self.rank == 0:
            self._atomic_torch_save(
                {
                    "role": "generator_lora",
                    "online": self._parameter_state(
                        self.generator_lora_params
                    ),
                    "spec": self.checkpoint_spec,
                },
                model_path,
            )
            self._atomic_torch_save(
                {
                    "role": "R_gen_complete_fake_epsilon_field",
                    "online": self._parameter_state(self.lora_gen_params),
                    "spec": self.checkpoint_spec,
                },
                gen_path,
            )
            self._atomic_torch_save(
                {
                    "role": "R_real_low_mid_teacher_to_data_flow",
                    "online": self._parameter_state(self.lora_real_params),
                    "spec": self.checkpoint_spec,
                },
                real_path,
            )
            self._atomic_torch_save(
                {
                    "spec": self.checkpoint_spec,
                    "optimizer": self.optimizer.state_dict(),
                    "optimizer_refiner_gen": (
                        self.optimizer_refiner_gen.state_dict()
                    ),
                    "optimizer_refiner_real": (
                        self.optimizer_refiner_real.state_dict()
                    ),
                    "lr_scheduler": self.lr_scheduler.state_dict(),
                    "refiner_gen_lr_scheduler": (
                        self.refiner_gen_lr_scheduler.state_dict()
                    ),
                    "refiner_real_lr_scheduler": (
                        self.refiner_real_lr_scheduler.state_dict()
                    ),
                    "counters": self._counter_state(),
                },
                training_path,
            )
            temporary_last = osp.join(self.save_path, "last_iter.tmp")
            with open(temporary_last, "w", encoding="utf-8") as handle:
                handle.write(str(save_iter))
            os.replace(temporary_last, osp.join(self.save_path, "last_iter"))
            print(f"saved SDXL T2D-flow checkpoint at iter {save_iter}")
        dist.barrier()

    @staticmethod
    def _verify_checkpoint_package(package, role=None):
        if role is not None and package.get("role") != role:
            raise RuntimeError(
                f"Checkpoint role mismatch: {package.get('role')!r} != {role!r}"
            )

    def _load_checkpoint(self):
        paths = (
            self.resume_model_path,
            self.resume_lora_gen_path,
            self.resume_lora_real_path,
            self.resume_training_path,
            self.resume_rng_path,
        )
        missing = [path for path in paths if not osp.exists(path)]
        if missing:
            raise FileNotFoundError(
                f"Incomplete SDXL T2D-flow checkpoint: {missing}"
            )
        model_package = self._torch_load(self.resume_model_path)
        gen_package = self._torch_load(self.resume_lora_gen_path)
        real_package = self._torch_load(self.resume_lora_real_path)
        training_package = self._torch_load(self.resume_training_path)
        rng_package = self._torch_load(self.resume_rng_path)
        self._verify_checkpoint_package(model_package, "generator_lora")
        self._verify_checkpoint_package(
            gen_package, "R_gen_complete_fake_epsilon_field"
        )
        self._verify_checkpoint_package(
            real_package, "R_real_low_mid_teacher_to_data_flow"
        )
        self._verify_checkpoint_package(training_package)
        self._verify_checkpoint_package(rng_package)
        allow_spec_override = bool(
            self.config.get("train", {}).get("allow_spec_override", False)
        )
        expected_spec = dict(self.checkpoint_spec)
        expected_spec.pop("num_total_iters", None)
        for package in (
            model_package, gen_package, real_package, training_package
        ):
            saved_spec = dict(package.get("spec") or {})
            saved_spec.pop("num_total_iters", None)
            if saved_spec != expected_spec and not allow_spec_override:
                raise RuntimeError(
                    "Checkpoint objective/config manifest differs from this run."
                )
        self._load_parameter_state(
            self.generator_lora_params,
            model_package["online"],
            "Generator LoRA",
        )
        self._load_parameter_state(
            self.lora_gen_params, gen_package["online"], "R_gen"
        )
        self._load_parameter_state(
            self.lora_real_params, real_package["online"], "R_real"
        )
        self.optimizer.load_state_dict(training_package["optimizer"])
        self.optimizer_refiner_gen.load_state_dict(
            training_package["optimizer_refiner_gen"]
        )
        self.optimizer_refiner_real.load_state_dict(
            training_package["optimizer_refiner_real"]
        )
        self.lr_scheduler.load_state_dict(
            training_package["lr_scheduler"]
        )
        self.refiner_gen_lr_scheduler.load_state_dict(
            training_package["refiner_gen_lr_scheduler"]
        )
        self.refiner_real_lr_scheduler.load_state_dict(
            training_package["refiner_real_lr_scheduler"]
        )
        for name, value in training_package["counters"].items():
            setattr(self, name, int(value))
        if self.current_iter != self.last_iter:
            raise RuntimeError(
                f"Checkpoint counter iter {self.current_iter} != "
                f"last_iter {self.last_iter}."
            )
        self._assert_checkpoint_boundary()
        if int(rng_package["rank"]) != self.rank:
            raise RuntimeError("Loaded RNG checkpoint belongs to another rank.")
        random.setstate(rng_package["python"])
        np.random.set_state(rng_package["numpy"])
        torch.set_rng_state(rng_package["torch_cpu"])
        torch.cuda.set_rng_state(rng_package["torch_cuda"], self.device)
        self._broadcast_trainable_parameters()
        self.switch_lora("gen")
        dist.barrier()
        if self.rank == 0:
            print(f"resumed SDXL T2D-flow checkpoint at iter {self.last_iter}")

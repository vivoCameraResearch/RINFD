from senseflow.trainer.senseflow_utils import extract_into_tensor
import os
import os.path as osp
import math
import yaml
import numpy as np
import functools
import time
import contextlib
import copy
import re
import uuid
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, default_collate
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
)
from senseflow.utils import instantiate_from_config
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel,
)
from transformers import CLIPTokenizer, PretrainedConfig, T5TokenizerFast
__conditioning_keys__ = {"concat": "c_concat", "crossattn": "c_crossattn", "adm": "y"}
from PIL import Image
import torch.nn as nn
from senseflow.data.senseflow_dataset import LaionText2ImageDataset
from senseflow.data.senseflow_dataset import cycle
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm


_LORA_ADAPTER_SLOT_RE = re.compile(
    r"(?P<prefix>(?:^|\.)(?:lora_A|lora_B|lora_embedding_A|"
    r"lora_embedding_B|lora_magnitude_vector))"
    r"\.[^.]+(?P<suffix>\.(?:weight|bias)$)"
)
_CHECKPOINT_FORMAT = (
    "sd35-large-senseflow-rgen-t2d-rreal-0904-v1-external-cfg"
)


def _canonicalize_lora_key(name):
    """Normalize PEFT/FSDP LoRA names without changing their tensor layout."""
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


def _peft_export_lora_key(name):
    """Match PEFT save format while removing only the adapter slot."""
    key = str(name).replace("._fsdp_wrapped_module.", ".")
    while key.startswith("_fsdp_wrapped_module."):
        key = key[len("_fsdp_wrapped_module."):]
    while key.startswith("module."):
        key = key[len("module."):]
    return _LORA_ADAPTER_SLOT_RE.sub(
        lambda match: match.group("prefix") + match.group("suffix"), key
    )


class DotSafeParameterDict(nn.Module):
    """Parameter container whose public LoRA keys are allowed to contain dots."""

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


def _collect_fsdp_ignored_lora_modules(root_module, named_lora_params):
    """Keep selected LoRA leaves replicated while FSDP shards the backbone."""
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
        direct_ids = {id(candidate) for candidate in owner.parameters(recurse=False)}
        if id(parameter) not in direct_ids:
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
    """Sliced W1 distance between two equally sized empirical vector sets."""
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
    """SDXL-style latent FD-SWD between generated and real z0 patches."""
    prediction = prediction.float()
    target = target.detach().float()
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Generator/real SWD inputs must share [B, C, H, W], got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    batch_size, channels, height, width = prediction.shape
    patch_rows = height // patch_size
    patch_cols = width // patch_size
    if patch_rows == 0 or patch_cols == 0:
        pred_vectors = prediction.permute(0, 2, 3, 1).reshape(-1, channels)
        target_vectors = target.permute(0, 2, 3, 1).reshape(-1, channels)
        return _swd_1d(pred_vectors, target_vectors, num_projections)

    pred_patches = prediction.unfold(2, patch_size, patch_size).unfold(
        3, patch_size, patch_size
    )
    target_patches = target.unfold(2, patch_size, patch_size).unfold(
        3, patch_size, patch_size
    )
    pred_patches = pred_patches.contiguous().view(
        batch_size,
        channels,
        patch_rows * patch_cols,
        patch_size,
        patch_size,
    )
    target_patches = target_patches.contiguous().view(
        batch_size,
        channels,
        patch_rows * patch_cols,
        patch_size,
        patch_size,
    )
    pred_patches = pred_patches.permute(0, 2, 1, 3, 4).reshape(
        batch_size * patch_rows * patch_cols,
        channels,
        patch_size,
        patch_size,
    )
    target_patches = target_patches.permute(0, 2, 1, 3, 4).reshape(
        batch_size * patch_rows * patch_cols,
        channels,
        patch_size,
        patch_size,
    )

    total_patches = pred_patches.shape[0]
    if num_patches_sample > 0 and total_patches > num_patches_sample:
        indices = torch.randperm(
            total_patches, device=prediction.device
        )[:num_patches_sample]
        pred_patches = pred_patches[indices]
        target_patches = target_patches[indices]

    pred_low = pred_patches.mean(dim=(2, 3))
    target_low = target_patches.mean(dim=(2, 3))
    pred_centered = pred_patches - pred_low.unsqueeze(-1).unsqueeze(-1)
    target_centered = target_patches - target_low.unsqueeze(-1).unsqueeze(-1)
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
    num_projections=256,
    num_patches_sample=0,
    low_weight=0.5,
    mid_weight=0.7,
    high_weight=1.0,
):
    """Multi-scale SDXL-style FD-SWD between generated and real z0."""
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


# Copied from diffusers.examples.dreambooth.train_dreambooth_flux
def _sd35_encode_prompt_with_t5(
    text_encoder,
    tokenizer,
    prompt,
    device,
    num_images_per_prompt=1,
):
    prompt = [prompt] if isinstance(prompt, str) else list(prompt)
    batch_size = len(prompt)
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    prompt_embeds = text_encoder(
        text_inputs.input_ids.to(device)
    )[0].to(device=device, dtype=text_encoder.dtype)
    _, sequence_length, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    return prompt_embeds.view(
        batch_size * num_images_per_prompt, sequence_length, -1
    )


def _sd35_encode_prompt_with_clip(
    text_encoder,
    tokenizer,
    prompt,
    device,
    num_images_per_prompt=1,
):
    prompt = [prompt] if isinstance(prompt, str) else list(prompt)
    batch_size = len(prompt)
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    encoder_output = text_encoder(
        text_inputs.input_ids.to(device), output_hidden_states=True
    )
    pooled_prompt_embeds = getattr(encoder_output, "text_embeds", None)
    if pooled_prompt_embeds is None:
        pooled_prompt_embeds = getattr(
            encoder_output, "pooler_output", encoder_output[0]
        )
    prompt_embeds = encoder_output.hidden_states[-2].to(
        device=device, dtype=text_encoder.dtype
    )
    _, sequence_length, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(
        batch_size * num_images_per_prompt, sequence_length, -1
    )
    pooled_prompt_embeds = pooled_prompt_embeds.repeat(
        1, num_images_per_prompt
    ).view(batch_size * num_images_per_prompt, -1)
    return prompt_embeds, pooled_prompt_embeds


@torch.no_grad()
def encode_sd35_prompt(
    prompt,
    text_encoders,
    tokenizers,
    device=None,
    num_images_per_prompt=1,
):
    """Encode SD3.5 prompts with both CLIP encoders and the T5 encoder."""
    prompt = [prompt] if isinstance(prompt, str) else list(prompt)
    device = device if device is not None else text_encoders[-1].device
    clip_prompt_embeds = []
    clip_pooled_prompt_embeds = []
    for tokenizer, text_encoder in zip(tokenizers[:2], text_encoders[:2]):
        prompt_embeds, pooled_prompt_embeds = _sd35_encode_prompt_with_clip(
            text_encoder,
            tokenizer,
            prompt,
            device,
            num_images_per_prompt,
        )
        clip_prompt_embeds.append(prompt_embeds)
        clip_pooled_prompt_embeds.append(pooled_prompt_embeds)
    clip_prompt_embeds = torch.cat(clip_prompt_embeds, dim=-1)
    pooled_prompt_embeds = torch.cat(clip_pooled_prompt_embeds, dim=-1)
    t5_prompt_embeds = _sd35_encode_prompt_with_t5(
        text_encoders[-1],
        tokenizers[-1],
        prompt,
        device,
        num_images_per_prompt,
    )
    clip_prompt_embeds = F.pad(
        clip_prompt_embeds,
        (0, t5_prompt_embeds.shape[-1] - clip_prompt_embeds.shape[-1]),
    )
    prompt_embeds = torch.cat(
        [clip_prompt_embeds, t5_prompt_embeds], dim=-2
    )
    return prompt_embeds, pooled_prompt_embeds


def import_sd35_model_class(
    pretrained_model_name_or_path,
    revision=None,
    subfolder="text_encoder",
):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path,
        subfolder=subfolder,
        revision=revision,
    )
    model_class = text_encoder_config.architectures[0]
    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel
        return CLIPTextModel
    if model_class == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection
        return CLIPTextModelWithProjection
    if model_class == "T5EncoderModel":
        from transformers import T5EncoderModel
        return T5EncoderModel
    raise ValueError(f"{model_class} is not supported for SD3.5.")

class Trainer(object):

    def __init__(self, config_path, save_path):
        self.config = self.load_config(config_path)
        self.save_path = osp.abspath(save_path)

    def load_config(self, config_path):
        assert osp.exists(config_path), "{} does not exist !".format(config_path)
        with open(config_path) as f:
            config = yaml.safe_load(f)
            f.close()
        return config

    def setup(self):
        self.init_seed()
        self.init_distributed()
        self.init_logger()
        self.init_saver()
        self.init_resume()
        self.build_model()
        self.build_dmd2_img_dataloader(global_batch_size = self.world_size)
        self.build_optimizer()
        self.build_lr_scheduler()
        if self.resume:
            self.load_checkpoint()

    def init_resume(self):
        self.resume = False
        self.last_iter = 0
        if not osp.exists(self.save_path) and self.rank == 0:
            os.makedirs(self.save_path)
        last_iter_file = osp.join(self.save_path, "last_iter")
        if not osp.exists(last_iter_file):
            return
        self.resume = True
        with open(last_iter_file) as f:
            self.last_iter = int(f.readlines()[0])
            f.close()
        self.resume_model_ckpt_path = osp.join(
            self.save_path, "ckpt_model_{}.pth".format(self.last_iter)
        )
        self.resume_scheduler_ckpt_path = osp.join(
            self.save_path, "ckpt_scheduler_{}.pth".format(self.last_iter)
        )
        self.resume_lora_real_ckpt_path = osp.join(
            self.save_path, "ckpt_lora_real_{}.pth".format(self.last_iter)
        )
        self.resume_lora_gen_ckpt_path = osp.join(
            self.save_path, "ckpt_lora_gen_{}.pth".format(self.last_iter)
        )
        self.resume_manifest_path = osp.join(
            self.save_path, "checkpoint_manifest_{}.yaml".format(self.last_iter)
        )

    def init_seed(self):
        seed = self.config["train"]["seed"]
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def init_logger(self):
        self.log_interval = self.config["train"]["log_interval"]

    def init_saver(self):
        self.save_interval = self.config["train"]["save_interval"]

    def init_distributed(self):
        self.rank = int(os.environ["RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(self.local_rank)
        torch.distributed.init_process_group("nccl")

    def build_dmd2_img_dataloader(
            self,
            global_batch_size: int = 8,
            num_workers: int = 32,
            pin_memory: bool = False,
            persistent_workers: bool = True,
            ):
        dataset_path = self.config["paths"]["dataset"]
        self.real_dataset = LaionText2ImageDataset(json_path=dataset_path, repeat=1)
        sampler = DistributedSampler(
            self.real_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
        )
        denoising_dataloader = DataLoader(
            self.real_dataset,
            batch_size=global_batch_size // self.world_size,
            shuffle=False,  # shuffle is controlled by sampler
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            sampler=sampler,
            collate_fn=default_collate
        )
        self.denoising_dataloader = cycle(denoising_dataloader)
        self.batch_size = global_batch_size // self.world_size

    def _build_common_model(self):
        """Build the LoRA Generator and shared Teacher/refiner backbone."""
        self.backward_simulation = True
        self.denoising_timestep = 1000
        self.num_denoising_step = 4
        self.num_train_timesteps = 1000
        self.denoising_step_list = torch.tensor(
            [999, 749, 499, 249], device="cuda", dtype=torch.long
        )
        self.laion_crop_size = 1024
        self.latent_channel = 16
        self.latent_resolution = 128
        # Preserve SD3.5 0725's FP32 master parameters; train() uses BF16
        # autocast for transformer forward/backward compute.
        self.weight_dtype = torch.float32

        teacher_path = self.config["paths"]["pretrained_model"]
        model_config = self.config.get("model", {})
        lora_config_dict = model_config.get(
            "lora", self.config.get("lora", {})
        )
        dual_config = model_config.get(
            "dual_refiner",
            self.config.get(
                "dual_refiner", self.config.get("dual_residual", {})
            ),
        )

        lora_rank = int(lora_config_dict.get("rank", 64))
        lora_targets = lora_config_dict.get(
            "target_modules",
            [
                "to_q", "to_k", "to_v", "to_out.0",
                "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
                "ff.net.0.proj", "ff.net.2",
                "ff_context.net.0.proj", "ff_context.net.2",
                "norm1.linear", "norm1_context.linear", "context_embedder",
            ],
        )
        lora_kwargs = {
            "r": lora_rank,
            "init_lora_weights": lora_config_dict.get(
                "init_lora_weights", "gaussian"
            ),
            "target_modules": lora_targets,
        }
        if "alpha" in lora_config_dict:
            lora_kwargs["lora_alpha"] = int(lora_config_dict["alpha"])
        self.refiner_lora_config = LoraConfig(**lora_kwargs)

        self.vae = AutoencoderKL.from_pretrained(
            teacher_path,
            subfolder="vae",
            torch_dtype=torch.float32,
        ).cuda()
        self.vae.eval().requires_grad_(False)
        self.scaling_factor = self.vae.config.scaling_factor
        self.vae_scale_factor = 2 ** (
            len(self.vae.config.block_out_channels) - 1
        )
        try:
            self.vae.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        tokenizer_one = CLIPTokenizer.from_pretrained(
            teacher_path, subfolder="tokenizer", use_fast=False
        )
        tokenizer_two = CLIPTokenizer.from_pretrained(
            teacher_path, subfolder="tokenizer_2", use_fast=False
        )
        tokenizer_three = T5TokenizerFast.from_pretrained(
            teacher_path, subfolder="tokenizer_3"
        )
        encoder_cls_one = import_sd35_model_class(
            teacher_path, subfolder="text_encoder"
        )
        encoder_cls_two = import_sd35_model_class(
            teacher_path, subfolder="text_encoder_2"
        )
        encoder_cls_three = import_sd35_model_class(
            teacher_path, subfolder="text_encoder_3"
        )
        encoder_one = encoder_cls_one.from_pretrained(
            teacher_path, subfolder="text_encoder"
        )
        encoder_two = encoder_cls_two.from_pretrained(
            teacher_path, subfolder="text_encoder_2"
        )
        encoder_three = encoder_cls_three.from_pretrained(
            teacher_path, subfolder="text_encoder_3"
        )
        for encoder in (encoder_one, encoder_two, encoder_three):
            encoder.requires_grad_(False).eval().to(
                device="cuda", dtype=self.weight_dtype
            )
        self._raw_compute_embeddings_fn = functools.partial(
            encode_sd35_prompt,
            text_encoders=[encoder_one, encoder_two, encoder_three],
            tokenizers=[tokenizer_one, tokenizer_two, tokenizer_three],
            device=torch.device("cuda"),
        )
        with torch.no_grad():
            empty_prompt, empty_pooled = self._raw_compute_embeddings_fn([""])
        self.empty_prompt_embeds = empty_prompt.detach()
        self.empty_pooled_prompt_embeds = empty_pooled.detach()
        self.compute_embeddings_fn = self._encode_condition

        # Generator: the SD3.5 backbone is frozen and only one LoRA is trained.
        generator = SD3Transformer2DModel.from_pretrained(
            teacher_path,
            subfolder="transformer",
            torch_dtype=self.weight_dtype,
        )
        generator.requires_grad_(False)
        generator.enable_gradient_checkpointing()
        generator = get_peft_model(
            generator, copy.deepcopy(self.refiner_lora_config)
        )
        for name, parameter in generator.named_parameters():
            parameter.requires_grad_("lora_" in name)
        generator = generator.cuda().train()
        self.generator_peft = generator
        self.generator_lora_params = {
            name: parameter
            for name, parameter in generator.named_parameters()
            if "lora_" in name
        }
        if not self.generator_lora_params:
            raise RuntimeError("The SD3.5 Generator has no trainable LoRA parameters.")
        generator_lora_index = self._canonical_parameter_index(
            self.generator_lora_params, "Generator LoRA"
        )
        generator_ignored_modules = _collect_fsdp_ignored_lora_modules(
            generator, self.generator_lora_params
        )
        auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy, min_num_params=1_000_000
        )
        self.model = FSDP(
            generator,
            device_id=self.local_rank,
            sharding_strategy=(
                torch.distributed.fsdp.ShardingStrategy.FULL_SHARD
            ),
            auto_wrap_policy=auto_wrap_policy,
            use_orig_params=True,
            ignored_modules=generator_ignored_modules,
        )
        self.generator_lora_fsdp_ignored_modules = generator_ignored_modules
        self._generator_lora_first_backward_validated = False
        self._validate_replicated_lora(
            self.model, self.generator_lora_params, "Generator LoRA"
        )

        # Shared frozen Teacher plus one staging LoRA. F_gen and F_real are
        # independent optimizer-owned FP32 ParameterDicts copied into staging.
        refiner = SD3Transformer2DModel.from_pretrained(
            teacher_path,
            subfolder="transformer",
            torch_dtype=self.weight_dtype,
        )
        refiner.requires_grad_(False)
        refiner.enable_gradient_checkpointing()
        refiner = get_peft_model(
            refiner, copy.deepcopy(self.refiner_lora_config)
        )
        for name, parameter in refiner.named_parameters():
            parameter.requires_grad_("lora_" in name)
        # SD3Transformer2DModel only activates gradient checkpointing in train
        # mode. The backbone remains frozen; train mode is required here to
        # avoid retaining every block activation while optimizing LoRA leaves.
        refiner = refiner.cuda().train()
        self.refiner_peft = refiner
        self.refiner_staging_params = {
            name: parameter
            for name, parameter in refiner.named_parameters()
            if "lora_" in name
        }
        if not self.refiner_staging_params:
            raise RuntimeError(
                "The shared SD3.5 Teacher has no staging LoRA parameters."
            )
        self.refiner_staging_by_canonical = self._canonical_parameter_index(
            self.refiner_staging_params, "Refiner staging LoRA"
        )
        if set(generator_lora_index) != set(
            self.refiner_staging_by_canonical
        ):
            raise RuntimeError(
                "Generator and dual-field LoRA canonical layouts differ."
            )
        incompatible_lora_shapes = [
            canonical
            for canonical in generator_lora_index
            if tuple(generator_lora_index[canonical][1].shape)
            != tuple(self.refiner_staging_by_canonical[canonical][1].shape)
        ]
        if incompatible_lora_shapes:
            raise RuntimeError(
                "Generator and dual-field LoRA tensor shapes differ: "
                f"{incompatible_lora_shapes[:8]}"
            )

        self.lora_real_params = DotSafeParameterDict()
        self.lora_gen_params = DotSafeParameterDict()
        for name, parameter in self.refiner_staging_params.items():
            initial = parameter.detach().float().clone()
            self.lora_real_params[name] = nn.Parameter(initial.clone())
            # SenseFlow initializes the fake estimator from the same function
            # as the Generator. Match that invariant at the LoRA level rather
            # than retaining an independently sampled staging-LoRA A matrix.
            canonical = _canonicalize_lora_key(name)
            generator_initial = (
                generator_lora_index[canonical][1].detach().float().clone()
            )
            self.lora_gen_params[name] = nn.Parameter(generator_initial)

        nonzero_refiner_dropout = [
            (name, float(module.p))
            for name, module in refiner.named_modules()
            if isinstance(module, nn.Dropout) and float(module.p) != 0.0
        ]
        if nonzero_refiner_dropout:
            raise ValueError(
                "T2D adapter/base differences require deterministic Refiner "
                "forwards, but non-zero dropout was found: "
                f"{nonzero_refiner_dropout[:8]}"
            )

        refiner_ignored_modules = _collect_fsdp_ignored_lora_modules(
            refiner, self.refiner_staging_params
        )
        self.refiner_model = FSDP(
            refiner,
            device_id=self.local_rank,
            sharding_strategy=(
                torch.distributed.fsdp.ShardingStrategy.FULL_SHARD
            ),
            auto_wrap_policy=auto_wrap_policy,
            use_orig_params=True,
            ignored_modules=refiner_ignored_modules,
        )
        self.refiner_lora_fsdp_ignored_modules = refiner_ignored_modules
        self._refiner_lora_first_backward_validated = False
        self._current_adapter = None
        self._validate_replicated_lora(
            self.refiner_model,
            self.refiner_staging_params,
            "Refiner staging",
        )

        self.noise_scheduler = (
            FlowMatchEulerDiscreteScheduler.from_pretrained(
                teacher_path, subfolder="scheduler"
            )
        )
        # Native four-step simulation addresses an ascending sigma lookup by
        # its original training indices; continuous field training uses the
        # scheduler's own descending timesteps/sigmas directly.
        self.sigmas = torch.flip(
            self.noise_scheduler.sigmas, dims=[0]
        ).cuda()

        train_config = self.config["train"]
        self.GD = int(train_config.get("generator_update_interval", 5))
        self.refiner_accumulation_steps = int(
            dual_config.get("gradient_accumulation_steps", 2)
        )
        # Generator loss is evaluated every GD iterations. Accumulate several
        # such loss windows before stepping its LoRA optimizer.
        self.generator_accumulation_steps = int(
            dual_config.get("generator_accumulation_steps", 2)
        )
        self.num_total_iters = int(
            dual_config.get(
                "num_total_iters",
                train_config.get(
                    "iter_num", 27000 * self.refiner_accumulation_steps
                ),
            )
        )
        self.refiner_train_weight = float(
            dual_config.get("train_weight", 1.0)
        )
        self.dmd_weight = float(dual_config.get("dmd_weight", 1.0))
        self.rc_isg_weight = float(
            dual_config.get(
                "rc_isg_weight", dual_config.get("isg_weight", 1.0)
            )
        )
        self.rc_isg_warmup_fraction = float(
            dual_config.get("rc_isg_warmup_fraction", 0.3)
        )
        self.dmd_normalizer_eps = float(
            dual_config.get("dmd_normalizer_eps", 1.0e-5)
        )
        self.refiner_train_guidance = float(
            dual_config.get("refiner_train_guidance", 1.0)
        )
        self.dmd_gen_guidance = float(
            dual_config.get("dmd_gen_guidance", 1.0)
        )
        self.dmd_real_guidance = float(
            dual_config.get("dmd_real_guidance", 4.0)
        )
        # SD3.5 has no FLUX-style internal guidance embedding.  The target
        # field is therefore queried with explicit unconditional/conditional
        # CFG.  Random guidance is sampled once on rank 0 and broadcast so all
        # FSDP ranks optimize the same objective.
        self.dmd_random_real_guidance = bool(
            dual_config.get("dmd_random_real_guidance", True)
        )
        self.rc_isg_guidance = float(
            dual_config.get("rc_isg_guidance", self.dmd_real_guidance)
        )
        self.rc_isg_random_guidance = bool(
            dual_config.get("rc_isg_random_guidance", True)
        )
        generator_swd_config = dual_config.get(
            "generator_swd", dual_config.get("residual_swd", {})
        )
        self.generator_swd_weight = float(
            generator_swd_config.get("weight", 0.4)
        )
        self.generator_swd_num_projections = int(
            generator_swd_config.get("num_projections", 1024)
        )
        self.generator_swd_num_patches_sample = int(
            generator_swd_config.get("num_patches_sample", 0)
        )
        self.generator_swd_patch_sizes = tuple(
            int(value)
            for value in generator_swd_config.get("patch_sizes", (8, 4))
        )
        self.generator_swd_patch_weights = tuple(
            float(value)
            for value in generator_swd_config.get(
                "patch_weights", (1.0, 0.3)
            )
        )
        self.generator_swd_low_weight = float(
            generator_swd_config.get("low_weight", 0.5)
        )
        self.generator_swd_mid_weight = float(
            generator_swd_config.get("mid_weight", 0.7)
        )
        self.generator_swd_high_weight = float(
            generator_swd_config.get("high_weight", 1.0)
        )
        self.max_grad_norm = float(dual_config.get("max_grad_norm", 1.0))
        ida_config = dual_config.get("ida", {})
        # Baseline SenseFlow applies IDA after Generator updates. Keep it on
        # by default here; only matched Generator/R_gen LoRA leaves are mixed.
        self.ida_enabled = bool(ida_config.get("enabled", True))   # default False
        self.ida_w = float(ida_config.get("decay", 0.97))
        self.ida_scope = str(ida_config.get("scope", "matched_lora"))
        self.ida_chunk_numel = int(
            ida_config.get("chunk_numel", 1_048_576)
        )
        self.guidance_min = float(dual_config.get("guidance_min", 1.0))
        self.guidance_max = float(dual_config.get("guidance_max", 8.0))
        self.dmd_real_guidance_min = float(
            dual_config.get("dmd_real_guidance_min", self.guidance_min)
        )
        self.dmd_real_guidance_max = float(
            dual_config.get("dmd_real_guidance_max", self.guidance_max)
        )
        self.rc_isg_guidance_min = float(
            dual_config.get("rc_isg_guidance_min", self.guidance_min)
        )
        self.rc_isg_guidance_max = float(
            dual_config.get("rc_isg_guidance_max", self.guidance_max)
        )
        self.refiner_min_sigma = float(dual_config.get("min_sigma", 0.02))
        self.refiner_max_sigma = float(dual_config.get("max_sigma", 0.98))

        if (
            self.GD <= 0
            or self.refiner_accumulation_steps <= 0
            or self.generator_accumulation_steps <= 0
        ):
            raise ValueError("Generator/refiner update intervals must be positive.")
        if self.save_interval % self.refiner_accumulation_steps != 0:
            raise ValueError(
                "train.save_interval must be divisible by the Refiner "
                "gradient accumulation steps."
            )
        if self.num_total_iters % self.refiner_accumulation_steps != 0:
            raise ValueError(
                "dual_refiner.num_total_iters must be divisible by the "
                "Refiner gradient accumulation steps."
            )
        generator_update_period = self.GD * self.generator_accumulation_steps
        if self.save_interval % generator_update_period != 0:
            raise ValueError(
                "train.save_interval must be divisible by "
                "generator_update_interval * "
                "dual_refiner.generator_accumulation_steps so checkpoints "
                "land on completed Generator accumulation windows."
            )
        if self.num_total_iters % generator_update_period != 0:
            raise ValueError(
                "dual_refiner.num_total_iters must be divisible by "
                "generator_update_interval * "
                "dual_refiner.generator_accumulation_steps."
            )
        if (
            self.ida_enabled
            and self.ida_w < 1.0
            and generator_update_period % self.refiner_accumulation_steps != 0
        ):
            raise ValueError(
                "IDA requires GD * generator_accumulation_steps to be "
                "divisible by refiner gradient_accumulation_steps, so F_gen "
                "has no pending accumulated gradients when IDA is applied."
            )
        if not 0.0 <= self.ida_w <= 1.0:
            raise ValueError("dual_refiner.ida.decay must be inside [0, 1].")
        if self.ida_scope != "matched_lora":
            raise ValueError(
                "This LoRA trainer only supports IDA scope 'matched_lora'."
            )
        if self.ida_chunk_numel <= 0:
            raise ValueError("dual_refiner.ida.chunk_numel must be positive.")
        if self.guidance_min < 1.0 or self.guidance_min > self.guidance_max:
            raise ValueError(
                "SD3.5 external CFG requires 1 <= guidance_min <= "
                "guidance_max."
            )
        for objective_name, guidance_min, guidance_max in (
            (
                "DR-DMD real field",
                self.dmd_real_guidance_min,
                self.dmd_real_guidance_max,
            ),
            (
                "RC-ISG Teacher/real field",
                self.rc_isg_guidance_min,
                self.rc_isg_guidance_max,
            ),
        ):
            if guidance_min < 1.0 or guidance_min > guidance_max:
                raise ValueError(
                    f"{objective_name} external CFG requires 1 <= min <= max."
                )
        if any(
            value < 1.0
            for value in (
                self.refiner_train_guidance,
                self.dmd_gen_guidance,
                self.dmd_real_guidance,
                self.rc_isg_guidance,
            )
        ):
            raise ValueError("SD3.5 field guidance values must be at least 1.")
        if any(
            value < 0.0
            for value in (
                self.dmd_weight,
                self.rc_isg_weight,
                self.generator_swd_weight,
                self.refiner_train_weight,
            )
        ):
            raise ValueError("Generator/refiner loss weights must be non-negative.")
        if not 0.0 < self.rc_isg_warmup_fraction <= 1.0:
            raise ValueError("rc_isg_warmup_fraction must be in (0, 1].")
        if self.generator_swd_num_projections <= 0:
            raise ValueError("generator_swd.num_projections must be positive.")
        if self.generator_swd_num_patches_sample < 0:
            raise ValueError("generator_swd.num_patches_sample must be >= 0.")
        if (
            not self.generator_swd_patch_sizes
            or len(self.generator_swd_patch_sizes)
            != len(self.generator_swd_patch_weights)
            or any(value <= 0 for value in self.generator_swd_patch_sizes)
            or any(value < 0.0 for value in self.generator_swd_patch_weights)
        ):
            raise ValueError("generator_swd patch sizes/weights are invalid.")
        if any(
            value < 0.0
            for value in (
                self.generator_swd_low_weight,
                self.generator_swd_mid_weight,
                self.generator_swd_high_weight,
            )
        ):
            raise ValueError(
                "generator_swd frequency weights must be non-negative."
            )
        if self.generator_swd_weight > 0.0 and (
            sum(self.generator_swd_patch_weights) <= 0.0
            or (
                self.generator_swd_low_weight
                + self.generator_swd_mid_weight
                + self.generator_swd_high_weight
            ) <= 0.0
        ):
            raise ValueError(
                "Enabled generator_swd needs positive patch/frequency weights."
            )
        if self.dmd_normalizer_eps <= 0.0:
            raise ValueError("dmd_normalizer_eps must be positive.")
        if not 0.0 < self.refiner_min_sigma < self.refiner_max_sigma < 1.0:
            raise ValueError(
                "min_sigma/max_sigma must satisfy 0 < min_sigma < "
                "max_sigma < 1."
            )

        scheduler_sigmas = self.noise_scheduler.sigmas[:-1].float()
        valid_sigma_indices = torch.nonzero(
            (scheduler_sigmas >= self.refiner_min_sigma)
            & (scheduler_sigmas <= self.refiner_max_sigma),
            as_tuple=False,
        ).flatten()
        if valid_sigma_indices.numel() == 0:
            raise RuntimeError(
                "The SD3.5 scheduler has no sigma inside the Refiner range."
            )
        self.refiner_index_min = int(valid_sigma_indices.min().item())
        self.refiner_index_max = int(valid_sigma_indices.max().item())
        self.generator_model_source = str(teacher_path)
        self.refiner_checkpoint_spec = {
            "architecture": "SD3Transformer2DModel",
            "teacher_model": str(teacher_path),
            "generator_model": self.generator_model_source,
            "lora_rank": lora_rank,
            "lora_alpha": int(self.refiner_lora_config.lora_alpha),
            "target_modules": sorted(str(name) for name in lora_targets),
            "scheduler_class": type(self.noise_scheduler).__name__,
            "num_train_timesteps": int(
                self.noise_scheduler.config.num_train_timesteps
            ),
            "scheduler_shift": float(
                getattr(self.noise_scheduler.config, "shift", 1.0)
            ),
            "four_step_anchors": [999, 749, 499, 249],
            "min_sigma": self.refiner_min_sigma,
            "max_sigma": self.refiner_max_sigma,
            "training_cadence": {
                "num_total_iters": self.num_total_iters,
                "generator_update_interval": self.GD,
                "refiner_accumulation_steps": (
                    self.refiner_accumulation_steps
                ),
                "generator_accumulation_steps": (
                    self.generator_accumulation_steps
                ),
                "guidance_min": self.guidance_min,
                "guidance_max": self.guidance_max,
                "generator_max_grad_norm": self.max_grad_norm,
                "seed": int(train_config["seed"]),
                "world_size": int(self.world_size),
            },
            "generator_loss_weights": {
                "dr_dmd": self.dmd_weight,
                "rc_isg": self.rc_isg_weight,
                "generator_z0_swd": self.generator_swd_weight,
            },
            "generator_parameterization": (
                "single_lora_same_config_as_dual_velocity_fields"
            ),
            "dual_field_training": {
                "prediction_type": "flow_velocity=epsilon-z0",
                "gen_target": "complete_generator_distribution_velocity",
                "real_target": "complete_real_distribution_velocity",
                "loss": "plain_velocity_mse",
                "train_guidance": self.refiner_train_guidance,
                "ema": False,
            },
            "ida": {
                "enabled": self.ida_enabled,
                "decay": self.ida_w,
                "scope": self.ida_scope,
                "timing": (
                    "after_successful_generator_step_and_closed_f_gen_window"
                ),
                "chunk_numel": self.ida_chunk_numel,
            },
            "dual_field_dmd": {
                "fake_model": False,
                "bridge": "legacy_dual_field_bridge_unused",
                "normalizer": "mean_abs(z0_generator-pred_real_z0)",
                "normalizer_eps": self.dmd_normalizer_eps,
                "guidance_parameterization": "sd35_external_cfg",
                "gen_guidance_mode": "fixed",
                "gen_guidance": self.dmd_gen_guidance,
                "real_guidance_mode": (
                    "rank0_uniform_broadcast"
                    if self.dmd_random_real_guidance
                    else "fixed"
                ),
                "real_guidance": self.dmd_real_guidance,
                "real_guidance_range": [
                    self.dmd_real_guidance_min,
                    self.dmd_real_guidance_max,
                ],
            },
            "rc_isg": {
                "correction": "v_teacher+gamma*(v_real-v_teacher)",
                "real_lora_source": "none_in_active_endpoint_variant",
                "warmup_fraction": self.rc_isg_warmup_fraction,
                "transition_coordinates": "native_scheduler_sigma",
                "guidance_parameterization": "sd35_external_cfg",
                "teacher_real_guidance_mode": (
                    "rank0_uniform_broadcast"
                    if self.rc_isg_random_guidance
                    else "fixed"
                ),
                "teacher_real_guidance": self.rc_isg_guidance,
                "teacher_real_guidance_range": [
                    self.rc_isg_guidance_min,
                    self.rc_isg_guidance_max,
                ],
                "generator_guidance": 1.0,
            },
            "generator_z0_swd": {
                "prediction": "generated_image",
                "target": "real_z0_latent",
                "num_projections": self.generator_swd_num_projections,
                "num_patches_sample": self.generator_swd_num_patches_sample,
                "patch_sizes": self.generator_swd_patch_sizes,
                "patch_weights": self.generator_swd_patch_weights,
                "low_weight": self.generator_swd_low_weight,
                "mid_weight": self.generator_swd_mid_weight,
                "high_weight": self.generator_swd_high_weight,
            },
        }

        self.refiner_gen_microbatches = 0
        self.refiner_real_microbatches = 0
        self.refiner_gen_updates = 0
        self.refiner_real_updates = 0
        self.refiner_gen_windows = 0
        self.refiner_real_windows = 0
        self.refiner_gen_skipped_updates = 0
        self.refiner_real_skipped_updates = 0
        self.generator_updates = 0
        self.generator_windows = 0
        self.generator_skipped_updates = 0
        self.generator_microbatches = 0
        self.ida_updates = 0
        self.last_ida_iter = 0
        self._ida_parameter_pairs = (
            self._prepare_ida_parameter_pairs()
            if self.ida_enabled and self.ida_w < 1.0
            else []
        )
        self.current_iter = 0
        if self.rank == 0:
            print(
                "LoRA Generator/refiners initialized for SenseFlow-aligned "
                "DMD + ISG + T2D flow + generated/real z0 FD-SWD; "
                f"Generator accumulation={self.generator_accumulation_steps}, "
                f"IDA={self.ida_enabled}, decay={self.ida_w}; no Refiner EMA."
            )
        self._broadcast_refiner_parameters()
        self.switch_lora("real")


    def build_optimizer(self):
        assert "optimizer" in self.config, "config does not contain key 'optimizer'"
        optimizer_config = self.config["optimizer"]

        use_8bit_adamw = bool(optimizer_config.get("use_8bit_adamw", True))
        print('** 8bit adamw', use_8bit_adamw)
        optimizer_kwargs = dict(
            lr=1.0,
            betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
            weight_decay=optimizer_config["weight_decay"],
            eps=optimizer_config["eps"],
        )
        if use_8bit_adamw:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        else:
            optimizer_cls = torch.optim.AdamW

        model_parameter_ids = {id(parameter) for parameter in self.model.parameters()}
        stale_generator_parameters = [
            name
            for name, parameter in self.generator_lora_params.items()
            if id(parameter) not in model_parameter_ids
        ]
        if stale_generator_parameters:
            raise RuntimeError(
                "Generator optimizer would own stale LoRA tensors: "
                f"{stale_generator_parameters[:8]}"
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

    def build_lr_scheduler(self):
        assert (
            "lr_scheduler" in self.config
        ), "config does not contain key 'lr_scheduler'"
        scheduler_config = self.config["lr_scheduler"]
        scheduler = instantiate_from_config(scheduler_config)
        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda=scheduler.schedule)
        refiner_scheduler_config = self.config.get(
            "refiner_lr_scheduler", scheduler_config
        )
        refiner_gen_scheduler = instantiate_from_config(refiner_scheduler_config)
        refiner_real_scheduler = instantiate_from_config(refiner_scheduler_config)
        self.refiner_gen_lr_scheduler = LambdaLR(
            self.optimizer_refiner_gen,
            lr_lambda=refiner_gen_scheduler.schedule,
        )
        self.refiner_real_lr_scheduler = LambdaLR(
            self.optimizer_refiner_real,
            lr_lambda=refiner_real_scheduler.schedule,
        )

    @torch.no_grad()
    def _encode_condition(self, captions):
        captions = [captions] if isinstance(captions, str) else list(captions)
        prompt_embeds, pooled_prompt_embeds = (
            self._raw_compute_embeddings_fn(captions)
        )
        batch_size = prompt_embeds.shape[0]
        return {
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "uncond_prompt_embeds": self.empty_prompt_embeds.expand(
                batch_size, -1, -1
            ),
            "uncond_pooled_prompt_embeds": (
                self.empty_pooled_prompt_embeds.expand(batch_size, -1)
            ),
        }

    @torch.no_grad()
    def encode_first_stage_model(self, data):
        vae_dtype = next(self.vae.parameters()).dtype
        images = data.cuda().to(dtype=vae_dtype)
        latents = self.vae.encode(images).latent_dist.sample()
        latents = (
            latents - self.vae.config.shift_factor
        ) * self.vae.config.scaling_factor
        return latents.to(self.weight_dtype)

    @torch.no_grad()
    def sample_backward(self, noisy_image, cond):
        """Simulate a random prefix of the native SD3.5 four-step path."""
        batch_size = noisy_image.shape[0]
        selected_step = torch.empty(
            1, device=noisy_image.device, dtype=torch.long
        )
        if self.rank == 0:
            selected_step.random_(0, self.num_denoising_step)
        dist.broadcast(selected_step, src=0)
        selected_index = int(selected_step.item())

        generated_image = noisy_image
        for step_position in range(selected_index):
            anchor = self.denoising_step_list[step_position]
            sigma = self.sigmas[anchor].to(
                device=noisy_image.device, dtype=torch.float32
            )
            sigma_view = sigma.view(1, 1, 1, 1)
            noisy_state = (
                sigma_view * torch.randn_like(generated_image)
                + (1.0 - sigma_view) * generated_image
            )
            model_timesteps = (
                sigma * self.num_train_timesteps
            ).expand(batch_size)
            velocity = self._run_sd35_model(
                self.model,
                noisy_state,
                model_timesteps,
                cond,
                guidance=1.0,
            )
            generated_image = (
                noisy_state.float() - sigma_view * velocity.float()
            ).to(noisy_image.dtype)

        returned_anchor = self.denoising_step_list[selected_index]
        returned_sigma = self.sigmas[returned_anchor].to(
            device=noisy_image.device, dtype=torch.float32
        )
        returned_sigmas = returned_sigma.view(1, 1, 1, 1).expand(
            batch_size, 1, 1, 1
        )
        returned_timesteps = (
            returned_sigma * self.num_train_timesteps
        ).expand(batch_size)
        return (
            generated_image,
            returned_timesteps,
            returned_sigmas,
            selected_step,
        )

    @torch.no_grad()
    def prepare_denoising_data(self, denoising_dict, real_train_dict, noise):
        del real_train_dict
        # One ordinal is shared across ranks and samples so RC-ISG uses one
        # valid adjacent anchor interval for the entire distributed step.
        timestep_index = torch.empty(
            1, device=noise.device, dtype=torch.long
        )
        if self.rank == 0:
            timestep_index.random_(0, self.num_denoising_step)
        dist.broadcast(timestep_index, src=0)
        anchor = self.denoising_step_list[int(timestep_index.item())]
        sigma = self.sigmas[anchor].to(
            device=noise.device, dtype=torch.float32
        )
        sigmas = sigma.view(1, 1, 1, 1).expand(
            noise.shape[0], 1, 1, 1
        )
        timesteps = (
            sigma * self.num_train_timesteps
        ).expand(noise.shape[0])
        cond = self.compute_embeddings_fn(denoising_dict["caption"])

        if self.backward_simulation:
            clean_images, timesteps, sigmas, timestep_index = (
                self.sample_backward(torch.randn_like(noise), cond)
            )
        else:
            clean_images = denoising_dict["image"].to(noise.device)
        noisy_image = (
            sigmas.float() * noise.float()
            + (1.0 - sigmas.float()) * clean_images.float()
        ).to(clean_images.dtype)
        return (
            timesteps,
            sigmas,
            cond,
            None,
            noisy_image,
            clean_images,
            timestep_index,
        )

    def differentiable_decode_first_stage(self, z):
        z = 1.0 / self.scaling_factor * z + self.vae.config.shift_factor
        return self.vae.decode(z).sample

    def append_dims(self, x, target_dims):
        """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
        dims_to_append = target_dims - x.ndim
        if dims_to_append < 0:
            raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}, which is less")
        return x[(...,) + (None,) * dims_to_append]

    @staticmethod
    def _canonical_parameter_index(named_parameters, label):
        index = {}
        for name, parameter in named_parameters.items():
            canonical = _canonicalize_lora_key(name)
            if canonical in index:
                raise RuntimeError(
                    f"{label} has duplicate canonical key {canonical!r}."
                )
            index[canonical] = (name, parameter)
        return index

    def _prepare_ida_parameter_pairs(self):
        """Validate matched Generator/F_gen LoRA tensors for parameter IDA.

        SD3.5 keeps Generator and F_gen on separate physical backbones, but
        both backbones come from the same Teacher checkpoint and use the same
        PEFT configuration. IDA therefore operates only on canonical-matched
        LoRA leaves; it never interpolates either frozen backbone.
        """
        errors = []
        pairs = []
        generator_index = self._canonical_parameter_index(
            self.generator_lora_params, "Generator IDA LoRA"
        )
        gen_field_index = self._canonical_parameter_index(
            dict(self.lora_gen_params.items()), "F_gen IDA LoRA"
        )
        if set(generator_index) != set(gen_field_index):
            errors.append(
                "Generator/F_gen canonical LoRA keys differ: "
                f"missing_f_gen={sorted(set(generator_index)-set(gen_field_index))[:8]}, "
                f"extra_f_gen={sorted(set(gen_field_index)-set(generator_index))[:8]}"
            )
        live_generator_ids = {
            id(parameter) for parameter in self.model.parameters()
        }
        live_f_gen_ids = {
            id(parameter) for parameter in self.lora_gen_params.values()
        }
        for canonical in sorted(set(generator_index) & set(gen_field_index)):
            _, generator_parameter = generator_index[canonical]
            _, gen_field_parameter = gen_field_index[canonical]
            if generator_parameter.shape != gen_field_parameter.shape:
                errors.append(
                    f"{canonical}: shapes differ: "
                    f"{tuple(generator_parameter.shape)} != "
                    f"{tuple(gen_field_parameter.shape)}"
                )
                continue
            if generator_parameter.dtype != gen_field_parameter.dtype:
                errors.append(
                    f"{canonical}: dtypes differ: "
                    f"{generator_parameter.dtype} != {gen_field_parameter.dtype}"
                )
                continue
            if generator_parameter.device != gen_field_parameter.device:
                errors.append(
                    f"{canonical}: devices differ: "
                    f"{generator_parameter.device} != {gen_field_parameter.device}"
                )
                continue
            if id(generator_parameter) not in live_generator_ids:
                errors.append(f"{canonical}: Generator contains a stale Parameter")
                continue
            if id(gen_field_parameter) not in live_f_gen_ids:
                errors.append(f"{canonical}: F_gen contains a stale Parameter")
                continue
            pairs.append(
                (canonical, generator_parameter, gen_field_parameter)
            )

        if not pairs:
            errors.append("IDA found no matching Generator/F_gen LoRA tensors.")
        failed = torch.tensor(
            int(bool(errors)),
            device=torch.device("cuda", self.local_rank),
            dtype=torch.int32,
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            detail = errors[:12] or ["IDA validation failed on another rank"]
            raise RuntimeError(f"IDA LoRA validation failed: {detail}")
        if self.rank == 0:
            local_numel = sum(
                parameter.numel() for _, parameter, _ in pairs
            )
            print(
                f"IDA validated {len(pairs)} matched SD3.5 LoRA pairs "
                f"({local_numel:,} rank-local elements)."
            )
        return pairs

    @torch.no_grad()
    def _apply_ida_to_gen_field(self, current_iter):
        """Apply F_gen <- w*F_gen + (1-w)*Generator after a G update."""
        if not self.ida_enabled or self.ida_w >= 1.0:
            return False
        if self.refiner_gen_microbatches != 0:
            raise RuntimeError(
                "IDA cannot mutate F_gen while it has accumulated gradients."
            )
        if not self._ida_parameter_pairs:
            self._ida_parameter_pairs = self._prepare_ida_parameter_pairs()
        for _, generator_parameter, gen_field_parameter in (
            self._ida_parameter_pairs
        ):
            generator_flat = generator_parameter.detach().reshape(-1)
            gen_field_flat = gen_field_parameter.reshape(-1)
            for start in range(
                0, gen_field_flat.numel(), self.ida_chunk_numel
            ):
                end = min(
                    start + self.ida_chunk_numel, gen_field_flat.numel()
                )
                generator_chunk = generator_flat[start:end]
                gen_field_chunk = gen_field_flat[start:end]
                if gen_field_chunk.dtype == torch.float32:
                    gen_field_chunk.mul_(self.ida_w).add_(
                        generator_chunk, alpha=1.0 - self.ida_w
                    )
                else:
                    mixed = gen_field_chunk.float().mul_(self.ida_w)
                    mixed.add_(
                        generator_chunk.float(), alpha=1.0 - self.ida_w
                    )
                    gen_field_chunk.copy_(mixed.to(gen_field_chunk.dtype))
        self.ida_updates += 1
        self.last_ida_iter = int(current_iter)
        return True

    def _validate_replicated_lora(
        self, fsdp_root, named_parameters, label, check_trainable=True,
    ):
        """Fail early if FSDP captured or replaced a staging LoRA tensor."""
        if not named_parameters:
            raise RuntimeError(f"{label} mapping is empty.")
        live_ids = {id(parameter) for parameter in fsdp_root.parameters()}
        target_ids = {
            id(parameter): name for name, parameter in named_parameters.items()
        }
        expected_device = torch.device("cuda", self.local_rank)
        errors = []
        for name, parameter in named_parameters.items():
            if id(parameter) not in live_ids:
                errors.append(f"{name}: stale Parameter object")
            if parameter.device != expected_device:
                errors.append(
                    f"{name}: device={parameter.device}, expected={expected_device}"
                )
            if check_trainable and not parameter.requires_grad:
                errors.append(f"{name}: requires_grad=False")
        if check_trainable:
            unexpected_trainable = [
                name
                for name, parameter in fsdp_root.named_parameters()
                if parameter.requires_grad and id(parameter) not in target_ids
            ]
            if unexpected_trainable:
                errors.append(
                    f"unexpected trainable parameters {unexpected_trainable[:8]}"
                )

        ignored_parameters = getattr(fsdp_root, "_ignored_params", None)
        if ignored_parameters is not None:
            ignored_ids = {id(parameter) for parameter in ignored_parameters}
            missing = sorted(
                target_ids[parameter_id]
                for parameter_id in set(target_ids) - ignored_ids
            )
            if missing:
                errors.append(f"root FSDP does not ignore {missing[:8]}")

        managed_ids = set()
        for fsdp_module in FSDP.fsdp_modules(fsdp_root):
            handle = getattr(fsdp_module, "_handle", None)
            flat_parameter = getattr(handle, "flat_param", None)
            originals = getattr(flat_parameter, "_params", None)
            if originals is not None:
                managed_ids.update(
                    id(parameter)
                    for parameter in originals
                    if parameter is not None
                )
        accidentally_managed = sorted(
            target_ids[parameter_id]
            for parameter_id in set(target_ids) & managed_ids
        )
        if accidentally_managed:
            errors.append(
                f"nested FSDP handles manage {accidentally_managed[:8]}"
            )

        failed = torch.tensor(
            int(bool(errors)), device=expected_device, dtype=torch.int32
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            detail = errors[:12] or ["validation failed on another rank"]
            raise RuntimeError(f"{label} LoRA validation failed: {detail}")
        if self.rank == 0:
            print(
                f"{label}: {len(named_parameters)} replicated LoRA tensors "
                "validated."
            )

    def _broadcast_refiner_parameters(self):
        if self.world_size == 1:
            return
        with torch.no_grad():
            for parameter in self.generator_lora_params.values():
                dist.broadcast(parameter, src=0)
            for parameter_set in (
                self.lora_real_params,
                self.lora_gen_params,
            ):
                for parameter in parameter_set.values():
                    dist.broadcast(parameter, src=0)

    @torch.no_grad()
    def _dual_refiner_parameter_gap(self):
        """Return the RMS/max distance between online F_gen/F_real LoRAs."""
        gen_keys = set(self.lora_gen_params.keys())
        real_keys = set(self.lora_real_params.keys())
        if gen_keys != real_keys:
            raise RuntimeError(
                "F_gen/F_real LoRA key mismatch while computing diagnostics."
            )
        if not gen_keys:
            zero = torch.zeros((), device="cuda", dtype=torch.float32)
            return zero, zero

        first_parameter = self.lora_gen_params[next(iter(gen_keys))]
        total_squared = torch.zeros(
            (), device=first_parameter.device, dtype=torch.float64
        )
        maximum = torch.zeros(
            (), device=first_parameter.device, dtype=torch.float32
        )
        total_numel = 0
        for name in sorted(gen_keys):
            difference = (
                self.lora_gen_params[name].detach().float()
                - self.lora_real_params[name].detach().float()
            )
            total_squared.add_(difference.double().square().sum())
            maximum = torch.maximum(maximum, difference.abs().max())
            total_numel += difference.numel()
        rms = torch.sqrt(total_squared / float(total_numel)).float()
        return rms, maximum

    def switch_lora(self, adapter_name):
        """Copy an optimizer-owned LoRA state into the shared staging model."""
        parameter_set = getattr(self, f"lora_{adapter_name}_params")
        if set(parameter_set.keys()) != set(self.refiner_staging_params):
            raise RuntimeError(f"Incomplete refiner adapter: {adapter_name}")
        with torch.no_grad():
            for name, staging_parameter in self.refiner_staging_params.items():
                staging_parameter.copy_(
                    parameter_set[name].to(
                        device=staging_parameter.device,
                        dtype=staging_parameter.dtype,
                    )
                )
        self._current_adapter = adapter_name

    def _sample_shared_guidance(
        self, batch_size, device, guidance_min=None, guidance_max=None,
    ):
        if guidance_min is None:
            guidance_min = self.guidance_min
        if guidance_max is None:
            guidance_max = self.guidance_max
        guidance = torch.empty(1, device=device, dtype=torch.float32)
        if self.rank == 0:
            guidance.uniform_(float(guidance_min), float(guidance_max))
        dist.broadcast(guidance, src=0)
        return guidance.expand(batch_size)

    def _sample_sd35_external_cfg_guidance(
        self,
        batch_size,
        device,
        *,
        randomize,
        fixed_value,
        guidance_min,
        guidance_max,
    ):
        """Return one distributed-safe SD3.5 external-CFG scale per batch.

        SD3.5 guidance is formed by two explicit model evaluations packed into
        one forward (unconditional and conditional).  This helper deliberately
        does not share FLUX's guidance-embedding semantics.
        """
        if randomize:
            return self._sample_shared_guidance(
                batch_size, device, guidance_min, guidance_max
            )
        return torch.full(
            (batch_size,),
            float(fixed_value),
            device=device,
            dtype=torch.float32,
        )

    def _run_sd35_model(
        self, model, latents, timesteps, cond, guidance=None,
    ):
        """Run a native SD3.5 velocity field, with optional external CFG."""
        batch_size = latents.shape[0]
        if guidance is None:
            guidance = torch.ones(
                batch_size, device=latents.device, dtype=torch.float32
            )
        elif not torch.is_tensor(guidance):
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

        use_cfg = bool((guidance > 1.0).any().item())
        if use_cfg:
            model_latents = torch.cat([latents, latents], dim=0)
            model_timesteps = torch.cat([timesteps, timesteps], dim=0)
            prompt_embeds = torch.cat(
                [cond["uncond_prompt_embeds"], cond["prompt_embeds"]],
                dim=0,
            )
            pooled_embeds = torch.cat(
                [
                    cond["uncond_pooled_prompt_embeds"],
                    cond["pooled_prompt_embeds"],
                ],
                dim=0,
            )
        else:
            model_latents = latents
            model_timesteps = timesteps
            prompt_embeds = cond["prompt_embeds"]
            pooled_embeds = cond["pooled_prompt_embeds"]

        prediction = model(
            hidden_states=model_latents.to(self.weight_dtype),
            timestep=model_timesteps.to(self.weight_dtype),
            encoder_hidden_states=prompt_embeds.to(self.weight_dtype),
            pooled_projections=pooled_embeds.to(self.weight_dtype),
            return_dict=False,
        )[0]
        if use_cfg:
            prediction_uncond, prediction_text = prediction.chunk(2)
            scale = guidance.view(
                batch_size, *([1] * (prediction.ndim - 1))
            ).to(prediction.dtype)
            prediction = prediction_uncond + scale * (
                prediction_text - prediction_uncond
            )
        return prediction

    @torch.no_grad()
    def _teacher_velocity(self, latents, timesteps, cond, guidance):
        with self.refiner_peft.disable_adapter():
            return self._run_sd35_model(
                self.refiner_model, latents, timesteps, cond, guidance
            )

    def _refiner_velocity(
        self, adapter_name, latents, timesteps, cond, guidance,
    ):
        self.switch_lora(adapter_name)
        return self._run_sd35_model(
            self.refiner_model, latents, timesteps, cond, guidance
        )

    @staticmethod
    def _z0_from_velocity(noisy_latents, sigmas, velocity):
        return noisy_latents.float() - sigmas.float() * velocity.float()

    def _sample_flow_coordinates(self, reference_latents):
        """Sample the full SenseFlow fake-field flow-matching schedule."""
        batch_size = reference_latents.shape[0]
        density = compute_density_for_timestep_sampling(
            weighting_scheme="logit_normal",
            batch_size=batch_size,
            logit_mean=0.0,
            logit_std=1.0,
            mode_scale=1.29,
        )
        indices = (
            density * self.noise_scheduler.config.num_train_timesteps
        ).long().clamp(
            min=0,
            max=self.noise_scheduler.config.num_train_timesteps - 1,
        ).cpu()
        timesteps = self.noise_scheduler.timesteps[indices].to(
            device=reference_latents.device
        )
        sigmas = self.noise_scheduler.sigmas[indices].to(
            device=reference_latents.device,
            dtype=torch.float32,
        )
        while sigmas.ndim < reference_latents.ndim:
            sigmas = sigmas.unsqueeze(-1)
        noise = torch.randn(
            reference_latents.shape,
            device=reference_latents.device,
            dtype=torch.float32,
        )
        return timesteps, sigmas, noise

    @staticmethod
    def _add_flow_noise(clean_latents, sigmas, noise):
        clean_latents = clean_latents.float()
        return (1.0 - sigmas.float()) * clean_latents + sigmas.float() * noise

    def _compute_complete_field_refiner_loss(
        self,
        clean_latents,
        noisy_latents,
        noise,
        timesteps,
        sigmas,
        cond,
        guidance,
        branch,
    ):
        """Fit one Teacher+LoRA branch to a complete SD3.5 velocity field.

        This is the Flow-Matching counterpart of the SDXL 0725 epsilon MSE:
        ``epsilon`` is replaced by the exact target ``epsilon - z0``.  The
        frozen Teacher remains the shared backbone, so its LoRA delta is still
        an implicit residual, but the optimization target is the full field.
        """
        self.refiner_model.zero_grad(set_to_none=True)
        branch_velocity = self._refiner_velocity(
            branch, noisy_latents, timesteps, cond, guidance
        ).float()
        target_velocity = noise.float() - clean_latents.detach().float()
        weighting = compute_loss_weighting_for_sd3(
            weighting_scheme="logit_normal", sigmas=sigmas
        ).float()
        squared_error = (
            branch_velocity - target_velocity.detach()
        ).square()
        loss = (weighting * squared_error).reshape(
            squared_error.shape[0], -1
        ).mean(dim=1).mean()
        predicted_z0 = self._z0_from_velocity(
            noisy_latents, sigmas, branch_velocity
        )
        return self.refiner_train_weight * loss, {
            f"F_{branch}_loss": loss.detach(),
            f"F_{branch}_pred_abs": branch_velocity.detach().abs().mean(),
            f"F_{branch}_target_abs": target_velocity.detach().abs().mean(),
            f"F_{branch}_velocity_error": (
                branch_velocity.detach() - target_velocity.detach()
            ).abs().mean(),
            f"F_{branch}_z0_error": (
                predicted_z0.detach() - clean_latents.detach().float()
            ).abs().mean(),
        }


    def _accumulate_staging_lora_gradients(self, adapter_name):
        if not self._refiner_lora_first_backward_validated:
            self._validate_replicated_lora(
                self.refiner_model,
                self.refiner_staging_params,
                "Refiner staging after first backward",
            )
            self._refiner_lora_first_backward_validated = True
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
            int(bool(missing)), device="cuda", dtype=torch.int32
        )
        dist.all_reduce(missing_flag, op=dist.ReduceOp.MAX)
        if missing_flag.item():
            detail = missing[:8] or ["missing on another rank"]
            raise RuntimeError(
                f"{adapter_name} staging LoRA has missing gradients: {detail}"
            )
        self.refiner_model.zero_grad(set_to_none=True)

    @staticmethod
    def _copy_gradient_bucket(parameters, flat_gradient):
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
        self._copy_gradient_bucket(parameters, flat_gradient)

    def _synchronize_refiner_gradients(
        self,
        named_parameters,
        microbatches,
        label,
        max_bucket_bytes=25 * 1024 * 1024,
    ):
        named_parameters = sorted(list(named_parameters), key=lambda item: item[0])
        if microbatches <= 0 or not named_parameters:
            raise RuntimeError(f"{label} has no accumulated gradients.")
        missing = [
            name
            for name, parameter in named_parameters
            if parameter.grad is None
        ]
        device = named_parameters[0][1].device
        missing_flag = torch.tensor(
            int(bool(missing)), device=device, dtype=torch.int32
        )
        dist.all_reduce(missing_flag, op=dist.ReduceOp.MAX)
        if missing_flag.item():
            detail = missing[:8] or ["missing on another rank"]
            raise RuntimeError(f"{label} has missing gradients: {detail}")

        count = torch.tensor(microbatches, device=device, dtype=torch.long)
        minimum, maximum = count.clone(), count.clone()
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

        finite = torch.ones((), device=device, dtype=torch.int32)
        for _, parameter in named_parameters:
            finite.mul_(torch.isfinite(parameter.grad).all().to(torch.int32))
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        return bool(finite.item())

    def _step_generator_lora(self):
        """Accumulate Generator LoRA gradients and step once per window group."""
        self.generator_microbatches += 1
        if self.generator_microbatches < self.generator_accumulation_steps:
            return False
        self.generator_windows += 1
        if not self._generator_lora_first_backward_validated:
            self._validate_replicated_lora(
                self.model,
                self.generator_lora_params,
                "Generator LoRA after first backward",
            )
            self._generator_lora_first_backward_validated = True
        gradients_are_finite = self._synchronize_refiner_gradients(
            self.generator_lora_params.items(),
            self.generator_microbatches,
            "Generator LoRA",
        )
        stepped = False
        if gradients_are_finite:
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
                print("Skipped Generator LoRA: non-finite gradients.")
        self.optimizer.zero_grad(set_to_none=True)
        self.generator_microbatches = 0
        return stepped

    def _step_refiner_if_ready(self, adapter_name):
        counter_name = f"refiner_{adapter_name}_microbatches"
        microbatches = getattr(self, counter_name)
        if microbatches < self.refiner_accumulation_steps:
            return False
        parameter_set = getattr(self, f"lora_{adapter_name}_params")
        optimizer = getattr(self, f"optimizer_refiner_{adapter_name}")
        scheduler = getattr(self, f"refiner_{adapter_name}_lr_scheduler")
        window_counter_name = f"refiner_{adapter_name}_windows"
        setattr(self, window_counter_name, getattr(self, window_counter_name) + 1)
        gradients_are_finite = self._synchronize_refiner_gradients(
            parameter_set.items(), microbatches, f"Refiner-{adapter_name}"
        )
        stepped = False
        if gradients_are_finite:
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
        elif self.rank == 0:
            print(f"Skipped Refiner-{adapter_name}: non-finite gradients.")
        if not gradients_are_finite:
            skipped_counter_name = f"refiner_{adapter_name}_skipped_updates"
            setattr(
                self,
                skipped_counter_name,
                getattr(self, skipped_counter_name) + 1,
            )
        optimizer.zero_grad(set_to_none=True)
        setattr(self, counter_name, 0)
        return stepped
    
    def _rc_isg_gamma(self):
        warmup_steps = max(
            1, int(self.num_total_iters * self.rc_isg_warmup_fraction)
        )
        return min(1.0, max(0.0, self.current_iter / float(warmup_steps)))


    def train(self):
        """Train baseline SenseFlow DMD/ISG plus LoRA T2D and FD-SWD."""
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer_refiner_gen.zero_grad(set_to_none=True)
        self.optimizer_refiner_real.zero_grad(set_to_none=True)
        self.refiner_model.zero_grad(set_to_none=True)
        iter_time_list = []
        torch.cuda.synchronize()
        dist.barrier()
        iter_begin_time = time.time()

        self.latent_channel = 16
        self.latent_resolution = 128
        self.network_context_manager = torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        )
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        if self.last_iter > self.num_total_iters:
            raise RuntimeError(
                f"Checkpoint iteration {self.last_iter} exceeds configured "
                f"num_total_iters={self.num_total_iters}."
            )

        progress_bar = tqdm(
            range(self.last_iter + 1, self.num_total_iters + 1),
            initial=self.last_iter,
            total=self.num_total_iters,
            desc="SD3.5 Large 0904 T2D-LoRA",
            dynamic_ncols=True,
            disable=(self.rank != 0),
        )
        for current_iter in progress_bar:
            self.current_iter = int(current_iter)
            compute_generator_gradient = current_iter % self.GD == 0
            did_generator_step = False

            # Every rank must execute the same number of FSDP forwards.
            backward_flag = torch.empty(1, device="cuda", dtype=torch.long)
            if self.rank == 0:
                backward_flag.random_(0, 2)
            dist.broadcast(backward_flag, src=0)
            self.backward_simulation = bool(backward_flag.item())

            denoising_dict = next(self.denoising_dataloader)
            real_latents = self.encode_first_stage_model(
                denoising_dict["image"].to(torch.bfloat16)
            )
            denoising_dict["image"] = real_latents

            noise = torch.randn(
                self.batch_size,
                self.latent_channel,
                self.latent_resolution,
                self.latent_resolution,
                device="cuda",
                dtype=real_latents.dtype,
            )
            (
                timesteps,
                sigmas,
                denoising_cond_dict,
                _,
                noisy_image,
                clean_image,
                timestep_indice,
            ) = self.prepare_denoising_data(denoising_dict, None, noise)

            if compute_generator_gradient:
                with self.network_context_manager:
                    generator_velocity = self._run_sd35_model(
                        self.model,
                        noisy_image,
                        timesteps,
                        denoising_cond_dict,
                        # guidance=None,
                    )
                    generated_image = (
                        noisy_image - sigmas * generator_velocity
                    ).to(noisy_image.dtype)
                    dmd_loss, dmd_log = (
                        self.compute_sd35_external_cfg_dr_dmd_loss(
                            generated_image,
                            denoising_cond_dict,
                        )
                    )
                    (
                        rc_isg_loss,
                        _,
                        _,
                        rc_isg_log,
                    ) = self.get_sd35_external_cfg_rc_isg_guidance(
                        noisy_image,
                        timestep_indice,
                        generator_velocity,
                        denoising_cond_dict,
                    )
                    t2d_weight = (
                        self._current_t2d_flow_weight()
                    )
                    if t2d_weight > 0.0:
                        (
                            t2d_loss,
                            t2d_log,
                        ) = self._compute_t2d_flow_loss(
                            generated_image,
                            denoising_cond_dict,
                            reference_gradient=dmd_log["dmtrain_grad"],
                            effective_weight=t2d_weight,
                            student_sigmas=sigmas,
                        )
                    else:
                        t2d_loss = torch.zeros(
                            (),
                            device=generated_image.device,
                            dtype=torch.float32,
                        )
                        t2d_log = {}
                    if self.generator_swd_weight > 0.0:
                        with torch.autocast(
                            device_type="cuda", enabled=False
                        ):
                            generator_swd_loss = (
                                multiscale_freq_decomposed_swd_loss(
                                    generated_image.float(),
                                    real_latents.detach().float(),
                                    patch_sizes=self.generator_swd_patch_sizes,
                                    patch_weights=self.generator_swd_patch_weights,
                                    num_projections=self.generator_swd_num_projections,
                                    num_patches_sample=(
                                        self.generator_swd_num_patches_sample
                                    ),
                                    low_weight=self.generator_swd_low_weight,
                                    mid_weight=self.generator_swd_mid_weight,
                                    high_weight=self.generator_swd_high_weight,
                                )
                            )
                    else:
                        generator_swd_loss = torch.zeros(
                            (),
                            device=generated_image.device,
                            dtype=torch.float32,
                        )
                    # Four separately attributable injections: baseline DMD,
                    # baseline ISG, learned T2D displacement and endpoint FD-SWD.
                    generator_loss = (
                        self.dmd_weight * dmd_loss
                        + self.rc_isg_weight * rc_isg_loss
                        + t2d_weight * t2d_loss
                        + self.generator_swd_weight * generator_swd_loss
                    )

                # Normal backward pass for actual training
                generator_loss.backward()             
                did_generator_step = self._step_generator_lora()
            else:
                with torch.no_grad(), self.network_context_manager:
                    generator_velocity = self._run_sd35_model(
                        self.model,
                        noisy_image,
                        timesteps,
                        denoising_cond_dict,
                        # guidance=None,
                    )
                    generated_image = (
                        noisy_image - sigmas * generator_velocity
                    ).to(noisy_image.dtype)
                generator_loss = torch.zeros((), device="cuda")
                dmd_loss = torch.zeros((), device="cuda")
                rc_isg_loss = torch.zeros((), device="cuda")
                t2d_loss = torch.zeros((), device="cuda")
                generator_swd_loss = torch.zeros((), device="cuda")
                t2d_weight = 0.0
                dmd_log = {}
                rc_isg_log = {}
                t2d_log = {}

            # R_gen follows the moving Generator distribution with ordinary
            # flow matching. R_real is trained separately below on a paired
            # Teacher-clean -> real full-displacement flow.
            (
                refiner_timesteps,
                refiner_sigmas,
                refiner_noise,
            ) = self._sample_flow_coordinates(generated_image.detach())
            noisy_gen = self._add_flow_noise(
                generated_image.detach(), refiner_sigmas, refiner_noise
            )
            with self.network_context_manager:
                refiner_gen_loss, refiner_gen_log = (
                    self._compute_refiner_velocity_field_loss(
                        generated_image.detach(),
                        noisy_gen,
                        refiner_noise,
                        refiner_timesteps,
                        refiner_sigmas,
                        denoising_cond_dict,
                        guidance=self.refiner_train_guidance,
                        branch="gen",
                    )
                )
            refiner_gen_loss.backward()
            
            
            self._accumulate_staging_lora_gradients("gen")
            self.refiner_gen_microbatches += 1
            self._step_refiner_if_ready("gen")
            # Apply IDA only after this iteration's F_gen accumulation window
            # has closed. This keeps pending gradients consistent while still
            # anchoring F_gen immediately after each successful Generator step.
            if did_generator_step:
                self._apply_ida_to_gen_field(current_iter)

            with self.network_context_manager:
                refiner_real_loss, refiner_real_log = (
                    self._compute_refiner_velocity_field_loss(
                        real_latents.detach(),
                        None,
                        refiner_noise,
                        refiner_timesteps,
                        refiner_sigmas,
                        denoising_cond_dict,
                        guidance=None,
                        branch="real",
                    )
                )
            refiner_real_loss.backward()
            
            self._accumulate_staging_lora_gradients("real")
            self.refiner_real_microbatches += 1
            self._step_refiner_if_ready("real")

            torch.cuda.synchronize()
            iter_end_time = time.time()
            iter_time = iter_end_time - iter_begin_time
            iter_begin_time = iter_end_time
            iter_time_list.append(iter_time)
            if len(iter_time_list) > 100:
                iter_time_list.pop(0)

            if current_iter % 50 == 0 and self.rank == 0:
                with torch.no_grad():
                    batch_id = 0
                    decoded = [
                        self.differentiable_decode_first_stage(
                            latent.to(self.weight_dtype)
                        )
                        for latent in (
                            generated_image,
                            clean_image,
                            real_latents,
                        )
                    ]
                    to_numpy = lambda tensor: (
                        tensor[batch_id]
                        .detach()
                        .permute(1, 2, 0)
                        .float()
                        .cpu()
                        .numpy()
                    )
                    to_image = lambda array: (
                        (array + 1).clip(0, 2) / 2.0 * 255
                    ).astype(np.uint8)
                    image_strip = np.concatenate(
                        [to_image(to_numpy(item)) for item in decoded], axis=1
                    )
                    image_log_dir = osp.join(self.save_path, "image_log")
                    os.makedirs(image_log_dir, exist_ok=True)
                    # Use the original denoising_step_list index for filename
                    timestep_index = int(timestep_indice[0].item()) if timestep_indice is not None else 0
                    anchor_index = int(self.denoising_step_list[timestep_index].item())
                    image_path = osp.join(
                        image_log_dir,
                        f"image_log-{current_iter}-{anchor_index}.jpg",
                    )
                    Image.fromarray(image_strip).save(image_path)

            if current_iter % self.log_interval == 0 and self.rank == 0:
                dmd_f_gen = float(
                    dmd_log.get("F_gen_abs", torch.zeros(())).cpu()
                )
                dmd_f_real = float(
                    dmd_log.get("Teacher_abs", torch.zeros(())).cpu()
                )
                dmd_bridge = float(
                    dmd_log.get("bridge_abs", torch.zeros(())).cpu()
                )
                dmd_bridge_identity_error = float(
                    dmd_log.get(
                        "bridge_identity_error", torch.zeros(())
                    ).cpu()
                )
                dmd_analytic_error = float(
                    dmd_log.get("residual_analytic_error", torch.zeros(())).cpu()
                )
                dmd_gradient_norm = float(
                    dmd_log.get("dmtrain_gradient_norm", torch.zeros(())).cpu()
                )
                dmd_gradient_abs = float(
                    dmd_log.get("dmtrain_gradient_abs", torch.zeros(())).cpu()
                )
                dmd_normalizer_min = float(
                    dmd_log.get("dmd_normalizer_min", torch.zeros(())).cpu()
                )
                dmd_velocity_gap = float(
                    dmd_log.get(
                        "refiner_velocity_gap_abs", torch.zeros(())
                    ).cpu()
                )
                dmd_velocity_gap_max = float(
                    dmd_log.get(
                        "refiner_velocity_gap_max", torch.zeros(())
                    ).cpu()
                )
                dmd_bridge_max = float(
                    dmd_log.get("bridge_max", torch.zeros(())).cpu()
                )
                generator_loss_value = float(generator_loss.detach().cpu())
                dmd_loss_value = float(dmd_loss.detach().cpu())
                swd_loss_value = float(generator_swd_loss.detach().cpu())
                dmd_gen_guidance = float(
                    dmd_log.get("dmd_gen_guidance", torch.zeros(())).cpu()
                )
                dmd_real_guidance = float(
                    dmd_log.get("dmd_real_guidance", torch.zeros(())).cpu()
                )
                rc_isg_guidance = float(
                    rc_isg_log.get("isg_guidance", torch.zeros(())).cpu()
                )
                t2d_loss_value = float(
                    t2d_loss.detach().cpu()
                )
                T2D_raw_flow_abs = float(
                    t2d_log.get(
                        "T2D_raw_flow_abs", torch.zeros(())
                    ).cpu()
                )
                T2D_raw_flow_max = float(
                    t2d_log.get(
                        "T2D_raw_flow_max", torch.zeros(())
                    ).cpu()
                )
                endpoint_zero_ratio = float(
                    t2d_log.get(
                        "T2D_zero_ratio", torch.zeros(())
                    ).cpu()
                )
                endpoint_grad_abs = float(
                    t2d_log.get(
                        "T2D_gradient_abs", torch.zeros(())
                    ).cpu()
                )
                endpoint_grad_norm = float(
                    t2d_log.get(
                        "T2D_gradient_norm", torch.zeros(())
                    ).cpu()
                )
                refiner_gen_loss_value = float(refiner_gen_loss.detach().cpu())
                refiner_real_loss_value = float(refiner_real_loss.detach().cpu())
                refiner_gen_velocity_error = float(
                    refiner_gen_log["F_gen_velocity_error"].detach().cpu()
                )
                refiner_real_velocity_error = float(
                    refiner_real_log["R_real_residual_error"].detach().cpu()
                )
                refiner_gen_z0_error = float(
                    refiner_gen_log["F_gen_z0_error"].detach().cpu()
                )
                refiner_real_z0_error = float(
                    refiner_real_log[
                        "teacher_reconstruction_residual_abs"
                    ].detach().cpu()
                )
                progress_bar.set_postfix(
                    G=f"{generator_loss_value:.4f}",
                    DMD=f"{dmd_loss_value:.2e}",
                    ISG=f"{float(rc_isg_loss.detach().cpu()):.4f}",
                    T2D=f"{t2d_loss_value:.2e}",
                    SWD=f"{swd_loss_value:.2e}",
                    F_gen=f"{refiner_gen_loss_value:.4f}",
                    R_real=f"{refiner_real_loss_value:.4f}",
                    F_upd=(
                        f"{self.refiner_gen_updates}/"
                        f"{self.refiner_real_updates}"
                    ),
                    F_skip=(
                        f"{self.refiner_gen_skipped_updates}/"
                        f"{self.refiner_real_skipped_updates}"
                    ),
                    IDA=self.ida_updates,
                    refresh=False,
                )
                log_message = (
                    f"iter {current_iter}/{self.num_total_iters}, "
                    f"G: {generator_loss_value:.6f}, "
                    f"DMD: {dmd_loss_value:.3e}, "
                    f"ISG: {float(rc_isg_loss.detach().cpu()):.6f}, "
                    f"T2D-flow: {t2d_loss_value:.3e}"
                    f"*{t2d_weight:.4f}, "
                    f"SWD: {swd_loss_value:.3e}, "
                    f"DMD external CFG(gen/real): "
                    f"{dmd_gen_guidance:.2f}/{dmd_real_guidance:.2f}, "
                    f"ISG Teacher CFG: {rc_isg_guidance:.2f}, "
                    f"F_gen loss: {refiner_gen_loss_value:.6f}, "
                    f"R_real loss: {refiner_real_loss_value:.6f}, "
                    f"|T2D(z_G)| mean/max/zero: "
                    f"{T2D_raw_flow_abs:.3e}/"
                    f"{T2D_raw_flow_max:.3e}/"
                    f"{endpoint_zero_ratio:.3e}, "
                    f"T2D step pre_rms/mean/L2: "
                    f"{float(t2d_log.get('T2D_step_rms_before', torch.zeros(())).cpu()):.3e}/"
                    f"{endpoint_grad_abs:.3e}/{endpoint_grad_norm:.3e}, "
                    f"T2D clip/guidance: "
                    f"{float(t2d_log.get('T2D_clip_scale', torch.zeros(())).cpu()):.3e}/"
                    f"{self.t2d_flow_base_guidance:.2f}, "
                    f"Field |F_gen|/|Teacher|/|z0_bridge|: "
                    f"{dmd_f_gen:.3e}/{dmd_f_real:.3e}/{dmd_bridge:.3e}, "
                    f"z0 bridge max: {dmd_bridge_max:.3e}, "
                    f"DMD |grad|/L2/norm_min: "
                    f"{dmd_gradient_abs:.3e}/{dmd_gradient_norm:.3e}/"
                    f"{dmd_normalizer_min:.3e}, "
                    f"DMD field gap mean/max: "
                    f"{dmd_velocity_gap:.3e}/{dmd_velocity_gap_max:.3e}, "
                    f"bridge/analytic err: "
                    f"{dmd_bridge_identity_error:.3e}/"
                    f"{dmd_analytic_error:.3e}, "
                    f"F_gen velocity/z0 err: "
                    f"{refiner_gen_velocity_error:.3e}/"
                    f"{refiner_gen_z0_error:.3e}, "
                    f"R_real residual/Teacher-recon err: "
                    f"{refiner_real_velocity_error:.3e}/"
                    f"{refiner_real_z0_error:.3e}, "
                    f"Refiner update/window/skip/micro: "
                    f"{self.refiner_gen_updates}/"
                    f"{self.refiner_real_updates} | "
                    f"{self.refiner_gen_windows}/"
                    f"{self.refiner_real_windows} | "
                    f"{self.refiner_gen_skipped_updates}/"
                    f"{self.refiner_real_skipped_updates} | "
                    f"{self.refiner_gen_microbatches}/"
                    f"{self.refiner_real_microbatches}, "
                    f"Generator update/window/micro: "
                    f"{self.generator_updates}/{self.generator_windows}/"
                    f"{self.generator_microbatches}, "
                    f"IDA update/last/decay: {self.ida_updates}/"
                    f"{self.last_ida_iter}/{self.ida_w:.4f}, "
                    f"Generator skip: {self.generator_skipped_updates}, "
                    f"lr: {self.optimizer.param_groups[0]['lr']:.2e}, "
                    f"refiner lr: "
                    f"{self.optimizer_refiner_gen.param_groups[0]['lr']:.2e}/"
                    f"{self.optimizer_refiner_real.param_groups[0]['lr']:.2e}, "
                    f"iter time avg: {sum(iter_time_list) / len(iter_time_list):.3f}"
                )
                progress_bar.write(log_message)

            if current_iter % self.save_interval == 0:
                if (
                    self.generator_microbatches
                    or
                    self.refiner_gen_microbatches
                    or self.refiner_real_microbatches
                ):
                    raise RuntimeError(
                        "Checkpoint interval splits Generator/Refiner gradient "
                        "accumulation."
                    )
                self.save(current_iter)

        progress_bar.close()
        if (
            self.num_total_iters > self.last_iter
            and self.num_total_iters % self.save_interval != 0
        ):
            self.save(self.num_total_iters)
        if self.t2d_flow_save_final_swa:
            self._save_final_swa()

    def get_current_state_dict(self):
        internal = self._cpu_parameter_state(self.generator_lora_params)
        exported = {
            _peft_export_lora_key(name): tensor
            for name, tensor in internal.items()
        }
        if len(exported) != len(internal):
            raise RuntimeError("Generator PEFT export has key collisions.")
        return exported

    @staticmethod
    def _cpu_parameter_state(parameter_dict):
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in parameter_dict.items()
        }

    @staticmethod
    def _strict_load_parameter_state(parameter_dict, state, label):
        expected, supplied = set(parameter_dict), set(state)
        if expected != supplied:
            raise RuntimeError(
                f"{label} checkpoint keys differ; "
                f"missing={sorted(expected - supplied)[:8]}, "
                f"extra={sorted(supplied - expected)[:8]}"
            )
        with torch.no_grad():
            for name, parameter in parameter_dict.items():
                tensor = state[name]
                if tuple(tensor.shape) != tuple(parameter.shape):
                    raise RuntimeError(
                        f"{label}[{name}] shape {tuple(tensor.shape)} != "
                        f"{tuple(parameter.shape)}"
                    )
                parameter.copy_(
                    tensor.to(device=parameter.device, dtype=parameter.dtype)
                )

    @staticmethod
    def _optimizer_state_to_cuda(optimizer):
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.cuda(non_blocking=True)

    @staticmethod
    def _atomic_torch_save(package, path, transaction_id):
        temp_path = f"{path}.tmp.{transaction_id}"
        with open(temp_path, "wb") as handle:
            torch.save(package, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)

    @staticmethod
    def _atomic_yaml_save(package, path, transaction_id):
        temp_path = f"{path}.tmp.{transaction_id}"
        with open(temp_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(package, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)

    def _fsdp_lazy_init_warmup(self):
        """Initialize the SD3.5 Generator FSDP graph before state loading."""
        generator_was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                batch_size = 1
                dummy_latents = torch.zeros(
                    batch_size,
                    self.latent_channel,
                    self.latent_resolution,
                    self.latent_resolution,
                    device="cuda",
                    dtype=self.weight_dtype,
                )
                dummy_timesteps = torch.zeros(
                    batch_size, device="cuda", dtype=torch.float32
                )
                dummy_cond = {
                    "prompt_embeds": self.empty_prompt_embeds.expand(
                        batch_size, -1, -1
                    ),
                    "pooled_prompt_embeds": (
                        self.empty_pooled_prompt_embeds.expand(
                            batch_size, -1
                        )
                    ),
                    "uncond_prompt_embeds": (
                        self.empty_prompt_embeds.expand(batch_size, -1, -1)
                    ),
                    "uncond_pooled_prompt_embeds": (
                        self.empty_pooled_prompt_embeds.expand(
                            batch_size, -1
                        )
                    ),
                }
                self._run_sd35_model(
                    self.model,
                    dummy_latents,
                    dummy_timesteps,
                    dummy_cond,
                    guidance=1.0,
                )
        finally:
            if generator_was_training:
                self.model.train()
        torch.cuda.synchronize()
        dist.barrier()

    def load_checkpoint(self):
        required = [
            self.resume_model_ckpt_path,
            self.resume_lora_gen_ckpt_path,
            self.resume_lora_real_ckpt_path,
            self.resume_scheduler_ckpt_path,
            self.resume_manifest_path,
        ]
        missing = [path for path in required if not osp.exists(path)]
        if missing:
            raise FileNotFoundError(
                f"Incomplete SD3.5 T2D-LoRA checkpoint: {missing}"
            )

        checkpoint_format = _CHECKPOINT_FORMAT
        with open(self.resume_manifest_path, encoding="utf-8") as handle:
            manifest = yaml.safe_load(handle)
        if not isinstance(manifest, dict):
            raise RuntimeError("Checkpoint manifest is not a mapping.")
        if manifest.get("format") != checkpoint_format:
            raise RuntimeError("Checkpoint manifest format is incompatible.")
        if int(manifest.get("iteration", -1)) != self.last_iter:
            raise RuntimeError("Checkpoint manifest iteration does not match last_iter.")
        checkpoint_id = manifest.get("checkpoint_id")
        if not isinstance(checkpoint_id, str) or not checkpoint_id:
            raise RuntimeError("Checkpoint manifest is missing its transaction ID.")
        expected_checkpoint_paths = (
            self.resume_model_ckpt_path,
            self.resume_lora_gen_ckpt_path,
            self.resume_lora_real_ckpt_path,
            self.resume_scheduler_ckpt_path,
        )
        expected_files = {
            osp.basename(path): path for path in expected_checkpoint_paths
        }
        manifest_files = manifest.get("files")
        if not isinstance(manifest_files, dict) or set(manifest_files) != set(
            expected_files
        ):
            raise RuntimeError("Checkpoint manifest file set is incomplete.")
        for name, path in expected_files.items():
            if int(manifest_files[name]) != osp.getsize(path):
                raise RuntimeError(
                    f"Checkpoint file size does not match manifest: {name}."
                )

        self._fsdp_lazy_init_warmup()

        model_package = torch.load(
            self.resume_model_ckpt_path, map_location="cpu"
        )
        if model_package.get("format") != checkpoint_format:
            raise RuntimeError(
                f"Checkpoint is not {checkpoint_format}; legacy checkpoints "
                "are intentionally incompatible."
            )
        if model_package.get("checkpoint_id") != checkpoint_id:
            raise RuntimeError("Model file does not match checkpoint manifest.")
        if int(model_package.get("iteration", -1)) != self.last_iter:
            raise RuntimeError("Model checkpoint iteration does not match last_iter.")
        if model_package.get("refiner_spec") != self.refiner_checkpoint_spec:
            raise RuntimeError(
                "Checkpoint Refiner/Teacher/scheduler specification differs "
                "from the current configuration."
            )
        self._strict_load_parameter_state(
            self.generator_lora_params,
            model_package["generator_lora_internal"],
            "Generator LoRA",
        )

        gen_package = torch.load(
            self.resume_lora_gen_ckpt_path, map_location="cpu"
        )
        real_package = torch.load(
            self.resume_lora_real_ckpt_path, map_location="cpu"
        )
        if any(
            package.get("format") != checkpoint_format
            for package in (gen_package, real_package)
        ):
            raise RuntimeError("LoRA checkpoint format is incompatible.")
        if any(
            package.get("checkpoint_id") != checkpoint_id
            for package in (gen_package, real_package)
        ):
            raise RuntimeError(
                "Model and field-LoRA files come from different checkpoints."
            )
        if any(
            int(package.get("iteration", -1)) != self.last_iter
            for package in (gen_package, real_package)
        ):
            raise RuntimeError("LoRA checkpoint iterations do not match last_iter.")
        expected_definitions = {
            "gen": "complete_flow_velocity_generator_distribution_cfg1",
            "real": "lora_full_teacher_to_data_displacement",
        }
        if gen_package.get("field_definition") != expected_definitions["gen"]:
            raise RuntimeError("F_gen checkpoint has an incompatible field target.")
        if real_package.get("field_definition") != expected_definitions["real"]:
            raise RuntimeError("F_real checkpoint has an incompatible field target.")
        self._strict_load_parameter_state(
            dict(self.lora_gen_params.items()), gen_package["online"], "F_gen"
        )
        self._strict_load_parameter_state(
            dict(self.lora_real_params.items()),
            real_package["online"],
            "R_real T2D displacement",
        )

        scheduler_package = torch.load(
            self.resume_scheduler_ckpt_path, map_location="cpu"
        )
        if scheduler_package.get("format") != checkpoint_format:
            raise RuntimeError("Scheduler checkpoint format is incompatible.")
        if scheduler_package.get("checkpoint_id") != checkpoint_id:
            raise RuntimeError(
                "Model and optimizer/scheduler files come from different checkpoints."
            )
        if int(scheduler_package.get("iteration", -1)) != self.last_iter:
            raise RuntimeError(
                "Scheduler checkpoint iteration does not match last_iter."
            )
        self.optimizer.load_state_dict(scheduler_package["optimizer"])
        self.optimizer_refiner_gen.load_state_dict(
            scheduler_package["optimizer_refiner_gen"]
        )
        self.optimizer_refiner_real.load_state_dict(
            scheduler_package["optimizer_refiner_real"]
        )
        self.lr_scheduler.load_state_dict(scheduler_package["lr_scheduler"])
        self.refiner_gen_lr_scheduler.load_state_dict(
            scheduler_package["refiner_gen_lr_scheduler"]
        )
        self.refiner_real_lr_scheduler.load_state_dict(
            scheduler_package["refiner_real_lr_scheduler"]
        )
        for optimizer in (
            self.optimizer,
            self.optimizer_refiner_gen,
            self.optimizer_refiner_real,
        ):
            self._optimizer_state_to_cuda(optimizer)
        counters = scheduler_package.get("counters", {})
        required_counters = {
            "refiner_gen_updates",
            "refiner_real_updates",
            "refiner_gen_windows",
            "refiner_real_windows",
            "refiner_gen_skipped_updates",
            "refiner_real_skipped_updates",
            "generator_updates",
            "generator_windows",
            "generator_skipped_updates",
            "ida_updates",
            "last_ida_iter",
        }
        missing_counters = sorted(required_counters - set(counters))
        if missing_counters:
            raise RuntimeError(
                f"Checkpoint is missing training counters: {missing_counters}"
            )
        self.refiner_gen_updates = int(counters.get("refiner_gen_updates", 0))
        self.refiner_real_updates = int(counters.get("refiner_real_updates", 0))
        self.refiner_gen_windows = int(counters.get("refiner_gen_windows", 0))
        self.refiner_real_windows = int(counters.get("refiner_real_windows", 0))
        self.refiner_gen_skipped_updates = int(
            counters.get("refiner_gen_skipped_updates", 0)
        )
        self.refiner_real_skipped_updates = int(
            counters.get("refiner_real_skipped_updates", 0)
        )
        self.generator_updates = int(counters.get("generator_updates", 0))
        self.generator_windows = int(counters.get("generator_windows", 0))
        self.generator_skipped_updates = int(
            counters.get("generator_skipped_updates", 0)
        )
        self.ida_updates = int(counters.get("ida_updates", 0))
        self.last_ida_iter = int(counters.get("last_ida_iter", 0))
        # Checkpoints are constrained to completed accumulation windows.
        self.generator_microbatches = 0
        generator_update_period = self.GD * self.generator_accumulation_steps
        expected_generator_windows = self.last_iter // generator_update_period
        expected_refiner_windows = (
            self.last_iter // self.refiner_accumulation_steps
        )
        expected_counters = {
            "generator_windows": expected_generator_windows,
            "refiner_gen_windows": expected_refiner_windows,
            "refiner_real_windows": expected_refiner_windows,
        }
        actual_counters = {
            name: int(counters[name]) for name in expected_counters
        }
        if actual_counters != expected_counters:
            raise RuntimeError(
                "Checkpoint training counters do not match the configured "
                f"cadence: actual={actual_counters}, "
                f"expected={expected_counters}."
            )
        if (
            min(
                self.generator_updates,
                self.generator_skipped_updates,
                self.generator_windows,
            ) < 0
            or self.generator_updates + self.generator_skipped_updates
            != self.generator_windows
        ):
            raise RuntimeError(
                "Generator checkpoint counters violate successful + skipped "
                f"= windows: {self.generator_updates} + "
                f"{self.generator_skipped_updates} != {self.generator_windows}."
            )
        ida_is_active = self.ida_enabled and self.ida_w < 1.0
        expected_ida_updates = self.generator_updates if ida_is_active else 0
        if self.ida_updates != expected_ida_updates:
            raise RuntimeError(
                f"IDA updates {self.ida_updates} != expected "
                f"{expected_ida_updates} successful Generator updates."
            )
        if self.ida_updates == 0:
            if self.last_ida_iter != 0:
                raise RuntimeError(
                    "last_ida_iter must be zero without IDA updates."
                )
        elif (
            self.last_ida_iter <= 0
            or self.last_ida_iter > self.last_iter
            or self.last_ida_iter % generator_update_period != 0
        ):
            raise RuntimeError(
                "last_ida_iter is not a valid Generator update iteration."
            )
        for branch in ("gen", "real"):
            successful = int(counters[f"refiner_{branch}_updates"])
            skipped = int(counters[f"refiner_{branch}_skipped_updates"])
            windows = int(counters[f"refiner_{branch}_windows"])
            if min(successful, skipped, windows) < 0 or successful + skipped != windows:
                raise RuntimeError(
                    f"Refiner-{branch} checkpoint counters violate "
                    f"successful + skipped = windows: "
                    f"{successful} + {skipped} != {windows}."
                )
        self.refiner_gen_microbatches = 0
        self.refiner_real_microbatches = 0
        self.current_iter = int(self.last_iter)
        self._broadcast_refiner_parameters()
        self.switch_lora("real")
        dist.barrier()
        if self.rank == 0:
            print(
                "Resumed SD3.5 SenseFlow endpoint-LoRA checkpoint at "
                f"{self.last_iter}."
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
                    f"[SD3.5 Ergodic-SWA] No numeric ckpt_model_<iter>.pth found in {self.save_path}; skipping."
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
                    try:
                        pkg = torch.load(path, map_location="cpu", weights_only=False)
                    except TypeError:
                        pkg = torch.load(path, map_location="cpu")
                    sd = pkg.get("generator_lora_peft", pkg.get("model"))
                    if not isinstance(sd, dict) or not sd:
                        raise RuntimeError(
                            f"Checkpoint {path} is missing generator_lora_peft/model state dict."
                        )
                    sds.append(sd)
                    selected_iters.append(it)

                keys = list(sds[0].keys())
                for sd in sds[1:]:
                    if set(sd.keys()) != set(keys):
                        raise RuntimeError(
                            "Inconsistent LoRA keys across ergodic checkpoints."
                        )

                k_count = len(tail)
                base_rank = int(self.refiner_lora_config.r)
                base_alpha = int(self.refiner_lora_config.lora_alpha)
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

                checkpoint_id = uuid.uuid4().hex
                swa_path = osp.join(self.save_path, self.t2d_flow_swa_filename)
                swa_package = {
                    "format": _CHECKPOINT_FORMAT,
                    "checkpoint_id": checkpoint_id,
                    "iteration": int(self.num_total_iters),
                    "ergodic_swa": True,
                    "ergodic_num_nodes": k_count,
                    "ergodic_iters": selected_iters,
                    "lora_rank": k_count * base_rank,
                    "lora_alpha": k_count * base_alpha,
                    "base_lora_rank": base_rank,
                    "base_lora_alpha": base_alpha,
                    "refiner_spec": self.refiner_checkpoint_spec,
                    "generator_lora_peft": concat_sd,
                    "model": concat_sd,
                }
                self._atomic_torch_save(swa_package, swa_path, checkpoint_id)
                print(
                    f"saved {k_count}-node ergodic averaged checkpoint to {swa_path} "
                    f"(iters={selected_iters}, rank={k_count * base_rank}, "
                    f"alpha={k_count * base_alpha})"
                )
        dist.barrier()

    def save(self, save_iter):
        if self.rank == 0:
            checkpoint_id = uuid.uuid4().hex
            generator_internal = self._cpu_parameter_state(
                self.generator_lora_params
            )
            generator_peft = {
                _peft_export_lora_key(name): tensor
                for name, tensor in generator_internal.items()
            }
            if len(generator_peft) != len(generator_internal):
                raise RuntimeError("Generator PEFT export has key collisions.")
            model_package = {
                "format": _CHECKPOINT_FORMAT,
                "checkpoint_id": checkpoint_id,
                "iteration": save_iter,
                "refiner_spec": self.refiner_checkpoint_spec,
                "generator_lora_internal": generator_internal,
                "generator_lora_peft": generator_peft,
                "model": generator_peft,
            }
            gen_package = {
                "format": _CHECKPOINT_FORMAT,
                "checkpoint_id": checkpoint_id,
                "iteration": save_iter,
                "field_definition": (
                    "complete_flow_velocity_generator_distribution_cfg1"
                ),
                "online": self._cpu_parameter_state(
                    dict(self.lora_gen_params.items())
                ),
            }
            real_package = {
                "format": _CHECKPOINT_FORMAT,
                "checkpoint_id": checkpoint_id,
                "iteration": save_iter,
                "field_definition": (
                    "lora_full_teacher_to_data_displacement"
                ),
                "online": self._cpu_parameter_state(
                    dict(self.lora_real_params.items())
                ),
            }
            scheduler_package = {
                "format": _CHECKPOINT_FORMAT,
                "checkpoint_id": checkpoint_id,
                "iteration": save_iter,
                "optimizer": self.optimizer.state_dict(),
                "optimizer_refiner_gen": self.optimizer_refiner_gen.state_dict(),
                "optimizer_refiner_real": self.optimizer_refiner_real.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "refiner_gen_lr_scheduler": (
                    self.refiner_gen_lr_scheduler.state_dict()
                ),
                "refiner_real_lr_scheduler": (
                    self.refiner_real_lr_scheduler.state_dict()
                ),
                "counters": {
                    "refiner_gen_updates": self.refiner_gen_updates,
                    "refiner_real_updates": self.refiner_real_updates,
                    "refiner_gen_windows": self.refiner_gen_windows,
                    "refiner_real_windows": self.refiner_real_windows,
                    "refiner_gen_skipped_updates": (
                        self.refiner_gen_skipped_updates
                    ),
                    "refiner_real_skipped_updates": (
                        self.refiner_real_skipped_updates
                    ),
                    "generator_updates": self.generator_updates,
                    "generator_windows": self.generator_windows,
                    "generator_skipped_updates": (
                        self.generator_skipped_updates
                    ),
                    "ida_updates": self.ida_updates,
                    "last_ida_iter": self.last_ida_iter,
                },
            }
            model_save_path = osp.join(
                self.save_path, "ckpt_model_{}.pth".format(save_iter)
            )
            lora_gen_save_path = osp.join(
                self.save_path, "ckpt_lora_gen_{}.pth".format(save_iter)
            )
            lora_real_save_path = osp.join(
                self.save_path, "ckpt_lora_real_{}.pth".format(save_iter)
            )
            scheduler_save_path = osp.join(
                self.save_path, "ckpt_scheduler_{}.pth".format(save_iter)
            )
            manifest_save_path = osp.join(
                self.save_path,
                "checkpoint_manifest_{}.yaml".format(save_iter),
            )

            print("saving checkpoint to {}".format(model_save_path))
            checkpoint_packages = (
                (model_package, model_save_path),
                (gen_package, lora_gen_save_path),
                (real_package, lora_real_save_path),
                (scheduler_package, scheduler_save_path),
            )
            for package, path in checkpoint_packages:
                self._atomic_torch_save(package, path, checkpoint_id)
            manifest = {
                "format": _CHECKPOINT_FORMAT,
                "checkpoint_id": checkpoint_id,
                "iteration": int(save_iter),
                "files": {
                    osp.basename(path): int(osp.getsize(path))
                    for _, path in checkpoint_packages
                },
            }
            self._atomic_yaml_save(
                manifest, manifest_save_path, checkpoint_id
            )

            last_iter_tmp = osp.join(self.save_path, "last_iter.tmp")
            with open(last_iter_tmp, "w", encoding="utf-8") as handle:
                handle.write(str(save_iter))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(last_iter_tmp, osp.join(self.save_path, "last_iter"))
            print("save done")

        torch.cuda.synchronize()
        dist.barrier()
        self.last_iter = int(save_iter)

    VARIANT_NAME = "sd35-large-senseflow-rgen-t2d-rreal-0904"

    def _constant_guidance(self, value, batch_size, device):
        return torch.full(
            (batch_size,),
            float(value),
            device=device,
            dtype=torch.float32,
        )

    def build_model(self):
        self._build_common_model()

        model_config = self.config.get("model", {})
        dual_config = model_config.get(
            "dual_refiner",
            self.config.get(
                "dual_refiner", self.config.get("dual_residual", {})
            ),
        )
        aligned_config = dual_config.get(
            "senseflow_aligned", dual_config.get("teacher_factorized", {})
        )
        endpoint_config = aligned_config.get(
            "endpoint_refiner", dual_config.get("endpoint_refiner", {})
        )

        deprecated = sorted(
            key
            for key in (
                "real_residual_scale",
                "dmd_real_residual_warmup_fraction",
            )
            if key in aligned_config
        )
        if deprecated:
            raise ValueError(
                "The endpoint objective no longer injects R_real into DMD/ISG; "
                f"remove deprecated settings: {deprecated}."
            )

        self.r_gen_guidance = float(
            aligned_config.get("r_gen_guidance", 1.0)
        )
        self.senseflow_dmd_teacher_random = bool(
            aligned_config.get("dmd_teacher_random_guidance", True)
        )
        self.senseflow_dmd_teacher_guidance = float(
            aligned_config.get("dmd_teacher_guidance", 5.0)
        )
        self.senseflow_dmd_teacher_guidance_min = float(
            aligned_config.get("dmd_teacher_guidance_min", 3.0)
        )
        self.senseflow_dmd_teacher_guidance_max = float(
            aligned_config.get("dmd_teacher_guidance_max", 10.0)
        )
        self.senseflow_isg_teacher_guidance = float(
            aligned_config.get("isg_teacher_guidance", 5.0)
        )

        self.endpoint_refiner_guidance = float(
            endpoint_config.get("guidance", 1.0)
        )
        self.endpoint_projection_index = int(
            endpoint_config.get("projection_index", 300)
        )
        if not 0 <= self.endpoint_projection_index < len(self.sigmas) - 1:
            raise ValueError(
                "endpoint_refiner.projection_index is outside the scheduler."
            )
        self.endpoint_probe_sigma = float(
            self.sigmas[self.endpoint_projection_index].detach().float().item()
        )
        self.endpoint_smoothing_sigma = float(
            endpoint_config.get("smoothing_sigma", 0.01)
        )
        self.endpoint_teacher_anchor_probability = float(
            endpoint_config.get("teacher_anchor_probability", 0.25)
        )
        self.endpoint_real_anchor_probability = float(
            endpoint_config.get("real_anchor_probability", 0.25)
        )
        self.endpoint_refiner_train_weight = float(
            endpoint_config.get("train_weight", 1.0)
        )
        self.endpoint_generator_weight = float(
            endpoint_config.get("generator_weight", 0.5)
        )
        self.endpoint_generator_warmup_updates = int(
            endpoint_config.get("generator_warmup_updates", 300)
        )
        self.endpoint_energy_eps = float(
            endpoint_config.get("energy_eps", 1.0e-8)
        )
        self.endpoint_refiner_fp32 = bool(
            endpoint_config.get(
                "fp32_difference",
                aligned_config.get("real_residual_fp32", True),
            )
        )

        guidance_values = (
            self.r_gen_guidance,
            self.senseflow_dmd_teacher_guidance,
            self.senseflow_dmd_teacher_guidance_min,
            self.senseflow_dmd_teacher_guidance_max,
            self.senseflow_isg_teacher_guidance,
            self.endpoint_refiner_guidance,
        )
        if any(value < 1.0 for value in guidance_values):
            raise ValueError("SD3.5 external CFG values must all be >= 1.")
        if self.r_gen_guidance != 1.0:
            raise ValueError(
                "R_gen replaces the no-guidance fake model and must use CFG=1."
            )
        if (
            self.senseflow_dmd_teacher_guidance_min
            > self.senseflow_dmd_teacher_guidance_max
        ):
            raise ValueError(
                "dmd_teacher_guidance_min must not exceed its maximum."
            )
        if not 0.0 < self.endpoint_probe_sigma < 1.0:
            raise ValueError(
                "The endpoint LoRA probe sigma must be strictly inside (0, 1)."
            )
        if self.endpoint_smoothing_sigma < 0.0:
            raise ValueError("endpoint_refiner.smoothing_sigma must be >= 0.")
        if any(
            value < 0.0
            for value in (
                self.endpoint_teacher_anchor_probability,
                self.endpoint_real_anchor_probability,
                self.endpoint_refiner_train_weight,
                self.endpoint_generator_weight,
            )
        ):
            raise ValueError("Endpoint probabilities/weights must be non-negative.")
        if (
            self.endpoint_teacher_anchor_probability
            + self.endpoint_real_anchor_probability
            > 1.0
        ):
            raise ValueError(
                "Endpoint teacher/real anchor probabilities must sum to <= 1."
            )
        if self.endpoint_generator_warmup_updates < 0:
            raise ValueError(
                "endpoint_refiner.generator_warmup_updates must be >= 0."
            )
        if self.endpoint_energy_eps <= 0.0:
            raise ValueError("endpoint_refiner.energy_eps must be positive.")

        # Keep the common training loop's aliases coherent.  R_real deliberately
        # has no DMD/ISG alias because neither objective may consume it.
        self.refiner_train_guidance = self.r_gen_guidance
        self.dmd_gen_guidance = self.r_gen_guidance
        self.dmd_random_real_guidance = self.senseflow_dmd_teacher_random
        self.dmd_real_guidance = self.senseflow_dmd_teacher_guidance
        self.dmd_real_guidance_min = self.senseflow_dmd_teacher_guidance_min
        self.dmd_real_guidance_max = self.senseflow_dmd_teacher_guidance_max
        self.rc_isg_random_guidance = False
        self.rc_isg_guidance = self.senseflow_isg_teacher_guidance

        spec = copy.deepcopy(self.refiner_checkpoint_spec)
        spec["variant"] = self.VARIANT_NAME
        spec["generator_loss_weights"] = {
            "dmd": self.dmd_weight,
            "isg": self.rc_isg_weight,
            "generator_z0_swd": self.generator_swd_weight,
        }
        spec["dual_field_training"] = {
            "ema": False,
            "r_gen": {
                "definition": "online_complete_fake_flow_velocity",
                "target": "epsilon-z0_generator",
                "guidance": self.r_gen_guidance,
                "loss": "sd3_logit_normal_weighted_velocity_mse",
                "timestep_support": "full_training_schedule",
            },
            "r_real": {},  # Filled by _set_t2d_checkpoint_spec below.
        }
        spec["dual_field_dmd"] = {
            "fake_field": "online(Teacher+R_gen)@CFG1",
            "target_field": "frozen_Teacher_only",
            "teacher_guidance_mode": (
                "rank0_uniform_broadcast"
                if self.senseflow_dmd_teacher_random
                else "fixed"
            ),
            "teacher_guidance": self.senseflow_dmd_teacher_guidance,
            "teacher_guidance_range": [
                self.senseflow_dmd_teacher_guidance_min,
                self.senseflow_dmd_teacher_guidance_max,
            ],
            "r_real_route": "none",
            "bridge": "z0_fake-z0_teacher",
            "normalizer": "mean_abs(z0_generator-z0_teacher)",
            "normalizer_eps": self.dmd_normalizer_eps,
        }
        spec["rc_isg"] = {
            "first_segment": "frozen_Teacher_only",
            "teacher_guidance": self.senseflow_isg_teacher_guidance,
            "generator_guidance": 1.0,
            "r_real_route": "none",
            "transition_coordinates": "native_scheduler_sigma",
        }
        self.refiner_checkpoint_spec = spec
        self._init_t2d_flow(aligned_config.get("t2d_flow", dual_config.get("t2d_flow", {})))
        self._set_t2d_checkpoint_spec()

        if self.rank == 0:
            dmd_guidance = (
                f"U({self.senseflow_dmd_teacher_guidance_min:.2f},"
                f"{self.senseflow_dmd_teacher_guidance_max:.2f})"
                if self.senseflow_dmd_teacher_random
                else f"{self.senseflow_dmd_teacher_guidance:.2f}"
            )
            print(
                "SOTA SenseFlow-aligned SD3.5 Large LoRA objective: "
                f"R_gen online CFG={self.r_gen_guidance:.2f}; "
                f"DMD Teacher CFG={dmd_guidance}; "
                f"ISG Teacher CFG={self.senseflow_isg_teacher_guidance:.2f}; "
                "R_real detached SOTA T2D flow, "
                f"native sigma index={self.t2d_flow_min_timestep}.."
                f"{self.t2d_flow_max_timestep}, source_only="
                f"{self.t2d_flow_source_only}, weight={self.t2d_flow_weight:.4f}, "
                f"scale={self.t2d_flow_scale:.2f}, max_dmd_ratio={self.t2d_flow_max_dmd_ratio:.3f}, "
                f"matched_base_CFG={self.t2d_flow_base_guidance:.2f}, "
                f"residual_target={self.t2d_flow_residual_bridge_target}, "
                f"zero_dc={self.t2d_flow_zero_dc}, "
                f"snr_balanced={self.t2d_flow_snr_balanced_rreal_loss}, "
                f"student_snr_mod={self.t2d_flow_student_snr_modulation}, no EMA."
            )

    def _endpoint_precision_context(self):
        if not self.endpoint_refiner_fp32:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", enabled=False)


    T2D_GUIDANCE_SEMANTICS = "SD35_external_CFG_matched_base_guidance"
    T2D_COORDINATES = "ascending_native_scheduler_index; model_t=sigma[index]*1000"

    def _t2d_guidance_tensor(self, batch_size, device):
        # Matched-guidance decoupled reference (default base_guidance=1.0):
        # source reconstruction, bridge base, R_real, and student injection all
        # share w_0 = base_guidance so g_w == 0 identically (1B forward at w_0=1.0).
        return torch.full(
            (batch_size,),
            float(self.t2d_flow_base_guidance),
            device=device,
            dtype=torch.float32,
        )

    def _zero_dc_flow(self, flow):
        """Remove 1x1 global per-channel DC cast while preserving 100% of spatial structure & color."""
        if not self.t2d_flow_zero_dc:
            return flow
        return flow - flow.mean(dim=(2, 3), keepdim=True)

    def _rreal_snr_weights(self, query_sigmas):
        """Population-normalized clamped Flow-Matching SNR ((1-sigma)^2 / sigma^2) over [min_timestep, max_timestep]."""
        t_support = torch.arange(
            self.t2d_flow_min_timestep,
            self.t2d_flow_max_timestep + 1,
            device=query_sigmas.device,
            dtype=torch.long,
        )
        s_sig = self.sigmas[t_support].to(
            device=query_sigmas.device, dtype=torch.float32
        )
        support_snr_mean = (
            ((1.0 - s_sig).square() / s_sig.square().clamp_min(1.0e-6))
            .clamp(
                min=self.t2d_flow_snr_weight_min,
                max=self.t2d_flow_snr_weight_max,
            )
            .mean()
            .clamp_min(1.0e-6)
        )
        q_sig = query_sigmas.float().reshape(-1)
        q_snr = (
            (1.0 - q_sig).square() / q_sig.square().clamp_min(1.0e-6)
        ).clamp(
            min=self.t2d_flow_snr_weight_min,
            max=self.t2d_flow_snr_weight_max,
        )
        return q_snr / support_snr_mean

    def _sample_t2d_coordinates(self, reference_latents):
        # Use SD3.5's actual shifted sigma lookup, not FLUX's index/1000 rule.
        indices = torch.randint(
            self.t2d_flow_min_timestep, self.t2d_flow_max_timestep + 1,
            (reference_latents.shape[0],), device=reference_latents.device,
            dtype=torch.long,
        )
        sigma_values = self.sigmas[indices].to(
            device=reference_latents.device, dtype=torch.float32
        )
        timesteps = sigma_values * self.num_train_timesteps
        sigmas = sigma_values
        while sigmas.ndim < reference_latents.ndim:
            sigmas = sigmas.unsqueeze(-1)
        return timesteps, sigmas, torch.randn_like(reference_latents, dtype=torch.float32)


    def _init_t2d_flow(self, t2d_config):
        """Configure the 4-point SOTA T2D stage without changing native DMD/ISG/CFG."""
        self.t2d_flow_weight = float(
            t2d_config.get("weight", self.endpoint_generator_weight)
        )
        self.t2d_flow_train_weight = float(
            t2d_config.get("train_weight", self.endpoint_refiner_train_weight)
        )
        self.t2d_flow_warmup_updates = int(
            t2d_config.get(
                "warmup_updates",
                t2d_config.get(
                    "warmup_successful_real_updates",
                    self.endpoint_generator_warmup_updates,
                ),
            )
        )
        self.t2d_flow_scale = float(t2d_config.get("scale", 2.0))
        self.t2d_flow_min_timestep = int(t2d_config.get("min_timestep", 20))
        self.t2d_flow_max_timestep = int(t2d_config.get("max_timestep", 500))
        self.t2d_flow_source_only = bool(t2d_config.get("source_only", False))
        self.t2d_flow_bridge_noise_std = float(
            t2d_config.get("bridge_noise_std", 0.0)
        )
        self.t2d_flow_teacher_anchor_probability = (
            self.endpoint_teacher_anchor_probability
        )
        self.t2d_flow_real_anchor_probability = self.endpoint_real_anchor_probability
        if "anchor_probability" in t2d_config:
            # SDXL's shorthand divides the anchor mass equally at both ends.
            anchor_probability = float(t2d_config["anchor_probability"])
            self.t2d_flow_teacher_anchor_probability = 0.5 * anchor_probability
            self.t2d_flow_real_anchor_probability = 0.5 * anchor_probability
        self.t2d_flow_max_dmd_ratio = float(
            t2d_config.get(
                "max_dmd_ratio",
                t2d_config.get(
                    "max_weighted_dmd_ratio", 0.12
                ),
            )
        )
        self.t2d_flow_base_guidance = float(
            t2d_config.get("base_guidance", 1.0)
        )
        self.t2d_flow_residual_bridge_target = bool(
            t2d_config.get("residual_bridge_target", True)
        )
        self.t2d_flow_zero_dc = bool(t2d_config.get("zero_dc", True))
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
        self.t2d_flow_student_signal_floor = float(
            t2d_config.get("student_signal_floor", 0.04)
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
        nonnegative = {
            "weight": self.t2d_flow_weight,
            "train_weight": self.t2d_flow_train_weight,
            "scale": self.t2d_flow_scale,
            "bridge_noise_std": self.t2d_flow_bridge_noise_std,
            "max_dmd_ratio": self.t2d_flow_max_dmd_ratio,
            "teacher_anchor_probability": self.t2d_flow_teacher_anchor_probability,
            "real_anchor_probability": self.t2d_flow_real_anchor_probability,
            "base_guidance": self.t2d_flow_base_guidance,
            "snr_weight_min": self.t2d_flow_snr_weight_min,
            "snr_weight_max": self.t2d_flow_snr_weight_max,
            "student_signal_floor": self.t2d_flow_student_signal_floor,
        }
        if any(not np.isfinite(value) or value < 0.0 for value in nonnegative.values()):
            raise ValueError(f"Invalid non-negative T2D configuration: {nonnegative}")
        if self.t2d_flow_warmup_updates < 0:
            raise ValueError("t2d_flow.warmup_updates must be non-negative.")
        if not (
            0 < self.t2d_flow_min_timestep
            <= self.t2d_flow_max_timestep < self.num_train_timesteps
        ):
            raise ValueError("T2D timesteps must satisfy 0 < min <= max < 1000.")
        if (
            self.t2d_flow_teacher_anchor_probability
            + self.t2d_flow_real_anchor_probability > 1.0
        ):
            raise ValueError("T2D anchor probabilities must sum to at most one.")
        if self.t2d_flow_swa_num_nodes < 0:
            raise ValueError("t2d_flow.swa_num_nodes must be non-negative.")
        if not 0.0 <= self.t2d_flow_swa_tail_start_fraction <= 1.0:
            raise ValueError(
                "t2d_flow.swa_tail_start_fraction must be in [0, 1]."
            )

    def _set_t2d_checkpoint_spec(self):
        """Make the SOTA R_real target explicit in checkpoint manifest."""
        spec = self.refiner_checkpoint_spec
        weights = spec["generator_loss_weights"]
        weights.pop("endpoint_r_real_energy", None)
        weights.pop("endpoint_rreal_energy", None)
        weights["t2d_flow"] = self.t2d_flow_weight
        for key in ("endpoint_real_injection", "endpoint_refiner_generator_route"):
            spec.pop(key, None)
        real_spec = {
            "definition": "remaining_zero_dc_teacher_to_data_displacement",
            "target": "(1-a)*zero_dc(z0_real-z0_teacher_source)",
            "prediction": "-sigma_query*(velocity_real-velocity_teacher)",
            "source_guidance": self.t2d_flow_base_guidance,
            "adapted_guidance": self.t2d_flow_base_guidance,
            "base_guidance": self.t2d_flow_base_guidance,
            "guidance_semantics": self.T2D_GUIDANCE_SEMANTICS,
            "residual_bridge_target": self.t2d_flow_residual_bridge_target,
            "zero_dc": self.t2d_flow_zero_dc,
            "snr_balanced_rreal_loss": self.t2d_flow_snr_balanced_rreal_loss,
            "snr_weight_range": [
                self.t2d_flow_snr_weight_min,
                self.t2d_flow_snr_weight_max,
            ],
            "source_only": self.t2d_flow_source_only,
            "teacher_anchor_probability": self.t2d_flow_teacher_anchor_probability,
            "real_anchor_probability": self.t2d_flow_real_anchor_probability,
            "bridge_noise_std": self.t2d_flow_bridge_noise_std,
            "coordinate_system": self.T2D_COORDINATES,
            "min_timestep": self.t2d_flow_min_timestep,
            "max_timestep": self.t2d_flow_max_timestep,
            "independent_source_query_noise_and_time": True,
            "frequency_projection": "zero_dc_1x1_only" if self.t2d_flow_zero_dc else "identity_full_bandwidth",
            "train_weight": self.t2d_flow_train_weight,
            "fp32_difference": self.endpoint_refiner_fp32,
            "dmd_isg_route": "none",
        }
        training = spec["dual_field_training"]
        if "r_real" in training:
            training["r_real"] = real_spec
        else:
            for key in list(training):
                if key.startswith("real_"):
                    del training[key]
            training["r_real"] = real_spec
        if "refiner_loss_weights" in spec:
            spec["refiner_loss_weights"].pop("r_real_endpoint", None)
            spec["refiner_loss_weights"].pop("endpoint_energy_eps", None)
            spec["refiner_loss_weights"]["r_real_t2d"] = self.t2d_flow_train_weight
        spec["t2d_flow"] = {
            "route": "detached_displacement_pseudo_target",
            "loss": "0.5*mse(z_G, stopgrad(z_G+step))",
            "weight": self.t2d_flow_weight,
            "scale": self.t2d_flow_scale,
            "warmup_successful_real_updates": self.t2d_flow_warmup_updates,
            "max_weighted_dmd_ratio": self.t2d_flow_max_dmd_ratio,
            "student_snr_modulation": self.t2d_flow_student_snr_modulation,
            "student_signal_floor": self.t2d_flow_student_signal_floor,
            "reference": "detached_native_DMD_gradient",
            "no_refiner_input_vjp": True,
        }

    def _sample_t2d_bridge_alpha(self, batch_size, device):
        alpha = torch.rand((batch_size, 1, 1, 1), device=device, dtype=torch.float32)
        selector = torch.rand_like(alpha)
        alpha = torch.where(
            selector < self.t2d_flow_teacher_anchor_probability,
            torch.zeros_like(alpha),
            torch.where(
                selector >= 1.0 - self.t2d_flow_real_anchor_probability,
                torch.ones_like(alpha),
                alpha,
            ),
        )
        # Retain the same draws when switching the source-only ablation.
        return torch.zeros_like(alpha) if self.t2d_flow_source_only else alpha

    def _compute_t2d_refiner_loss(self, real_latents, cond):
        """Fit R_real on the matched-guidance bridge to remaining Zero-DC displacement (1-a)*ZeroDC(z_real-z_T)."""
        self.refiner_model.zero_grad(set_to_none=True)
        real_latents = real_latents.detach().float()
        batch_size = real_latents.shape[0]
        guidance = self._t2d_guidance_tensor(batch_size, real_latents.device)
        with torch.no_grad(), self._endpoint_precision_context():
            source_timesteps, source_sigmas, source_noise = (
                self._sample_t2d_coordinates(real_latents)
            )
            noisy_real = self._add_flow_noise(real_latents, source_sigmas, source_noise)
            source_velocity = self._teacher_velocity(
                noisy_real, source_timesteps, cond, guidance
            ).float()
            teacher_clean = self._z0_from_velocity(
                noisy_real, source_sigmas, source_velocity
            )
            raw_displacement = real_latents - teacher_clean
            alpha = self._sample_t2d_bridge_alpha(batch_size, real_latents.device)
            bridge_clean = teacher_clean + alpha * raw_displacement
            if self.t2d_flow_bridge_noise_std > 0.0:
                bridge_clean = bridge_clean + (
                    self.t2d_flow_bridge_noise_std * torch.randn_like(bridge_clean)
                )
            centered_displacement = self._zero_dc_flow(raw_displacement)
            if self.t2d_flow_residual_bridge_target:
                target_flow = (1.0 - alpha) * centered_displacement
            else:
                target_flow = centered_displacement
            query_timesteps, query_sigmas, query_noise = (
                self._sample_t2d_coordinates(real_latents)
            )
            noisy_bridge = self._add_flow_noise(bridge_clean, query_sigmas, query_noise)
            base_velocity = self._teacher_velocity(
                noisy_bridge, query_timesteps, cond, guidance
            ).float()
        self.switch_lora("real")
        with self._endpoint_precision_context():
            adapted_velocity = self._refiner_velocity(
                "real", noisy_bridge, query_timesteps, cond, guidance
            ).float()
            # Algebraically identical to x0_adapted - x0_base, but avoids
            # subtracting the common noisy latent twice.
            delta_velocity = adapted_velocity - base_velocity.detach()
            predicted_flow = -query_sigmas * delta_velocity
            per_sample_mse = (
                predicted_flow.float() - target_flow.detach().float()
            ).square().mean(dim=(1, 2, 3))
            if self.t2d_flow_snr_balanced_rreal_loss:
                snr_w = self._rreal_snr_weights(query_sigmas)
                loss = (snr_w * per_sample_mse).mean()
            else:
                loss = per_sample_mse.mean()
        error = predicted_flow.detach() - target_flow
        return self.t2d_flow_train_weight * loss, {
            "R_real_loss": loss.detach(),
            "R_real_pred_abs": predicted_flow.detach().abs().mean(),
            "R_real_pred_max": predicted_flow.detach().abs().max(),
            "R_real_target_abs": target_flow.abs().mean(),
            "R_real_target_max": target_flow.abs().max(),
            "R_real_residual_error": error.abs().mean(),
            "R_real_delta_velocity_abs": delta_velocity.detach().abs().mean(),
            "R_real_zero_ratio": (predicted_flow.detach().abs() <= 1.0e-8).float().mean(),
            "teacher_reconstruction_residual_abs": raw_displacement.abs().mean(),
            "T2D_bridge_alpha_mean": alpha.mean(),
            "T2D_source_sigma_mean": source_sigmas.mean(),
            "T2D_query_sigma_mean": query_sigmas.mean(),
            "T2D_guidance": guidance[0].detach(),
            "teacher_clean": teacher_clean.detach(),
            "bridge_clean": bridge_clean.detach(),
            "bridge_plus_predicted_flow": (bridge_clean + predicted_flow.detach()).detach(),
        }

    def _current_t2d_flow_weight(self):
        if self.t2d_flow_weight <= 0.0:
            return 0.0
        if self.t2d_flow_warmup_updates <= 0:
            return self.t2d_flow_weight
        return self.t2d_flow_weight * min(
            1.0, self.refiner_real_updates / float(self.t2d_flow_warmup_updates)
        )

    def _compute_t2d_flow_loss(
        self,
        generated_image,
        cond,
        reference_gradient=None,
        effective_weight=1.0,
        student_sigmas=None,
    ):
        """Inject the learned SOTA Zero-DC displacement with continuous student-signal scaling."""
        with torch.no_grad(), self._endpoint_precision_context():
            timesteps, sigmas, noise = self._sample_t2d_coordinates(generated_image)
            noisy = self._add_flow_noise(generated_image.detach(), sigmas, noise)
            guidance = self._t2d_guidance_tensor(
                generated_image.shape[0], generated_image.device
            )
            base_velocity = self._teacher_velocity(
                noisy, timesteps, cond, guidance
            ).float()
            adapted_velocity = self._refiner_velocity(
                "real", noisy, timesteps, cond, guidance
            ).float()
            raw_flow = -sigmas * (adapted_velocity - base_velocity)
            centered_flow = self._zero_dc_flow(raw_flow)
            if (
                self.t2d_flow_student_snr_modulation
                and student_sigmas is not None
            ):
                stu_sig = (
                    1.0 - student_sigmas.float().reshape(-1)
                ).clamp_min(self.t2d_flow_student_signal_floor)
                anchor_sigs = self.sigmas[self.denoising_step_list.long()].to(
                    device=generated_image.device, dtype=torch.float32
                )
                anchor_sig_mean = (
                    (1.0 - anchor_sigs)
                    .clamp_min(self.t2d_flow_student_signal_floor)
                    .mean()
                    .clamp_min(1.0e-6)
                )
                step_mod = (stu_sig / anchor_sig_mean).view(-1, 1, 1, 1)
            else:
                step_mod = 1.0
            proposed_step = (self.t2d_flow_scale * step_mod) * centered_flow
            reduce_dims = tuple(range(1, proposed_step.ndim))
            step_rms_before = proposed_step.square().mean(
                dim=reduce_dims, keepdim=True
            ).sqrt()
            clip_scale = torch.ones_like(step_rms_before)
            if reference_gradient is not None and self.t2d_flow_max_dmd_ratio > 0.0:
                reference_rms = reference_gradient.detach().float().square().mean(
                    dim=reduce_dims, keepdim=True
                ).sqrt()
                allowed_rms = self.t2d_flow_max_dmd_ratio * self.dmd_weight * reference_rms
                weighted_step_rms = abs(float(effective_weight)) * step_rms_before
                clip_scale = torch.minimum(
                    clip_scale,
                    allowed_rms / weighted_step_rms.clamp_min(self.dmd_normalizer_eps),
                )
            proposed_step = torch.nan_to_num(
                proposed_step * clip_scale, nan=0.0, posinf=0.0, neginf=0.0
            )
        target = (generated_image.detach().float() + proposed_step).detach()
        loss = 0.5 * F.mse_loss(generated_image.float(), target)
        return loss, {
            "T2D_flow_loss": loss.detach(),
            "T2D_raw_flow_abs": raw_flow.abs().mean(),
            "T2D_raw_flow_max": raw_flow.abs().max(),
            "T2D_zero_ratio": (raw_flow.abs() <= 1.0e-8).float().mean(),
            "T2D_step_rms_before": step_rms_before.mean(),
            "T2D_clip_scale": clip_scale.mean(),
            "T2D_gradient_abs": proposed_step.abs().mean(),
            "T2D_gradient_norm": proposed_step.norm(),
            "T2D_guidance": guidance[0].detach(),
        }

    def _compute_refiner_velocity_field_loss(
        self,
        clean_latents,
        noisy_latents,
        noise,
        timesteps,
        sigmas,
        cond,
        guidance,
        branch,
    ):
        if branch == "gen":
            return self._compute_complete_field_refiner_loss(
                clean_latents,
                noisy_latents,
                noise,
                timesteps,
                sigmas,
                cond,
                guidance=self.r_gen_guidance,
                branch="gen",
            )
        if branch != "real":
            raise ValueError(f"Unknown Refiner branch: {branch!r}")
        del noisy_latents, noise, timesteps, sigmas, guidance
        return self._compute_t2d_refiner_loss(clean_latents, cond)


    def compute_sd35_external_cfg_dr_dmd_loss(self, latents, cond):
        """Original SenseFlow DMD: online fake LoRA versus frozen Teacher."""
        original_latents = latents
        batch_size = latents.shape[0]
        teacher_guidance = self._sample_sd35_external_cfg_guidance(
            batch_size,
            latents.device,
            randomize=self.senseflow_dmd_teacher_random,
            fixed_value=self.senseflow_dmd_teacher_guidance,
            guidance_min=self.senseflow_dmd_teacher_guidance_min,
            guidance_max=self.senseflow_dmd_teacher_guidance_max,
        )
        gen_guidance = self._constant_guidance(
            self.r_gen_guidance, batch_size, latents.device
        )

        with torch.no_grad():
            timesteps = torch.randint(
                int(0.02 * self.num_train_timesteps),
                min(
                    int(0.98 * self.num_train_timesteps + 1),
                    self.num_train_timesteps,
                ),
                (batch_size,),
                device=latents.device,
                dtype=torch.long,
            )
            sigmas = extract_into_tensor(
                self.sigmas, timesteps, latents.shape
            ).float()
            noise = torch.randn(
                latents.shape,
                device=latents.device,
                dtype=torch.float32,
            )
            noisy_latents = self._add_flow_noise(
                latents.detach(), sigmas, noise
            )
            model_timesteps = (
                self.sigmas[timesteps].to(
                    device=latents.device, dtype=torch.float32
                )
                * self.num_train_timesteps
            )
            fake_velocity = self._refiner_velocity(
                "gen",
                noisy_latents,
                model_timesteps,
                cond,
                gen_guidance,
            ).float()
            teacher_velocity = self._teacher_velocity(
                noisy_latents,
                model_timesteps,
                cond,
                teacher_guidance,
            ).float()

            predicted_fake_z0 = self._z0_from_velocity(
                noisy_latents, sigmas, fake_velocity
            )
            predicted_teacher_z0 = self._z0_from_velocity(
                noisy_latents, sigmas, teacher_velocity
            )
            p_teacher = latents.detach().float() - predicted_teacher_z0
            p_fake = latents.detach().float() - predicted_fake_z0
            bridge_residual = predicted_fake_z0 - predicted_teacher_z0
            dmd_numerator = p_teacher - p_fake
            analytic_bridge = sigmas.float() * (
                teacher_velocity - fake_velocity
            )
            reduce_dims = tuple(range(1, latents.ndim))
            normalizer = p_teacher.abs().mean(
                dim=reduce_dims, keepdim=True
            ).clamp_min(self.dmd_normalizer_eps)
            dmd_gradient = torch.nan_to_num(
                dmd_numerator / normalizer,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            field_gap = teacher_velocity - fake_velocity
            bridge_identity_error = (
                dmd_numerator - bridge_residual
            ).abs().max()
            analytic_error = (
                bridge_residual - analytic_bridge
            ).abs().max()

        target = (original_latents.float() - dmd_gradient.detach()).detach()
        loss = 0.5 * F.mse_loss(
            original_latents.float(), target, reduction="mean"
        )
        return loss, {
            "loss_dm": loss.detach(),
            "dmtrain_noisy_latents": noisy_latents.detach().float(),
            "dmtrain_pred_gen_image": predicted_fake_z0.detach(),
            "dmtrain_pred_real_image": predicted_teacher_z0.detach(),
            "dmtrain_grad": dmd_gradient.detach(),
            "dmtrain_gradient_abs": dmd_gradient.detach().abs().mean(),
            "dmtrain_gradient_norm": dmd_gradient.norm().detach(),
            "dmd_normalizer_min": normalizer.detach().amin(),
            "dmd_gen_guidance": gen_guidance[0].detach(),
            "dmd_real_guidance": teacher_guidance[0].detach(),
            "refiner_velocity_gap_abs": field_gap.detach().abs().mean(),
            "refiner_velocity_gap_max": field_gap.detach().abs().max(),
            "F_gen_abs": fake_velocity.detach().abs().mean(),
            "Teacher_abs": teacher_velocity.detach().abs().mean(),
            "bridge_abs": bridge_residual.detach().abs().mean(),
            "bridge_max": bridge_residual.detach().abs().max(),
            "bridge_identity_error": bridge_identity_error.detach(),
            "residual_analytic_error": analytic_error.detach(),
        }

    def get_sd35_external_cfg_rc_isg_guidance(
        self, noisy_image, timestep_indice, generator_pred, cond_dict,
    ):
        """Original SenseFlow ISG with a frozen-Teacher first segment."""
        timestep_index = int(timestep_indice.item())
        current_anchor = self.denoising_step_list[timestep_index].long()
        if timestep_index == self.num_denoising_step - 1:
            previous_anchor = torch.zeros_like(current_anchor)
        else:
            previous_anchor = self.denoising_step_list[
                timestep_index + 1
            ].long()

        low = int(previous_anchor.item()) + 50
        high = int(current_anchor.item()) - 50 + 1
        if low >= high:
            raise RuntimeError(
                f"Invalid SD3.5 ISG midpoint range [{low}, {high}) for "
                f"anchors {int(current_anchor.item())} -> "
                f"{int(previous_anchor.item())}."
            )
        middle_anchor = torch.empty(
            1, device=noisy_image.device, dtype=torch.long
        )
        if self.rank == 0:
            middle_anchor.random_(low, high)
        dist.broadcast(middle_anchor, src=0)

        current_sigma = self.sigmas[current_anchor].to(
            device=noisy_image.device, dtype=torch.float32
        ).reshape(())
        previous_sigma = self.sigmas[previous_anchor].to(
            device=noisy_image.device, dtype=torch.float32
        ).reshape(())
        middle_sigma = self.sigmas[middle_anchor].to(
            device=noisy_image.device, dtype=torch.float32
        ).reshape(())
        batch_size = noisy_image.shape[0]
        current_timesteps = (
            current_sigma * self.num_train_timesteps
        ).expand(batch_size)
        middle_timesteps = (
            middle_sigma * self.num_train_timesteps
        ).expand(batch_size)
        teacher_guidance = self._constant_guidance(
            self.senseflow_isg_teacher_guidance,
            batch_size,
            noisy_image.device,
        )

        current_to_middle = (
            middle_sigma - current_sigma
        ).view(1, 1, 1, 1)
        middle_to_previous = (
            previous_sigma - middle_sigma
        ).view(1, 1, 1, 1)
        current_to_previous = (
            previous_sigma - current_sigma
        ).view(1, 1, 1, 1)

        with torch.no_grad():
            teacher_velocity = self._teacher_velocity(
                noisy_image,
                current_timesteps,
                cond_dict,
                teacher_guidance,
            ).float()
            x_mid = (
                noisy_image.float()
                + current_to_middle * teacher_velocity
            )
            second_velocity = self._run_sd35_model(
                self.model,
                x_mid.to(noisy_image.dtype),
                middle_timesteps,
                cond_dict,
                # guidance=1.0,
            ).float()
            target_x_prev = (
                x_mid + middle_to_previous * second_velocity
            )

        generated_x_prev = (
            noisy_image.float()
            + current_to_previous * generator_pred.float()
        )
        difference = generated_x_prev - target_x_prev.detach()
        isg_loss = (
            torch.sqrt(difference.square() + 0.001**2) - 0.001
        ).mean()
        return (
            isg_loss,
            target_x_prev,
            generated_x_prev,
            {
                "isg_current_sigma": current_sigma.detach(),
                "isg_middle_sigma": middle_sigma.detach(),
                "isg_previous_sigma": previous_sigma.detach(),
                "isg_guidance": teacher_guidance[0].detach(),
            },
        )

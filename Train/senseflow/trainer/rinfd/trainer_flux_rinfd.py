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
    BackwardPrefetch,
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
)
from senseflow.utils import instantiate_from_config
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxTransformer2DModel,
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
_CHECKPOINT_FORMAT = "flux-senseflow-rgen-t2d-rreal-0904-v1"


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
def tokenize_prompt(tokenizer, prompt, max_sequence_length):
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_length=False,
        return_overflowing_tokens=False,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids
    return text_input_ids

def _encode_prompt_with_t5(
    text_encoder,
    tokenizer,
    max_sequence_length=512,
    prompt=None,
    num_images_per_prompt=1,
    device=None,
    text_input_ids=None,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("text_input_ids must be provided when the tokenizer is not specified")

    prompt_embeds = text_encoder(text_input_ids.to(device))[0]

    dtype = text_encoder.dtype
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

    _, seq_len, _ = prompt_embeds.shape

    # duplicate text embeddings and attention mask for each generation per prompt, using mps friendly method
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds

def _encode_prompt_with_clip(
    text_encoder,
    tokenizer,
    prompt: str,
    device=None,
    text_input_ids=None,
    num_images_per_prompt: int = 1,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_overflowing_tokens=False,
            return_length=False,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("text_input_ids must be provided when the tokenizer is not specified")

    prompt_embeds = text_encoder(text_input_ids.to(device), output_hidden_states=False)

    # Use pooled output of CLIPTextModel
    prompt_embeds = prompt_embeds.pooler_output
    prompt_embeds = prompt_embeds.to(dtype=text_encoder.dtype, device=device)

    # duplicate text embeddings for each generation per prompt, using mps friendly method
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, -1)

    return prompt_embeds

@torch.no_grad()
def encode_prompt(
    prompt: str,
    text_encoders,
    tokenizers,
    max_sequence_length=512,
    device=None,
    num_images_per_prompt: int = 1,
    text_input_ids_list=None,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)
    dtype = text_encoders[0].dtype
    device = device if device is not None else text_encoders[1].device
    pooled_prompt_embeds = _encode_prompt_with_clip(
        text_encoder=text_encoders[0],
        tokenizer=tokenizers[0],
        prompt=prompt,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        text_input_ids=text_input_ids_list[0] if text_input_ids_list else None,
    )

    prompt_embeds = _encode_prompt_with_t5(
        text_encoder=text_encoders[1],
        tokenizer=tokenizers[1],
        max_sequence_length=max_sequence_length,
        prompt=prompt,
        num_images_per_prompt=num_images_per_prompt,
        device=device,
        text_input_ids=text_input_ids_list[1] if text_input_ids_list else None,
    )

    text_ids = torch.zeros(batch_size, prompt_embeds.shape[1], 3).to(device=device, dtype=dtype)
    text_ids = text_ids.repeat(num_images_per_prompt, 1, 1)

    return {'prompt_embeds': prompt_embeds, 'pooled_prompt_embeds': pooled_prompt_embeds, 'text_ids': text_ids}
        
def import_model_class_from_model_name_or_path(
    pretrained_teacher_model: str, revision: str, subfolder: str = "text_encoder"
):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_teacher_model, subfolder=subfolder, revision=revision
    )
    model_class = text_encoder_config.architectures[0]
    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel

        return CLIPTextModel
    elif model_class == "T5EncoderModel":
        from transformers import T5EncoderModel

        return T5EncoderModel
    else:
        raise ValueError(f"{model_class} is not supported.")

def predict_noise(dit, noisy_latents, text_embeddings, uncond_embedding, timesteps, 
    guidance_scale=1.0, pooled_prompt_embeds=None, uncond_pooled_prompt_embeds=None
):
    CFG_GUIDANCE = guidance_scale > 1

    if CFG_GUIDANCE:
        model_input = torch.cat([noisy_latents] * 2) 
        embeddings = torch.cat([uncond_embedding, text_embeddings]) 
        timesteps = torch.cat([timesteps] * 2) 
        pooled_embeds = torch.cat([uncond_pooled_prompt_embeds, pooled_prompt_embeds])

        noise_pred = dit(model_input, timestep=timesteps, encoder_hidden_states=embeddings, pooled_projections=pooled_embeds).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond) 
    else:
        model_input = noisy_latents 
        embeddings = text_embeddings
        timesteps = timesteps
        pooled_embeds = pooled_prompt_embeds
        noise_pred = dit(model_input, timestep=timesteps, encoder_hidden_states=embeddings, pooled_projections=pooled_embeds).sample

    return noise_pred

# Copied from diffusers.pipelines.flux
def _prepare_latent_image_ids(batch_size, height, width, device, dtype):
    latent_image_ids = torch.zeros(height, width, 3)
    latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
    latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]

    latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

    latent_image_ids = latent_image_ids.reshape(
        latent_image_id_height * latent_image_id_width, latent_image_id_channels
    )

    return latent_image_ids.to(device=device, dtype=dtype)

def _pack_latents(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

    return latents

def _unpack_latents(latents, height, width, vae_scale_factor):
    batch_size, num_patches, channels = latents.shape

    # VAE applies 8x compression on images but we must also account for packing which requires
    # latent height and width to be divisible by 2.
    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)

    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

    return latents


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

    def build_model(self):
        # VAE / text encoders / Generator / shared Teacher + dual LoRA.
        self.backward_simulation = True
        self.denoising_timestep = 1000
        self.num_denoising_step = 4
        self.num_train_timesteps = 1000
        self.denoising_step_list = torch.tensor([1000.0, 904.0, 759.0, 512.0]).to('cuda')
        
        from argparse import Namespace
        args = Namespace()
        args.pretrained_teacher_model = self.config["paths"]["pretrained_model"]
        args.flux_wo_guidance_embed = self.config["paths"]["flux_wo_guidance_embed"]
        args.revision = None
        args.variant = None
        args.pretrained_vae_model_name_or_path = None
        self.weight_dtype = torch.bfloat16

        self.laion_crop_size = 1024
        print('laion crop size', self.laion_crop_size, 'all in bf16', True)
        print('shared Teacher dual LoRA full-velocity-field refiner enabled')

        # load FLUX vae
        vae_path = (
            args.pretrained_teacher_model
            if args.pretrained_vae_model_name_or_path is None
            else args.pretrained_vae_model_name_or_path
        )
        vae = AutoencoderKL.from_pretrained(
            vae_path,
            subfolder="vae" if args.pretrained_vae_model_name_or_path is None else None,
            revision=args.revision,
            torch_dtype=self.weight_dtype,
        )
        vae.enable_gradient_checkpointing()
        
        # load FLUX text encoders
        tokenizer_one = CLIPTokenizer.from_pretrained(
            args.pretrained_teacher_model,
            subfolder="tokenizer",
            revision=args.revision,
        )
        tokenizer_two = T5TokenizerFast.from_pretrained(
            args.pretrained_teacher_model,
            subfolder="tokenizer_2",
            revision=args.revision,
        )


        # Load text encoders.
        text_encoder_cls_one = import_model_class_from_model_name_or_path(
            args.pretrained_teacher_model, args.revision
        )
        text_encoder_cls_two = import_model_class_from_model_name_or_path(
            args.pretrained_teacher_model, args.revision, subfolder="text_encoder_2"
        )

        text_encoder_one = text_encoder_cls_one.from_pretrained(
            args.pretrained_teacher_model,
            subfolder="text_encoder",
            revision=args.revision,
            variant=args.variant,
        )
        text_encoder_two = text_encoder_cls_two.from_pretrained(
            args.pretrained_teacher_model,
            subfolder="text_encoder_2",
            revision=args.revision,
            variant=args.variant,
        )

        text_encoder_one.requires_grad_(False).eval().to(self.weight_dtype).cuda()
        text_encoder_two.requires_grad_(False).eval().to(self.weight_dtype).cuda()
        text_encoders = [text_encoder_one, text_encoder_two]
        tokenizers = [tokenizer_one, tokenizer_two]
        self.compute_embeddings_fn = functools.partial(
                                                    encode_prompt,
                                                    text_encoders=text_encoders,
                                                    tokenizers=tokenizers,
                                                )

        model_config = self.config.get("model", {})
        lora_config_dict = model_config.get(
            "lora", self.config.get("lora", {})
        )
        dual_config = model_config.get(
            "dual_refiner", self.config.get("dual_refiner", {})
        )
        original_dmd_config = model_config.get(
            "original_dmd", self.config.get("original_dmd", {})
        )
        memory_config = dual_config.get("memory", {})
        # Preserve the memory-profile defaults. T2D queries during the G
        # update now run without autograd; only R_real fitting needs its own
        # activation graph, in the separate refiner training phase.
        self.memory_profile = str(
            memory_config.get("profile", "balanced_90g")
        ).strip().lower()
        memory_profile_defaults = {
            # Checkpoint both trainable paths; 0904 peak memory must be measured.
            "low_memory": {
                "generator_gradient_checkpointing": True,
                "refiner_gradient_checkpointing": True,
                "backward_prefetch": "post",
            },
            # Retain checkpointing for the long-lived Generator graph, and
            # avoid recomputation during the separate R_real fitting phase.
            "balanced_90g": {
                "generator_gradient_checkpointing": True,
                "refiner_gradient_checkpointing": False,
                "backward_prefetch": "pre",
            },
            # Opt-in only after the measured peak leaves enough safety margin.
            "max_speed_90g": {
                "generator_gradient_checkpointing": False,
                "refiner_gradient_checkpointing": False,
                "backward_prefetch": "pre",
            },
        }
        if self.memory_profile not in memory_profile_defaults:
            raise ValueError(
                "dual_refiner.memory.profile must be one of "
                f"{sorted(memory_profile_defaults)}, got "
                f"{self.memory_profile!r}."
            )
        profile_defaults = memory_profile_defaults[self.memory_profile]
        self.generator_gradient_checkpointing = bool(
            memory_config.get(
                "generator_gradient_checkpointing",
                profile_defaults["generator_gradient_checkpointing"],
            )
        )
        self.refiner_gradient_checkpointing = bool(
            memory_config.get(
                "refiner_gradient_checkpointing",
                profile_defaults["refiner_gradient_checkpointing"],
            )
        )
        backward_prefetch_name = str(
            memory_config.get(
                "backward_prefetch",
                profile_defaults["backward_prefetch"],
            )
        ).strip().lower()
        backward_prefetch_options = {
            "pre": BackwardPrefetch.BACKWARD_PRE,
            "post": BackwardPrefetch.BACKWARD_POST,
            "none": None,
        }
        if backward_prefetch_name not in backward_prefetch_options:
            raise ValueError(
                "dual_refiner.memory.backward_prefetch must be pre, post, "
                f"or none; got {backward_prefetch_name!r}."
            )
        self.fsdp_backward_prefetch_name = backward_prefetch_name
        self.fsdp_backward_prefetch = backward_prefetch_options[
            backward_prefetch_name
        ]
        self.fsdp_forward_prefetch = bool(
            memory_config.get("forward_prefetch", False)
        )
        self.fsdp_limit_all_gathers = bool(
            memory_config.get("limit_all_gathers", True)
        )

        self.endpoint_recompute_checks = int(
            memory_config.get("endpoint_recompute_checks", 2)
        )
        self.endpoint_recompute_atol = float(
            memory_config.get("endpoint_recompute_atol", 2.0e-3)
        )
        lora_rank = int(lora_config_dict.get("rank", 64))
        lora_targets = lora_config_dict.get(
            "target_modules",
            [
                "to_k", "to_q", "to_v", "to_out.0",
                "proj_in", "proj_out", "ff.net.0.proj", "ff.net.2",
                "context_embedder", "x_embedder",
                # "linear", "linear_1", "linear_2", 
                "proj_mlp",
                "add_k_proj", "add_q_proj", "add_v_proj", "to_add_out",
                "ff_context.net.0.proj", "ff_context.net.2",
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

        # The stripped no-guidance backbone is physically shared by two named
        # LoRA adapters: the few-step Generator and its online fake-field
        # estimator R_gen. No IDA or EMA adapter is created.
        print('self.local_rank: ', self.local_rank)
        self.generator_model_source = str(args.flux_wo_guidance_embed)
        transformer = FluxTransformer2DModel.from_pretrained(
            self.generator_model_source,
            subfolder="transformer",
            revision=args.revision,
            variant=args.variant,
        ).to(self.weight_dtype)
        if bool(getattr(transformer.config, "guidance_embeds", False)):
            raise RuntimeError(
                "flux_wo_guidance_embed must have guidance_embeds=False so "
                "Generator and F_gen can both run with guidance=None."
            )
        if self.generator_gradient_checkpointing:
            transformer.enable_gradient_checkpointing()
        transformer.requires_grad_(False)
        self.generator_adapter_name = "default"
        self.gen_refiner_adapter_name = "gen_refiner"
        transformer = get_peft_model(
            transformer,
            copy.deepcopy(self.refiner_lora_config),
            adapter_name=self.generator_adapter_name,
        )
        transformer.add_adapter(
            self.gen_refiner_adapter_name,
            copy.deepcopy(self.refiner_lora_config),
        )
        transformer.set_adapter(self.generator_adapter_name)
        transformer = transformer.cuda()
        transformer.train()
        self.generator_peft = transformer
        nonzero_generator_dropout = [
            (name, float(module.p))
            for name, module in transformer.named_modules()
            if isinstance(module, nn.Dropout) and float(module.p) != 0.0
        ]
        if nonzero_generator_dropout:
            raise ValueError(
                "The low-memory endpoint recompute requires deterministic "
                "Generator forwards, but non-zero dropout was found: "
                f"{nonzero_generator_dropout[:8]}"
            )
        self.generator_lora_params = {
            name: parameter
            for name, parameter in transformer.named_parameters()
            if "lora_" in name and f".{self.generator_adapter_name}." in name
        }
        self.lora_gen_params = {
            name: parameter
            for name, parameter in transformer.named_parameters()
            if "lora_" in name and f".{self.gen_refiner_adapter_name}." in name
        }
        if not self.generator_lora_params:
            raise RuntimeError("The FLUX Generator has no trainable LoRA parameters.")
        if not self.lora_gen_params:
            raise RuntimeError("The shared no-guidance backbone has no F_gen LoRA.")

        generator_index = self._canonical_parameter_index(
            self.generator_lora_params, "Generator LoRA initialization"
        )
        gen_refiner_index = self._canonical_parameter_index(
            self.lora_gen_params, "F_gen LoRA initialization"
        )
        if set(generator_index) != set(gen_refiner_index):
            raise RuntimeError(
                "Generator/R_gen adapters do not have identical LoRA layouts."
            )
        # Original SenseFlow initializes Generator and fake model from the
        # same weights. Reproduce that condition exactly for the two adapters.
        with torch.no_grad():
            for canonical, (_, generator_parameter) in generator_index.items():
                _, gen_parameter = gen_refiner_index[canonical]
                gen_parameter.copy_(generator_parameter)

        transformer.set_adapter(self.generator_adapter_name)
        for name, parameter in transformer.named_parameters():
            if "lora_" not in name:
                parameter.requires_grad_(False)
            else:
                parameter.requires_grad_(
                    f".{self.generator_adapter_name}." in name
                )
        all_no_guidance_lora_params = {
            **self.generator_lora_params,
            **self.lora_gen_params,
        }
        generator_ignored_modules = _collect_fsdp_ignored_lora_modules(
            transformer, all_no_guidance_lora_params
        )
        generator_auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy, min_num_params=1_000_000
        )
        self.model = FSDP(
            transformer,
            device_id=self.local_rank,
            sharding_strategy=torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=generator_auto_wrap_policy,
            use_orig_params=True,
            ignored_modules=generator_ignored_modules,
            backward_prefetch=self.fsdp_backward_prefetch,
            forward_prefetch=self.fsdp_forward_prefetch,
            limit_all_gathers=self.fsdp_limit_all_gathers,
        )
        self.generator_lora_fsdp_ignored_modules = generator_ignored_modules
        self._active_generator_adapter = self.generator_adapter_name
        self._generator_lora_first_backward_validated = False
        self._gen_refiner_lora_first_backward_validated = False
        self._validate_replicated_lora(
            self.model, self.generator_lora_params, "Generator LoRA"
        )
        self._validate_replicated_lora(
            self.model,
            self.lora_gen_params,
            "F_gen LoRA",
            check_trainable=False,
        )

        # F_real alone uses the frozen guidance-aware FLUX.1-dev backbone. Its
        # optimizer-owned FP32 LoRA is copied into one staging adapter on
        # demand; the Teacher is obtained by disabling that adapter.

        teacher_transformer = FluxTransformer2DModel.from_pretrained(
            args.pretrained_teacher_model,
            subfolder="transformer",
            revision=args.revision,
            variant=args.variant,
        ).to(self.weight_dtype)
        if not bool(getattr(teacher_transformer.config, "guidance_embeds", False)):
            raise RuntimeError(
                "pretrained_teacher_model must be guidance-aware FLUX.1-dev "
                "with guidance_embeds=True."
            )
        if self.refiner_gradient_checkpointing:
            teacher_transformer.enable_gradient_checkpointing()
        teacher_transformer.requires_grad_(False)
        refiner = get_peft_model(
            teacher_transformer, copy.deepcopy(self.refiner_lora_config)
        )
        for name, parameter in refiner.named_parameters():
            parameter.requires_grad_("lora_" in name)
        refiner = refiner.cuda()
        # Diffusers executes checkpointed Transformer blocks only in training
        # mode. All stochastic Dropout is rejected below, so train() changes
        # neither the frozen Teacher nor the LoRA function while allowing the
        # R_real input/parameter-gradient paths to checkpoint activations.
        if self.refiner_gradient_checkpointing:
            refiner.train()
        else:
            refiner.eval()
        self.refiner_peft = refiner
        self.refiner_staging_params = {
            name: parameter
            for name, parameter in refiner.named_parameters()
            if "lora_" in name
        }
        if not self.refiner_staging_params:
            raise RuntimeError("The shared FLUX Teacher has no staging LoRA parameters.")
        self.refiner_staging_by_canonical = self._canonical_parameter_index(
            self.refiner_staging_params, "Refiner staging LoRA"
        )

        self.lora_real_params = DotSafeParameterDict()
        for name, parameter in self.refiner_staging_params.items():
            initial = parameter.detach().float().clone()
            self.lora_real_params[name] = nn.Parameter(initial.clone())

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

        refiner_auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy, min_num_params=1_000_000
        )
        refiner_ignored_modules = _collect_fsdp_ignored_lora_modules(
            refiner, self.refiner_staging_params
        )
        self.refiner_model = FSDP(
            refiner,
            device_id=self.local_rank,
            sharding_strategy=torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=refiner_auto_wrap_policy,
            use_orig_params=True,
            ignored_modules=refiner_ignored_modules,
            backward_prefetch=self.fsdp_backward_prefetch,
            forward_prefetch=self.fsdp_forward_prefetch,
            limit_all_gathers=self.fsdp_limit_all_gathers,
        )
        self.refiner_lora_fsdp_ignored_modules = refiner_ignored_modules
        self._refiner_lora_first_backward_validated = False
        self._current_adapter = None
        self._validate_replicated_lora(
            self.refiner_model,
            self.refiner_staging_params,
            "Refiner staging",
        )

        try:
            __import__("xformers")
            vae.enable_xformers_memory_efficient_attention()
            print('** enable xformer')
        except:
            pass

        self.vae = vae
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False
        self.vae.cuda()

        self.scaling_factor = self.vae.config.scaling_factor
        self.vae_scale_factor = 2 ** (
            len(self.vae.config.block_out_channels) - 1
        )

        # noise scheduler
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            args.pretrained_teacher_model, subfolder="scheduler"
        )

        train_config = self.config["train"]
        self.GD = int(train_config.get("generator_update_interval", 5))
        self.refiner_accumulation_steps = int(
            dual_config.get("gradient_accumulation_steps", 2)
        )
        # Generator now accumulates gradients across several compute windows
        # before a single optimizer step, mirroring the refiner branches. An
        # actual Generator update therefore happens every GD * K iterations.
        self.generator_accumulation_steps = int(
            dual_config.get("generator_accumulation_steps", 2)
        )
        self.num_total_iters = int(
            dual_config.get(
                "num_total_iters", train_config.get("iter_num", 24000)
            )
        )

        self.refiner_train_weight = float(dual_config.get("train_weight", 1.0))
        self.dmd_weight = float(dual_config.get("dmd_weight", 1.0))
        self.isg_weight = float(
            dual_config.get(
                "isg_weight", dual_config.get("rc_isg_weight", 1.0)
            )
        )
        self.dmd_normalizer_eps = float(
            dual_config.get("dmd_normalizer_eps", 1.0e-5)
        )
        # SenseFlow DMD/ISG query the FLUX.1-dev Teacher with its native
        # embedded guidance. One value is sampled on rank 0 per objective and
        # broadcast. R_real is a separate fixed-guidance endpoint field.
        self.guidance_min = float(dual_config.get("guidance_min", 1.0))
        self.guidance_max = float(dual_config.get("guidance_max", 8.0))
        endpoint_config = dual_config.get("endpoint_refiner", {})
        self.endpoint_refiner_guidance = float(
            endpoint_config.get("guidance", 3.5)
        )
        self.endpoint_probe_timestep = float(
            endpoint_config.get("projection_timestep", 300.0)
        )
        self.endpoint_probe_sigma = self.endpoint_probe_timestep / 1000.0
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
            endpoint_config.get("fp32_difference", True)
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
            for value in generator_swd_config.get("patch_weights", (1.0, 0.3))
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
        # Baseline SenseFlow anchors the fake field to the Generator after each
        # Generator update. On FLUX both live as named LoRA adapters on the
        # same shared no-guidance backbone, so IDA mixes only canonical-matched
        # LoRA leaves and never touches the frozen backbone. Disabled by
        # default to preserve the original 0904 behaviour.
        ida_config = dual_config.get("ida", original_dmd_config.get("ida", {}))
        self.ida_enabled = bool(
            ida_config.get(
                "enabled", original_dmd_config.get("use_ida", True)
            )
        )
        self.ida_w = float(ida_config.get("decay", 0.98))
        self.ida_scope = str(ida_config.get("scope", "matched_lora"))
        self.ida_chunk_numel = int(ida_config.get("chunk_numel", 1_048_576))
        # F_gen is a bf16 forward parameter on the shared backbone, so a plain
        # bf16 round-trip silently drops small IDA steps and never accumulates
        # them. Keep the fp32 residual compensation on by default; it costs one
        # fp32 buffer per matched LoRA tensor (LoRA-only, so negligible).
        self.ida_residual_compensation = bool(
            ida_config.get("residual_compensation", True)
        )
        if (
            self.GD <= 0
            or self.refiner_accumulation_steps <= 0
            or self.generator_accumulation_steps <= 0
        ):
            raise ValueError("Generator/refiner update intervals must be positive.")
        if self.save_interval % self.refiner_accumulation_steps != 0:
            raise ValueError(
                "train.save_interval must be divisible by "
                "dual_refiner.gradient_accumulation_steps."
            )
        generator_update_period = self.GD * self.generator_accumulation_steps
        if self.save_interval % generator_update_period != 0:
            raise ValueError(
                "train.save_interval must be divisible by "
                "generator_update_interval * "
                "dual_refiner.generator_accumulation_steps so that "
                "checkpoints land on completed Generator updates."
            )
        if self.num_total_iters % generator_update_period != 0:
            raise ValueError(
                "train.iter_num must be divisible by "
                "generator_update_interval * "
                "dual_refiner.generator_accumulation_steps."
            )
        if self.num_total_iters % self.refiner_accumulation_steps != 0:
            raise ValueError(
                "train.iter_num must be divisible by "
                "dual_refiner.gradient_accumulation_steps."
            )
        if not 0.0 <= self.guidance_min <= self.guidance_max:
            raise ValueError("FLUX guidance range must satisfy 0 <= min <= max.")
        if self.endpoint_refiner_guidance < 0.0:
            raise ValueError("endpoint_refiner.guidance must be non-negative.")
        if not 0.0 < self.endpoint_probe_sigma < 1.0:
            raise ValueError(
                "endpoint_refiner.projection_timestep must lie inside (0, 1000)."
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
            raise ValueError("Endpoint anchor probabilities must sum to <= 1.")
        if self.endpoint_generator_warmup_updates < 0:
            raise ValueError("Endpoint Generator warmup must be >= 0.")
        if self.endpoint_energy_eps <= 0.0:
            raise ValueError("Endpoint energy epsilon must be positive.")
        if self.endpoint_recompute_checks < 0:
            raise ValueError("memory.endpoint_recompute_checks must be >= 0.")
        if self.endpoint_recompute_atol < 0.0:
            raise ValueError("memory.endpoint_recompute_atol must be >= 0.")
        if any(value < 0.0 for value in (
            self.dmd_weight,
            self.isg_weight,
            self.generator_swd_weight,
            self.refiner_train_weight,
        )):
            raise ValueError("Generator loss weights must be non-negative.")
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
        if any(value < 0.0 for value in (
            self.generator_swd_low_weight,
            self.generator_swd_mid_weight,
            self.generator_swd_high_weight,
        )):
            raise ValueError("generator_swd frequency weights must be non-negative.")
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
            raise ValueError("dual_refiner.dmd_normalizer_eps must be positive.")
        if not 0.0 <= self.ida_w <= 1.0:
            raise ValueError("dual_refiner.ida.decay must be inside [0, 1].")
        if self.ida_scope != "matched_lora":
            raise ValueError(
                "This LoRA trainer only supports IDA scope 'matched_lora'."
            )
        if self.ida_chunk_numel <= 0:
            raise ValueError("dual_refiner.ida.chunk_numel must be positive.")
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
        self.refiner_checkpoint_spec = {
            "teacher_model": str(args.pretrained_teacher_model),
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
            "flow_timestep_sampling": "full_schedule_logit_normal",
            "training_cadence": {
                "num_total_iters": self.num_total_iters,
                "generator_update_interval": self.GD,
                "refiner_accumulation_steps": self.refiner_accumulation_steps,
                "generator_accumulation_steps": self.generator_accumulation_steps,
                "generator_max_grad_norm": self.max_grad_norm,
                "seed": int(train_config["seed"]),
                "world_size": int(self.world_size),
            },
            "generator_loss_weights": {
                "dr_dmd": self.dmd_weight,
                "isg": self.isg_weight,
                "generator_z0_swd": self.generator_swd_weight,
            },
            "refiner_loss_weights": {
                "r_gen_velocity": self.refiner_train_weight,
            },
            "generator_parameterization": (
                "no_guidance_shared_backbone_named_generator_and_f_gen_loras"
            ),
            "dual_field_training": {
                "prediction_type": "flow_velocity=epsilon-z0",
                "gen_target": "online_complete_generator_distribution_velocity",
                "gen_loss": "sd3_weighted_velocity_mse",
                "gen_guidance": None,
                "r_real": {},  # Filled by _set_t2d_checkpoint_spec below.
                "ema": False,
            },
            "dual_field_dmd": {
                "fake_model": False,
                "generator_model": self.generator_model_source,
                "fake_field": "online_r_gen_complete_velocity",
                "target_field": "frozen_flux_dev_teacher_velocity",
                "bridge": "pred_r_gen_z0-pred_teacher_z0",
                "normalizer": "mean_abs(z0_generator-pred_teacher_z0)",
                "normalizer_eps": self.dmd_normalizer_eps,
                "gen_guidance": None,
                "teacher_guidance_distribution": [
                    self.guidance_min,
                    self.guidance_max,
                ],
                "real_lora_route": None,
            },
            "ida": {
                "enabled": self.ida_enabled,
                "decay": self.ida_w,
                "scope": self.ida_scope,
                "timing": (
                    "after_successful_generator_step_and_closed_f_gen_window"
                ),
                "chunk_numel": self.ida_chunk_numel,
                "residual_compensation": self.ida_residual_compensation,
                "f_gen_storage_dtype": str(self.weight_dtype),
            },
            "isg": {
                "reference_first_segment": "frozen_flux_dev_teacher",
                "second_segment": "no_guidance_generator",
                "teacher_guidance_distribution": [
                    self.guidance_min,
                    self.guidance_max,
                ],
                "real_lora_route": None,
            },
            "gan": {"enabled": False},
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

        self._init_t2d_flow(dual_config.get("t2d_flow", {}))
        self._set_t2d_checkpoint_spec()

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
        self.current_iter = 0
        self.ida_updates = 0
        self.last_ida_iter = 0
        self.last_ida_residual_ratio = 0.0
        self.last_ida_changed_ratio = 0.0
        self._ida_residuals = {}
        self._ida_parameter_pairs = (
            self._prepare_ida_parameter_pairs()
            if self.ida_enabled and self.ida_w < 1.0
            else []
        )
        if self.rank == 0:
            print(
                f"FLUX 0904 IDA={self.ida_enabled}, decay={self.ida_w}, "
                f"residual_compensation={self.ida_residual_compensation}; "
                "no Refiner EMA."
            )
        if self.rank == 0:
            print(
                "FLUX 0904: online no-guidance R_gen fake field, frozen-Teacher "
                "DMD/ISG, fixed-guidance R_real T2D flow, and "
                "generated/real z0 FD-SWD. GAN/IDA/Refiner-EMA are disabled; "
                f"R_real guidance={self.endpoint_refiner_guidance:.2f}. "
                f"T2D model t={self.t2d_flow_min_timestep}.."
                f"{self.t2d_flow_max_timestep}, source_only="
                f"{self.t2d_flow_source_only}, weight={self.t2d_flow_weight:.4f}. "
                "T2D no-grad field queries; memory profile="
                f"{self.memory_profile}, checkpointing(G/R_real)="
                f"{self.generator_gradient_checkpointing}/"
                f"{self.refiner_gradient_checkpointing}, FSDP backward "
                f"prefetch={self.fsdp_backward_prefetch_name}."
            )
        self._broadcast_refiner_parameters()
        self._set_generator_adapter(self.generator_adapter_name)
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
        stale_gen_refiner_parameters = [
            name
            for name, parameter in self.lora_gen_params.items()
            if id(parameter) not in model_parameter_ids
        ]
        if stale_gen_refiner_parameters:
            raise RuntimeError(
                "F_gen optimizer would own stale named-adapter tensors: "
                f"{stale_gen_refiner_parameters[:8]}"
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
    def encode_first_stage_model(self, data):
        images = data.cuda()
        output = self.vae.encode(images).latent_dist.sample()
        output = (output - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return output.to(self.weight_dtype)
    
    

    @torch.no_grad()
    def sample_backward(self, noisy_image, denoising_cond_dict):
        self._set_generator_adapter(self.generator_adapter_name)
        batch_size = noisy_image.shape[0]
        device = noisy_image.device

        # we choose a random step and share it across all gpu
        selected_step = torch.empty(1, device=device, dtype=torch.long)
        if self.rank == 0:
            selected_step.random_(0, self.num_denoising_step)
        dist.broadcast(selected_step, src=0)

        generated_image = noisy_image

        vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        latent_image_ids = _prepare_latent_image_ids(
            noisy_image.shape[0],
            noisy_image.shape[2] // 2,
            noisy_image.shape[3] // 2,
            'cuda',
            self.weight_dtype,
        )
        text_ids = denoising_cond_dict["text_ids"]
        if text_ids.ndim == 3:
            # Positional IDs are shared across the batch. Newer diffusers
            # requires [sequence, 3] instead of [batch, sequence, 3].
            text_ids = text_ids[0]
        if text_ids.ndim != 2:
            raise ValueError(
                "FLUX txt_ids must have shape [sequence, 3] or "
                f"[batch, sequence, 3], got {tuple(text_ids.shape)}."
            )

        for constant in self.denoising_step_list[:selected_step]:
            # current_sigmas = self.sigmas[constant]
            current_timesteps = constant
            current_sigmas = (current_timesteps / 1000.0).to(torch.bfloat16)
            cur_noise = torch.randn_like(
                generated_image.unsqueeze(dim=0).repeat(self.world_size, 1, 1, 1, 1)
            )[self.rank].cuda()

            # noisy_image = current_sigmas * torch.randn_like(generated_image) + (1.0 - current_sigmas) * generated_image
            noisy_image = current_sigmas * cur_noise + (1.0 - current_sigmas) * generated_image

            packed_noisy_model_input = _pack_latents(
                noisy_image,
                batch_size=noisy_image.shape[0],
                num_channels_latents=noisy_image.shape[1],
                height=noisy_image.shape[2],
                width=noisy_image.shape[3],
            )
            current_timesteps = torch.ones(batch_size, device=device, dtype=torch.long) * current_sigmas * self.noise_scheduler.config.num_train_timesteps

            model_pred = self.model(
                hidden_states=packed_noisy_model_input.to(self.weight_dtype),
                timestep=current_timesteps/1000.0,
                pooled_projections=denoising_cond_dict['pooled_prompt_embeds'].to(self.weight_dtype),
                encoder_hidden_states=denoising_cond_dict['prompt_embeds'].to(self.weight_dtype),
                txt_ids=text_ids.to(self.weight_dtype),
                img_ids=latent_image_ids.to(self.weight_dtype),
                return_dict=False,
            )[0]

            model_pred = _unpack_latents(
                model_pred,
                height=noisy_image.shape[2] * vae_scale_factor,
                width=noisy_image.shape[3] * vae_scale_factor,
                vae_scale_factor=vae_scale_factor,
            )

            generated_image = (noisy_image - current_sigmas * model_pred).to(noisy_image.dtype)

        return_timesteps = self.denoising_step_list[selected_step] * torch.ones(batch_size, device=device, dtype=torch.long)
        return generated_image, return_timesteps, selected_step

    @torch.no_grad()
    def prepare_denoising_data(self, denoising_dict, real_train_dict, noise):
        # One shared anchor keeps ISG control flow and FSDP forward counts
        # identical across the local batch and all distributed ranks.
        indices = torch.empty(1, device=noise.device, dtype=torch.long)
        if self.rank == 0:
            indices.random_(0, self.num_denoising_step)
        dist.broadcast(indices, src=0)
        timesteps = self.denoising_step_list.to(noise.device)[indices].expand(
            noise.shape[0]
        )
        denoising_cond_dict = self.compute_embeddings_fn(denoising_dict['caption'] * noise.shape[0])

        if real_train_dict is not None:
            real_cond_dict = self.compute_embeddings_fn(real_train_dict['caption'] * noise.shape[0])
            real_train_dict['text_embedding'] = real_cond_dict['prompt_embeds']
            real_train_dict['pooled_prompt_embeds'] = real_cond_dict['pooled_prompt_embeds']
            real_train_dict['text_ids'] = real_cond_dict['text_ids']

        if self.backward_simulation:
            cur_noise = torch.randn_like(
                noise.unsqueeze(dim=0).repeat(self.world_size, 1, 1, 1, 1)
            )[self.rank].cuda()
            clean_images, timesteps, indices = self.sample_backward(cur_noise, denoising_cond_dict)

        else:
            clean_images = denoising_dict['image'].to(noise.device)
        # print('cur_sigmas: ', cur_sigmas)
        cur_sigmas = (timesteps / 1000.0).to(torch.bfloat16).view(
            -1, 1, 1, 1
        )

        noisy_image = cur_sigmas * noise + (1.0 - cur_sigmas) * clean_images

        return timesteps, cur_sigmas, denoising_cond_dict, real_train_dict, noisy_image, clean_images, indices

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

    def _set_generator_adapter(self, adapter_name):
        """Activate one named LoRA on the shared no-guidance backbone."""
        valid = {
            self.generator_adapter_name: self.generator_lora_params,
            self.gen_refiner_adapter_name: self.lora_gen_params,
        }
        if adapter_name not in valid:
            raise ValueError(f"Unknown no-guidance adapter: {adapter_name!r}")
        self.generator_peft.set_adapter(adapter_name)
        active_ids = {id(parameter) for parameter in valid[adapter_name].values()}
        for name, parameter in self.generator_peft.named_parameters():
            if "lora_" in name:
                parameter.requires_grad_(id(parameter) in active_ids)
        self._active_generator_adapter = adapter_name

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

    def _prepare_ida_parameter_pairs(self):
        """Validate matched Generator/F_gen LoRA tensors for parameter IDA.

        On FLUX the Generator and F_gen are two named PEFT adapters on the same
        frozen no-guidance backbone. Their parameter names differ only in the
        adapter slot, which ``_canonicalize_lora_key`` strips, so each adapter
        yields its own conflict-free canonical index and the two are paired by
        canonical key. IDA never touches the shared frozen backbone.
        """
        errors = []
        pairs = []
        generator_index = self._canonical_parameter_index(
            self.generator_lora_params, "Generator IDA LoRA"
        )
        gen_field_index = self._canonical_parameter_index(
            self.lora_gen_params, "F_gen IDA LoRA"
        )
        if set(generator_index) != set(gen_field_index):
            errors.append(
                "Generator/F_gen canonical LoRA keys differ: "
                f"missing_f_gen={sorted(set(generator_index)-set(gen_field_index))[:8]}, "
                f"extra_f_gen={sorted(set(gen_field_index)-set(generator_index))[:8]}"
            )
        # Both adapters live on self.model, so one live-id set covers them.
        live_ids = {id(parameter) for parameter in self.model.parameters()}
        for canonical in sorted(set(generator_index) & set(gen_field_index)):
            _, generator_parameter = generator_index[canonical]
            _, gen_field_parameter = gen_field_index[canonical]
            if generator_parameter is gen_field_parameter:
                errors.append(
                    f"{canonical}: Generator and F_gen alias one Parameter"
                )
                continue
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
            if id(generator_parameter) not in live_ids:
                errors.append(f"{canonical}: Generator contains a stale Parameter")
                continue
            if id(gen_field_parameter) not in live_ids:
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
                f"IDA validated {len(pairs)} matched FLUX LoRA pairs "
                f"({local_numel:,} rank-local elements)."
            )
        return pairs

    @torch.no_grad()
    def _apply_ida_to_gen_field(self, current_iter):
        """Apply F_gen <- w*F_gen + (1-w)*Generator after a G update.

        FLUX keeps F_gen in ``weight_dtype`` (bf16) because both adapters are
        forward parameters on the shared no-guidance backbone. A bf16 mantissa
        holds ~8 bits, so a plain round-trip silently discards any IDA step
        whose relative size falls below about half a ULP: with w=0.98 that
        means elements whose Generator/F_gen gap is under roughly 10 percent of
        their own magnitude never move, and because every step re-quantizes
        from the same stored value the lost part never accumulates either
        (classic low-precision stagnation).

        An fp32 residual buffer fixes this: the exact fp32 target is formed
        each time, the representable part is written back, and the truncated
        remainder is carried into the next IDA call. Steps below the bf16
        resolution therefore accumulate until they become representable, so the
        long-run trajectory matches full-precision IDA. ``residual_ratio``
        reports how much of the requested motion is still pending, and
        ``changed_ratio`` reports the fraction of elements that actually moved.
        """
        if not self.ida_enabled or self.ida_w >= 1.0:
            return False
        if self.refiner_gen_microbatches != 0:
            raise RuntimeError(
                "IDA cannot mutate F_gen while it has accumulated gradients."
            )
        if not self._ida_parameter_pairs:
            self._ida_parameter_pairs = self._prepare_ida_parameter_pairs()
        requested_squared = torch.zeros((), device="cuda", dtype=torch.float64)
        residual_squared = torch.zeros((), device="cuda", dtype=torch.float64)
        changed_count = torch.zeros((), device="cuda", dtype=torch.float64)
        total_count = 0
        for canonical, generator_parameter, gen_field_parameter in (
            self._ida_parameter_pairs
        ):
            generator_flat = generator_parameter.detach().reshape(-1)
            gen_field_flat = gen_field_parameter.reshape(-1)
            lossless = gen_field_flat.dtype == torch.float32
            residual_flat = None
            if not lossless and self.ida_residual_compensation:
                residual = self._ida_residuals.get(canonical)
                if residual is None or residual.shape != gen_field_parameter.shape:
                    residual = torch.zeros_like(
                        gen_field_parameter, dtype=torch.float32
                    )
                    self._ida_residuals[canonical] = residual
                residual_flat = residual.reshape(-1)
            total_count += gen_field_flat.numel()
            for start in range(
                0, gen_field_flat.numel(), self.ida_chunk_numel
            ):
                end = min(
                    start + self.ida_chunk_numel, gen_field_flat.numel()
                )
                generator_chunk = generator_flat[start:end]
                gen_field_chunk = gen_field_flat[start:end]
                if lossless:
                    gen_field_chunk.mul_(self.ida_w).add_(
                        generator_chunk, alpha=1.0 - self.ida_w
                    )
                    continue
                current = gen_field_chunk.float()
                # Exact fp32 target, plus whatever the previous calls could not
                # represent in bf16.
                target = current.mul(self.ida_w).add_(
                    generator_chunk.float(), alpha=1.0 - self.ida_w
                )
                requested_squared.add_(
                    (target - current).double().square().sum()
                )
                if residual_flat is not None:
                    residual_chunk = residual_flat[start:end]
                    target = target.add_(residual_chunk)
                written = target.to(gen_field_chunk.dtype)
                changed_count.add_(
                    (written != gen_field_chunk).double().sum()
                )
                gen_field_chunk.copy_(written)
                if residual_flat is not None:
                    # Carry the truncated remainder into the next IDA call.
                    residual_chunk.copy_(target - written.float())
                    residual_squared.add_(
                        residual_chunk.double().square().sum()
                    )
        self.ida_updates += 1
        self.last_ida_iter = int(current_iter)
        denominator = requested_squared.clamp_min(1.0e-30)
        self.last_ida_residual_ratio = float(
            (residual_squared / denominator).sqrt().item()
        )
        self.last_ida_changed_ratio = float(
            (changed_count / max(total_count, 1)).item()
        )
        return True

    @torch.no_grad()
    def _generator_f_gen_parameter_gap(self):
        """Return the same-backbone Generator/F_gen LoRA distance."""
        generator_index = self._canonical_parameter_index(
            self.generator_lora_params, "Generator diagnostic LoRA"
        )
        gen_index = self._canonical_parameter_index(
            self.lora_gen_params, "F_gen diagnostic LoRA"
        )
        if set(generator_index) != set(gen_index):
            raise RuntimeError(
                "Generator/F_gen canonical LoRA key mismatch in diagnostics."
            )
        if not gen_index:
            zero = torch.zeros((), device="cuda", dtype=torch.float32)
            return zero, zero

        first_parameter = next(iter(gen_index.values()))[1]
        total_squared = torch.zeros(
            (), device=first_parameter.device, dtype=torch.float64
        )
        maximum = torch.zeros(
            (), device=first_parameter.device, dtype=torch.float32
        )
        total_numel = 0
        for canonical in sorted(gen_index):
            _, generator_parameter = generator_index[canonical]
            _, gen_parameter = gen_index[canonical]
            difference = (
                gen_parameter.detach().float()
                - generator_parameter.detach().float()
            )
            total_squared.add_(difference.double().square().sum())
            maximum = torch.maximum(maximum, difference.abs().max())
            total_numel += difference.numel()
        rms = torch.sqrt(total_squared / float(total_numel)).float()
        return rms, maximum

    def switch_lora(self, adapter_name):
        """Copy the optimizer-owned F_real LoRA into the Teacher staging model."""
        if adapter_name != "real":
            raise ValueError("Teacher staging owns only the online R_real LoRA.")
        parameter_set = self.lora_real_params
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

    def _endpoint_guidance_tensor(self, batch_size, device):
        return torch.full(
            (batch_size,),
            self.endpoint_refiner_guidance,
            device=device,
            dtype=torch.float32,
        )

    def _sample_teacher_guidance(self, batch_size, device):
        """Sample one FLUX internal guidance value on rank 0 and broadcast it."""
        value = torch.empty((), device=device, dtype=torch.float32)
        if self.rank == 0:
            value.uniform_(self.guidance_min, self.guidance_max)
        dist.broadcast(value, src=0)
        return value.expand(batch_size), value

    def _run_flux_model(
        self, model, latents, timesteps, cond, guidance=None,
    ):
        batch_size, channels, height, width = latents.shape
        packed = _pack_latents(
            latents,
            batch_size=batch_size,
            num_channels_latents=channels,
            height=height,
            width=width,
        )
        image_ids = _prepare_latent_image_ids(
            batch_size,
            height // 2,
            width // 2,
            latents.device,
            self.weight_dtype,
        )
        text_ids = cond["text_ids"]
        if text_ids.ndim == 3:
            # FLUX text IDs are positional IDs shared by the whole batch;
            # diffusers now requires [sequence, 3], not [batch, sequence, 3].
            text_ids = text_ids[0]
        if text_ids.ndim != 2:
            raise ValueError(
                "FLUX txt_ids must have shape [sequence, 3] or "
                f"[batch, sequence, 3], got {tuple(text_ids.shape)}."
            )
        model_kwargs = dict(
            hidden_states=packed.to(self.weight_dtype),
            timestep=(timesteps.float() / 1000.0).to(self.weight_dtype),
            pooled_projections=cond["pooled_prompt_embeds"].to(self.weight_dtype),
            encoder_hidden_states=cond["prompt_embeds"].to(self.weight_dtype),
            txt_ids=text_ids.to(self.weight_dtype),
            img_ids=image_ids.to(self.weight_dtype),
            return_dict=False,
        )
        if guidance is not None:
            if not torch.is_tensor(guidance):
                guidance = torch.full(
                    (batch_size,),
                    float(guidance),
                    device=latents.device,
                )
            model_kwargs["guidance"] = guidance.to(
                device=latents.device, dtype=self.weight_dtype
            )
        prediction = model(**model_kwargs)[0]
        return _unpack_latents(
            prediction,
            height=height * self.vae_scale_factor,
            width=width * self.vae_scale_factor,
            vae_scale_factor=self.vae_scale_factor,
        )

    @torch.no_grad()
    def _teacher_velocity(self, latents, timesteps, cond, guidance):
        with self.refiner_peft.disable_adapter():
            return self._run_flux_model(
                self.refiner_model, latents, timesteps, cond, guidance
            )

    def _refiner_velocity(
        self, adapter_name, latents, timesteps, cond, guidance,
    ):
        if adapter_name == "gen":
            if guidance is not None:
                raise ValueError("F_gen shares the no-guidance Generator backbone.")
            self._set_generator_adapter(self.gen_refiner_adapter_name)
            return self._run_flux_model(
                self.model, latents, timesteps, cond, guidance=None
            )
        if adapter_name == "real":
            self.switch_lora("real")
            return self._run_flux_model(
                self.refiner_model, latents, timesteps, cond, guidance
            )
        raise ValueError(f"Unknown field branch: {adapter_name!r}")

    def _generator_velocity(self, latents, timesteps, cond):
        self._set_generator_adapter(self.generator_adapter_name)
        return self._run_flux_model(
            self.model, latents, timesteps, cond, guidance=None
        )

    @staticmethod
    def _z0_from_velocity(noisy_latents, sigmas, velocity):
        return noisy_latents.float() - sigmas.float() * velocity.float()

    def _sample_flow_coordinates(self, reference_latents):
        """Sample the full FLUX training schedule with logit-normal density."""
        batch_size = reference_latents.shape[0]
        density = compute_density_for_timestep_sampling(
            weighting_scheme="logit_normal",
            batch_size=batch_size,
            logit_mean=0.0,
            logit_std=1.0,
            mode_scale=1.29,
        )
        timestep_count = int(self.noise_scheduler.config.num_train_timesteps)
        indices = (density * timestep_count).long().clamp(
            min=0, max=timestep_count - 1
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

    def _compute_refiner_velocity_field_loss(
        self,
        clean_latents,
        noisy_latents,
        noise,
        timesteps,
        sigmas,
        cond,
        branch,
        guidance=None,
    ):
        """Train online R_gen or the separate R_real endpoint correction."""
        if branch == "real":
            del noisy_latents, noise, timesteps, sigmas, guidance
            return self._compute_t2d_refiner_loss(clean_latents, cond)
        if branch != "gen":
            raise ValueError(f"Unknown field branch: {branch!r}")
        branch_velocity = self._refiner_velocity(
            "gen", noisy_latents, timesteps, cond, guidance=None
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

    def _endpoint_precision_context(self):
        if not self.endpoint_refiner_fp32:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", enabled=False)


    T2D_GUIDANCE_SEMANTICS = "FLUX_internal_embedding_matched_base_guidance"
    T2D_COORDINATES = "FLUX_model_timestep; sigma=t/1000"

    def _t2d_guidance_tensor(self, batch_size, device):
        # Matched-guidance decoupled reference (default base_guidance=1.0):
        # source reconstruction, bridge base, R_real, and student injection all
        # share w_0 = base_guidance so g_w == 0 identically.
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
        s_sig = (
            torch.arange(
                self.t2d_flow_min_timestep,
                self.t2d_flow_max_timestep + 1,
                device=query_sigmas.device,
                dtype=torch.float32,
            )
            / float(self.num_train_timesteps)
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
        timesteps = torch.randint(
            self.t2d_flow_min_timestep, self.t2d_flow_max_timestep + 1,
            (reference_latents.shape[0],), device=reference_latents.device,
            dtype=torch.long,
        ).float()
        sigmas = timesteps / float(self.num_train_timesteps)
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
                t2d_config.get("max_weighted_dmd_ratio", 0.12),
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
                anchor_sigs = (
                    self.denoising_step_list.to(
                        device=generated_image.device, dtype=torch.float32
                    )
                    / float(self.num_train_timesteps)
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

    def compute_dual_field_distribution_matching_loss(self, latents, cond):
        """Original SenseFlow DMD: online R_gen versus frozen FLUX.1-dev."""
        original_latents = latents
        batch_size = latents.shape[0]
        teacher_guidance, sampled_guidance = self._sample_teacher_guidance(
            batch_size, latents.device
        )
        with torch.no_grad():
            timesteps, sigmas, noise = self._sample_flow_coordinates(
                latents.detach()
            )
            noisy_latents = self._add_flow_noise(
                latents.detach(), sigmas, noise
            )
            fake_velocity = self._refiner_velocity(
                "gen", noisy_latents, timesteps, cond, None
            ).float()
            teacher_velocity = self._teacher_velocity(
                noisy_latents, timesteps, cond, teacher_guidance
            ).float()
            lora_parameter_gap_rms, lora_parameter_gap_max = (
                self._generator_f_gen_parameter_gap()
            )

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
        field_gap = teacher_velocity - fake_velocity
        return loss, {
            "loss_dm": loss.detach(),
            "dmtrain_noisy_latents": noisy_latents.detach().float(),
            "dmtrain_pred_gen_image": predicted_fake_z0.detach(),
            "dmtrain_pred_real_image": predicted_teacher_z0.detach(),
            "dmtrain_grad": dmd_gradient.detach(),
            "dmtrain_gradient_abs": dmd_gradient.detach().abs().mean(),
            "dmtrain_gradient_norm": dmd_gradient.norm().detach(),
            "dmd_normalizer_min": normalizer.detach().amin(),
            "dmd_gen_guidance_enabled": torch.zeros(
                (), device=latents.device, dtype=torch.float32
            ),
            "dmd_teacher_guidance": sampled_guidance.detach(),
            "refiner_velocity_gap_abs": field_gap.detach().abs().mean(),
            "refiner_velocity_gap_max": field_gap.detach().abs().max(),
            "generator_f_gen_lora_gap_rms": lora_parameter_gap_rms.detach(),
            "generator_f_gen_lora_gap_max": lora_parameter_gap_max.detach(),
            "F_gen_abs": fake_velocity.detach().abs().mean(),
            "Teacher_abs": teacher_velocity.detach().abs().mean(),
            "bridge_abs": bridge_residual.detach().abs().mean(),
            "bridge_max": bridge_residual.detach().abs().max(),
            "bridge_identity_error": bridge_identity_error.detach(),
            "residual_analytic_error": analytic_error.detach(),
        }

    def _accumulate_staging_lora_gradients(self, adapter_name):
        if adapter_name != "real":
            raise ValueError("Only F_real uses the Teacher staging adapter.")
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
        """Accumulate Generator LoRA gradients and update once per window group.

        Autograd already accumulates ``.grad`` in place across the successive
        Generator compute windows, so no manual staging copy is required. When
        the configured number of windows has been reached we synchronize the
        averaged gradient across ranks and take a single optimizer step.
        """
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
    
    def get_isg_guidance(
        self, noisy_image, timestep_indice, generator_pred, cond_dict,
    ):
        """Original SenseFlow ISG; R_real is deliberately not queried here."""
        timestep_index = int(timestep_indice.item())
        timestep = self.denoising_step_list[timestep_index]
        if timestep_index == self.num_denoising_step - 1:
            timestep_prev = torch.zeros_like(timestep, dtype=torch.float32)
        else:
            timestep_prev = self.denoising_step_list[timestep_index + 1]
        low = int(torch.ceil(timestep_prev + 20).item())
        high = int(torch.floor(timestep - 20).item()) + 1
        timestep_mid = torch.empty(
            1, device=noisy_image.device, dtype=torch.float32
        )
        if self.rank == 0:
            timestep_mid.random_(low, high)
        dist.broadcast(timestep_mid, src=0)

        batch_size = noisy_image.shape[0]
        timestep_batch = timestep.expand(batch_size)
        timestep_prev_batch = timestep_prev.expand(batch_size)
        timestep_mid_batch = timestep_mid.expand(batch_size)
        guidance, sampled_guidance = self._sample_teacher_guidance(
            batch_size, noisy_image.device
        )
        with torch.no_grad():
            teacher_velocity = self._teacher_velocity(
                noisy_image,
                timestep_batch,
                cond_dict,
                guidance,
            ).float()
            x_mid = noisy_image.float() + (
                (timestep_mid_batch - timestep_batch).view(-1, 1, 1, 1)
                / 1000.0
            ) * teacher_velocity
            model_pred = self._generator_velocity(
                x_mid.to(noisy_image.dtype),
                timestep_mid_batch,
                cond_dict,
            )
            target_x_prev = x_mid + (
                (timestep_prev_batch - timestep_mid_batch).view(-1, 1, 1, 1)
                / 1000.0
            ) * model_pred.float()
        generated_x_prev = noisy_image.float() + (
            (timestep_prev_batch - timestep_batch).view(-1, 1, 1, 1)
            / 1000.0
        ) * generator_pred.float()
        isg_loss = torch.mean(
            torch.sqrt(
                (generated_x_prev - target_x_prev.detach()) ** 2 + 0.001**2
            ) - 0.001
        )
        return (
            isg_loss,
            target_x_prev,
            generated_x_prev,
            {
                "isg_teacher_guidance": sampled_guidance.detach(),
                "isg_teacher_velocity_abs": (
                    teacher_velocity.detach().abs().mean()
                ),
            },
        )

    def train(self):
        """Train FLUX with Teacher-only DMD/ISG, detached T2D flow and FD-SWD."""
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
                f"train.iter_num={self.num_total_iters}."
            )

        progress_bar = tqdm(
            range(self.last_iter + 1, self.num_total_iters + 1),
            initial=self.last_iter,
            total=self.num_total_iters,
            desc="Training",
            dynamic_ncols=True,
            disable=(self.rank != 0),
        )
        for current_iter in progress_bar:
            self.current_iter = int(current_iter)
            compute_generator_gradient = current_iter % self.GD == 0
            did_generator_step = False
            torch.cuda.reset_peak_memory_stats()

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
                t2d_weight = self._current_t2d_flow_weight()
                with self.network_context_manager:
                    generator_velocity = self._generator_velocity(
                        noisy_image,
                        timesteps,
                        denoising_cond_dict,
                    )
                    generated_image = (
                        noisy_image - sigmas * generator_velocity
                    ).to(noisy_image.dtype)
                    dmd_loss, dmd_log = (
                        self.compute_dual_field_distribution_matching_loss(
                            generated_image,
                            denoising_cond_dict,
                        )
                    )
                    (
                        isg_loss,
                        _target_x_prev,
                        _generated_x_prev,
                        isg_log,
                    ) = self.get_isg_guidance(
                        noisy_image,
                        timestep_indice,
                        generator_velocity,
                        denoising_cond_dict,
                    )
                    if t2d_weight > 0.0:
                        t2d_loss, t2d_log = self._compute_t2d_flow_loss(
                            generated_image, denoising_cond_dict,
                            reference_gradient=dmd_log["dmtrain_grad"],
                            effective_weight=t2d_weight,
                            student_sigmas=sigmas,
                        )
                    else:
                        t2d_loss = torch.zeros((), device=generated_image.device)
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
                    # Four independent injections: original SenseFlow DMD and
                    # ISG, learned T2D displacement, and endpoint FD-SWD.
                    generator_loss = (
                        self.dmd_weight * dmd_loss
                        + self.isg_weight * isg_loss
                        + t2d_weight * t2d_loss
                        + self.generator_swd_weight * generator_swd_loss
                    )

                # DR-DMD temporarily activates F_gen on the shared backbone;
                # restore the Generator adapter before traversing the saved G
                # graph so its accumulated gradients land on the right LoRA.
                self._set_generator_adapter(self.generator_adapter_name)
                generator_loss.backward()
                did_generator_step = self._step_generator_lora()
            else:
                with torch.no_grad(), self.network_context_manager:
                    generator_velocity = self._generator_velocity(
                        noisy_image,
                        timesteps,
                        denoising_cond_dict,
                    )
                    generated_image = (
                        noisy_image - sigmas * generator_velocity
                    ).to(noisy_image.dtype)
                generator_loss = torch.zeros((), device="cuda")
                dmd_loss = torch.zeros((), device="cuda")
                isg_loss = torch.zeros((), device="cuda")
                t2d_loss = torch.zeros((), device="cuda")
                t2d_weight = self._current_t2d_flow_weight()
                generator_swd_loss = torch.zeros((), device="cuda")
                dmd_log = {}
                isg_log = {}
                t2d_log = {}

            # R_gen follows the moving Generator distribution on the full
            # logit-normal schedule, exactly as the SenseFlow fake model.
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
                        branch="gen",
                        guidance=None,
                    )
                )
            refiner_gen_loss.backward()
            if not self._gen_refiner_lora_first_backward_validated:
                self._validate_replicated_lora(
                    self.model,
                    self.lora_gen_params,
                    "F_gen LoRA after first backward",
                )
                self._gen_refiner_lora_first_backward_validated = True
            self.refiner_gen_microbatches += 1
            self._step_refiner_if_ready("gen")
            # Apply IDA only after this iteration's F_gen accumulation window
            # has closed. This keeps pending gradients consistent while still
            # anchoring F_gen immediately after each successful Generator step.
            if did_generator_step:
                self._apply_ida_to_gen_field(current_iter)

            # R_real learns a full Teacher-to-data displacement with
            # independent source/query noise and time, source-only by default.
            with self.network_context_manager:
                refiner_real_loss, refiner_real_log = (
                    self._compute_refiner_velocity_field_loss(
                        real_latents.detach(),
                        None,
                        refiner_noise,
                        refiner_timesteps,
                        refiner_sigmas,
                        denoising_cond_dict,
                        branch="real",
                        guidance=1.0,
                    )
                )
            refiner_real_loss.backward()
            self._accumulate_staging_lora_gradients("real")
            self.refiner_real_microbatches += 1
            self._step_refiner_if_ready("real")

            cuda_memory_stats = None
            if current_iter % self.log_interval == 0:
                gib = float(1024 ** 3)
                cuda_memory_stats = torch.tensor(
                    [
                        torch.cuda.memory_allocated() / gib,
                        torch.cuda.memory_reserved() / gib,
                        torch.cuda.max_memory_allocated() / gib,
                    ],
                    device="cuda",
                    dtype=torch.float32,
                )
                dist.reduce(
                    cuda_memory_stats, dst=0, op=dist.ReduceOp.MAX
                )

            torch.cuda.synchronize()
            iter_end_time = time.time()
            iter_time = iter_end_time - iter_begin_time
            iter_begin_time = iter_end_time
            iter_time_list.append(iter_time)
            if len(iter_time_list) > 100:
                iter_time_list.pop(0)

            if current_iter % 30 == 0 and self.rank == 0:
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
                    image_path = osp.join(
                        image_log_dir,
                        f"image_log-{current_iter}-{int(timesteps[0].item())}.jpg",
                    )
                    Image.fromarray(image_strip).save(image_path)

            if current_iter % self.log_interval == 0 and self.rank == 0:
                scalar = lambda log, key: float(
                    log.get(key, torch.zeros(())).detach().float().cpu()
                )
                generator_loss_value = float(generator_loss.detach().cpu())
                dmd_loss_value = float(dmd_loss.detach().cpu())
                swd_loss_value = float(generator_swd_loss.detach().cpu())
                isg_loss_value = float(isg_loss.detach().cpu())
                t2d_loss_value = float(t2d_loss.detach().cpu())
                refiner_gen_loss_value = float(refiner_gen_loss.detach().cpu())
                refiner_real_loss_value = float(refiner_real_loss.detach().cpu())
                progress_bar.set_postfix(
                    G=f"{generator_loss_value:.4f}",
                    DMD=f"{dmd_loss_value:.2e}",
                    ISG=f"{isg_loss_value:.4f}",
                    T2D=f"{t2d_loss_value:.3e}",
                    SWD=f"{swd_loss_value:.2e}",
                    R_gen=f"{refiner_gen_loss_value:.4f}",
                    R_real=f"{refiner_real_loss_value:.4f}",
                    R_upd=(
                        f"{self.refiner_gen_updates}/"
                        f"{self.refiner_real_updates}"
                    ),
                    R_skip=(
                        f"{self.refiner_gen_skipped_updates}/"
                        f"{self.refiner_real_skipped_updates}"
                    ),
                    IDA=f"{self.ida_updates}({self.last_ida_changed_ratio:.2f})",
                    VRAM=f"{float(cuda_memory_stats[2].item()):.1f}G",
                    refresh=False,
                )
                log_message = (
                    f"iter {current_iter}/{self.num_total_iters}, "
                    f"G: {generator_loss_value:.6f}, "
                    f"DR-DMD: {dmd_loss_value:.3e}, "
                    f"ISG: {isg_loss_value:.6f}, "
                    f"T2D-flow: {t2d_loss_value:.3e} "
                    f"(w={t2d_weight:.4f}), "
                    f"SWD: {swd_loss_value:.3e}, "
                    f"DMD guidance(gen/teacher): None/"
                    f"{scalar(dmd_log, 'dmd_teacher_guidance'):.3f}, "
                    f"ISG teacher guidance: "
                    f"{scalar(isg_log, 'isg_teacher_guidance'):.3f}, "
                    f"R_gen/R_real loss: {refiner_gen_loss_value:.6f}/"
                    f"{refiner_real_loss_value:.6f}, "
                    f"DMD |R_gen|/|Teacher|/|z0 bridge|: "
                    f"{scalar(dmd_log, 'F_gen_abs'):.3e}/"
                    f"{scalar(dmd_log, 'Teacher_abs'):.3e}/"
                    f"{scalar(dmd_log, 'bridge_abs'):.3e}, "
                    f"DMD |grad|/L2/norm_min: "
                    f"{scalar(dmd_log, 'dmtrain_gradient_abs'):.3e}/"
                    f"{scalar(dmd_log, 'dmtrain_gradient_norm'):.3e}/"
                    f"{scalar(dmd_log, 'dmd_normalizer_min'):.3e}, "
                    f"DMD field gap mean/max: "
                    f"{scalar(dmd_log, 'refiner_velocity_gap_abs'):.3e}/"
                    f"{scalar(dmd_log, 'refiner_velocity_gap_max'):.3e}, "
                    f"Generator/F_gen LoRA gap rms/max: "
                    f"{scalar(dmd_log, 'generator_f_gen_lora_gap_rms'):.3e}/"
                    f"{scalar(dmd_log, 'generator_f_gen_lora_gap_max'):.3e}, "
                    f"bridge/analytic err: "
                    f"{scalar(dmd_log, 'bridge_identity_error'):.3e}/"
                    f"{scalar(dmd_log, 'residual_analytic_error'):.3e}, "
                    f"R_gen velocity/z0 err: "
                    f"{scalar(refiner_gen_log, 'F_gen_velocity_error'):.3e}/"
                    f"{scalar(refiner_gen_log, 'F_gen_z0_error'):.3e}, "
                    f"R_real pred/target/error/zero: "
                    f"{scalar(refiner_real_log, 'R_real_pred_abs'):.3e}/"
                    f"{scalar(refiner_real_log, 'R_real_target_abs'):.3e}/"
                    f"{scalar(refiner_real_log, 'R_real_residual_error'):.3e}/"
                    f"{scalar(refiner_real_log, 'R_real_zero_ratio'):.3f}, "
                    f"T2D flow/pre_rms/grad: "
                    f"{scalar(t2d_log, 'T2D_raw_flow_abs'):.3e}/"
                    f"{scalar(t2d_log, 'T2D_step_rms_before'):.3e}/"
                    f"{scalar(t2d_log, 'T2D_gradient_abs'):.3e}, "
                    f"T2D clip/guidance: "
                    f"{scalar(t2d_log, 'T2D_clip_scale'):.3e}/"
                    f"{self.t2d_flow_base_guidance:.2f}, "
                    f"Refiner update/window/skip/micro: "
                    f"{self.refiner_gen_updates}/"
                    f"{self.refiner_real_updates} | "
                    f"{self.refiner_gen_windows}/"
                    f"{self.refiner_real_windows} | "
                    f"{self.refiner_gen_skipped_updates}/"
                    f"{self.refiner_real_skipped_updates} | "
                    f"{self.refiner_gen_microbatches}/"
                    f"{self.refiner_real_microbatches}, "
                    f"Generator skip: {self.generator_skipped_updates}, "
                    f"IDA update/last/decay: {self.ida_updates}/"
                    f"{self.last_ida_iter}/{self.ida_w:.4f}, "
                    f"IDA changed/residual: "
                    f"{self.last_ida_changed_ratio:.3f}/"
                    f"{self.last_ida_residual_ratio:.3e}, "
                    f"lr: {self.optimizer.param_groups[0]['lr']:.2e}, "
                    f"refiner lr: "
                    f"{self.optimizer_refiner_gen.param_groups[0]['lr']:.2e}/"
                    f"{self.optimizer_refiner_real.param_groups[0]['lr']:.2e}, "
                    f"CUDA alloc/reserved/iter-peak(max-rank): "
                    f"{float(cuda_memory_stats[0].item()):.2f}/"
                    f"{float(cuda_memory_stats[1].item()):.2f}/"
                    f"{float(cuda_memory_stats[2].item()):.2f} GiB, "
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
                        "Checkpoint interval splits a gradient-accumulation window."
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
        """Initialize the Generator FSDP graph before LoRA state loading."""
        generator_was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                batch_size = 1
                dummy_latents = torch.zeros(
                    batch_size,
                    16,
                    128,
                    128,
                    device="cuda",
                    dtype=self.weight_dtype,
                )
                dummy_timesteps = torch.zeros(
                    batch_size, device="cuda", dtype=torch.float32
                )
                dummy_cond = {
                    "pooled_prompt_embeds": torch.zeros(
                        batch_size,
                        768,
                        device="cuda",
                        dtype=self.weight_dtype,
                    ),
                    "prompt_embeds": torch.zeros(
                        batch_size,
                        512,
                        4096,
                        device="cuda",
                        dtype=self.weight_dtype,
                    ),
                    "text_ids": torch.zeros(
                        batch_size,
                        512,
                        3,
                        device="cuda",
                        dtype=self.weight_dtype,
                    ),
                }
                self._generator_velocity(
                    dummy_latents,
                    dummy_timesteps,
                    dummy_cond,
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
                f"Incomplete FLUX 0904 online-field/T2D checkpoint: {missing}"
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
            "gen": "online_complete_flow_velocity_generator_distribution",
            "real": "full_teacher_to_data_displacement",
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
            "F_real",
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
        saved_residuals = scheduler_package.get("ida_residuals", {})
        if not isinstance(saved_residuals, dict):
            raise RuntimeError("Checkpoint ida_residuals is not a mapping.")
        self._ida_residuals = {}
        if self.ida_enabled and self.ida_w < 1.0:
            expected_canonicals = {
                canonical for canonical, _, _ in self._ida_parameter_pairs
            }
            unexpected = sorted(set(saved_residuals) - expected_canonicals)
            if unexpected:
                raise RuntimeError(
                    f"Checkpoint has unknown IDA residual keys: {unexpected[:8]}"
                )
            for canonical, _, gen_field_parameter in self._ida_parameter_pairs:
                tensor = saved_residuals.get(canonical)
                if tensor is None:
                    continue
                if tuple(tensor.shape) != tuple(gen_field_parameter.shape):
                    raise RuntimeError(
                        f"IDA residual[{canonical}] shape {tuple(tensor.shape)}"
                        f" != {tuple(gen_field_parameter.shape)}"
                    )
                self._ida_residuals[canonical] = tensor.to(
                    device=gen_field_parameter.device, dtype=torch.float32
                )
        # Checkpoints always land on a completed Generator update (save_interval
        # is divisible by GD * generator_accumulation_steps), so any partially
        # accumulated window has already been flushed.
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
        self.refiner_gen_microbatches = 0
        self.refiner_real_microbatches = 0
        self.current_iter = int(self.last_iter)
        self._broadcast_refiner_parameters()
        self._set_generator_adapter(self.generator_adapter_name)
        self.switch_lora("real")
        dist.barrier()
        if self.rank == 0:
            print(
                "Resumed FLUX 0904 online-R_gen/T2D-R_real checkpoint at "
                f"iteration {self.last_iter}."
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
                    f"[FLUX Ergodic-SWA] No numeric ckpt_model_<iter>.pth found in {self.save_path}; skipping."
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
                    "online_complete_flow_velocity_generator_distribution"
                ),
                "online": self._cpu_parameter_state(
                    dict(self.lora_gen_params.items())
                ),
            }
            real_package = {
                "format": _CHECKPOINT_FORMAT,
                "checkpoint_id": checkpoint_id,
                "iteration": save_iter,
                "field_definition": "full_teacher_to_data_displacement",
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
                # The bf16 residual is genuine IDA state: dropping it on resume
                # would silently discard sub-ULP motion that has not yet become
                # representable.
                "ida_residuals": {
                    canonical: tensor.detach().cpu().clone()
                    for canonical, tensor in self._ida_residuals.items()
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

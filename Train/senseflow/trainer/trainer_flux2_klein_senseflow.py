import os
import os.path as osp
import yaml
import random
import numpy as np
import functools
import time
import copy
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, default_collate
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
)
from senseflow.utils import instantiate_from_config
from senseflow.trainer.senseflow_utils import extract_into_tensor
from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2Transformer2DModel,
)
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM
__conditioning_keys__ = {"concat": "c_concat", "crossattn": "c_crossattn", "adm": "y"}
from PIL import Image
import torch.nn as nn
from senseflow.data.senseflow_dataset import SDImageDatasetLMDB, SDImageDatasetLMDBwoTokenizer, LaionText2ImageDataset
from senseflow.data.senseflow_dataset import cycle


# =============================================================================
# FLUX.2 klein text encoding (single Qwen3 encoder, no CLIP / no pooled).
# Ported from diffusers Flux2KleinPipeline._get_qwen3_prompt_embeds.
# =============================================================================
def _get_qwen3_prompt_embeds(
    text_encoder,
    tokenizer,
    prompt,
    dtype=None,
    device=None,
    max_sequence_length=512,
    hidden_states_layers=(9, 18, 27),
):
    dtype = text_encoder.dtype if dtype is None else dtype
    device = text_encoder.device if device is None else device

    prompt = [prompt] if isinstance(prompt, str) else prompt

    all_input_ids = []
    all_attention_masks = []

    for single_prompt in prompt:
        messages = [{"role": "user", "content": single_prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_sequence_length,
        )
        all_input_ids.append(inputs["input_ids"])
        all_attention_masks.append(inputs["attention_mask"])

    input_ids = torch.cat(all_input_ids, dim=0).to(device)
    attention_mask = torch.cat(all_attention_masks, dim=0).to(device)

    output = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )

    out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
    out = out.to(dtype=dtype, device=device)

    batch_size, num_channels, seq_len, hidden_dim = out.shape
    prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

    return prompt_embeds


def _prepare_text_ids(x, t_coord=None):
    """4D position coordinates (T, H, W, L) for text tokens. Returns (B, L, 4)."""
    B, L, _ = x.shape
    out_ids = []
    for i in range(B):
        t = torch.arange(1) if t_coord is None else t_coord[i]
        h = torch.arange(1)
        w = torch.arange(1)
        l = torch.arange(L)
        coords = torch.cartesian_prod(t, h, w, l)
        out_ids.append(coords)
    return torch.stack(out_ids)


def _prepare_latent_ids(latents):
    """4D position coordinates (T, H, W, L) for latents (B, C, H, W). Returns (B, H*W, 4)."""
    batch_size, _, height, width = latents.shape
    t = torch.arange(1)
    h = torch.arange(height)
    w = torch.arange(width)
    l = torch.arange(1)
    latent_ids = torch.cartesian_prod(t, h, w, l)
    latent_ids = latent_ids.unsqueeze(0).expand(batch_size, -1, -1)
    return latent_ids


@torch.no_grad()
def encode_prompt(
    prompt,
    text_encoder,
    tokenizer,
    max_sequence_length=512,
    text_encoder_out_layers=(9, 18, 27),
    device=None,
    num_images_per_prompt=1,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    device = device if device is not None else text_encoder.device

    prompt_embeds = _get_qwen3_prompt_embeds(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_sequence_length=max_sequence_length,
        hidden_states_layers=text_encoder_out_layers,
    )

    batch_size, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    text_ids = _prepare_text_ids(prompt_embeds).to(device)

    return {'prompt_embeds': prompt_embeds, 'text_ids': text_ids}


# =============================================================================
# FLUX.2 latent (un)patchify + (un)pack helpers.
# Working latent space of the trainer is the *patchified + batch-normalized*
# space: shape (B, 128, H, W) where 128 = vae_latent_channels(32) * 4.
# =============================================================================
def _patchify_latents(latents):
    batch_size, num_channels_latents, height, width = latents.shape
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    latents = latents.reshape(batch_size, num_channels_latents * 4, height // 2, width // 2)
    return latents


def _unpatchify_latents(latents):
    batch_size, num_channels_latents, height, width = latents.shape
    latents = latents.reshape(batch_size, num_channels_latents // (2 * 2), 2, 2, height, width)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    latents = latents.reshape(batch_size, num_channels_latents // (2 * 2), height * 2, width * 2)
    return latents


def _pack_latents(latents):
    """(B, C, H, W) -> (B, H*W, C)"""
    batch_size, num_channels, height, width = latents.shape
    latents = latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1)
    return latents


def _unpack_latents(latents, height, width):
    """(B, H*W, C) -> (B, C, H, W)"""
    batch_size, num_patches, channels = latents.shape
    latents = latents.permute(0, 2, 1).reshape(batch_size, channels, height, width)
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
        print(f"[SETUP] rank={int(os.environ.get('RANK', -1))} setup begin")
        self.init_seed()
        print(f"[SETUP] init_seed done")
        self.init_distributed()
        print(f"[SETUP] init_distributed done")
        self.init_logger()
        self.init_saver()
        self.init_resume()
        print(f"[SETUP] init_logger/saver/resume done")
        self.build_model()
        print(f"[SETUP] build_model done")
        self.build_dmd2_img_dataloader(global_batch_size=self.world_size)
        print(f"[SETUP] build_dmd2_img_dataloader done")
        self.build_optimizer()
        print(f"[SETUP] build_optimizer done")
        self.build_lr_scheduler()
        print(f"[SETUP] setup ALL done")

    def init_resume(self):
        self.resume = False
        self.last_iter = -1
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
        self.resume_ema_ckpt_path = osp.join(
            self.save_path, "ckpt_ema_{}.pth".format(self.last_iter)
        )
        self.resume_scheduler_ckpt_path = osp.join(
            self.save_path, "ckpt_scheduler_{}.pth".format(self.last_iter)
        )
        self.last_iter -= 1

    def init_seed(self):
        seed = self.config["train"]["seed"]
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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
        print(f"[DIST] rank={self.rank}, world_size={self.world_size}, local_rank={self.local_rank}", flush=True)
        torch.cuda.set_device(self.local_rank)
        print(f"[DIST] Initializing NCCL process group ...", flush=True)
        torch.distributed.init_process_group("nccl")
        print(f"[DIST] NCCL initialized, running barrier ...", flush=True)
        torch.distributed.barrier()
        print(f"[DIST] All ranks synchronized", flush=True)

    def build_dmd2_img_dataloader(
            self,
            global_batch_size: int = 8,
            num_workers: int = 32,
            pin_memory: bool = False,
            persistent_workers: bool = True,
            ):
        dataset_path = self.config["paths"]["dataset"]
        self.real_dataset = LaionText2ImageDataset(json_path=dataset_path, repeat=1)
        sampler = DistributedSampler(self.real_dataset, num_replicas=self.world_size, rank=self.local_rank, shuffle=True)
        denoising_dataloader = DataLoader(
            self.real_dataset,
            batch_size=global_batch_size // self.world_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            sampler=sampler,
            collate_fn=default_collate
        )
        self.denoising_dataloader = cycle(denoising_dataloader)
        self.batch_size = global_batch_size // self.world_size

    def build_model(self):
        import time as _time
        _t0 = _time.time()
        model_cfg = self.config["model"]

        # ===== NFE configuration =====
        self.backward_simulation = True
        self.num_train_timesteps = model_cfg.get("num_train_timesteps", 1000)
        self.num_denoising_step = model_cfg["num_denoising_step"]
        self.denoising_step_list = torch.tensor(
            [float(x) for x in model_cfg["denoising_step_list"]]
        ).to('cuda')
        assert len(self.denoising_step_list) == self.num_denoising_step, \
            "denoising_step_list length must equal num_denoising_step"

        self.text_encoder_out_layers = tuple(model_cfg.get("text_encoder_out_layers", [9, 18, 27]))
        self.max_sequence_length = model_cfg.get("max_sequence_length", 512)
        self.resolution = model_cfg.get("resolution", 1024)
        self.ida_w = model_cfg.get("ida_w", 0.97)
        self.GD = model_cfg.get("GD", 5)
        self.gan_weight = model_cfg.get("gan_weight", 1.0)
        self.use_guidance_embed = model_cfg.get("use_guidance_embed", False)

        # ===== paths: teacher / student separated =====
        student_model = self.config["paths"]["student_model"]
        teacher_model = self.config["paths"]["teacher_model"]
        fake_init_model = self.config["paths"].get("fake_init_model", None)
        if fake_init_model is None:
            fake_init_model = student_model

        self.weight_dtype = torch.bfloat16
        self.allin_bf16 = True
        self.laion_crop_size = self.resolution
        print('laion crop size', self.laion_crop_size, 'all in bf16', self.allin_bf16)
        print('student:', student_model)
        print('teacher:', teacher_model)
        print('fake_init:', fake_init_model)

        from argparse import Namespace
        args = Namespace()
        args.student_model = student_model
        args.teacher_model = teacher_model
        args.fake_init_model = fake_init_model
        args.num_train_timesteps = self.num_train_timesteps
        self.args = args

        # ===== load FLUX.2 VAE (AutoencoderKLFlux2, 32-ch latent + batch-norm) =====
        print(f"[BUILD] Loading VAE from {student_model}/vae ...", flush=True)
        vae = AutoencoderKLFlux2.from_pretrained(
            student_model,
            subfolder="vae",
            torch_dtype=self.weight_dtype,
        )
        try:
            vae.enable_gradient_checkpointing()
        except Exception:
            pass

        # ===== load single Qwen3 text encoder + tokenizer =====
        print(f"[BUILD] Loading tokenizer ...", flush=True)
        tokenizer = Qwen2TokenizerFast.from_pretrained(
            student_model,
            subfolder="tokenizer",
        )
        print(f"[BUILD] Loading Qwen3 text_encoder (this may take a while) ...", flush=True)
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            student_model,
            subfolder="text_encoder",
        )
        print(f"[BUILD] Moving text_encoder to GPU ...", flush=True)
        text_encoder.requires_grad_(False).eval().to(self.weight_dtype).cuda()
        print(f"[BUILD] text_encoder done ({_time.time()-_t0:.1f}s)", flush=True)

        self.compute_embeddings_fn = functools.partial(
            encode_prompt,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            max_sequence_length=self.max_sequence_length,
            text_encoder_out_layers=self.text_encoder_out_layers,
        )

        # ===== load generator (student) =====
        my_auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy, min_num_params=0
        )
        print('self.local_rank: ', self.local_rank)
        print(f"[BUILD] Loading student transformer from {student_model}/transformer ...", flush=True)
        transformer = Flux2Transformer2DModel.from_pretrained(
            student_model, subfolder="transformer"
        ).to(self.weight_dtype)
        print(f"[BUILD] Student transformer loaded, wrapping with FSDP ...", flush=True)
        transformer.enable_gradient_checkpointing()
        self.model = FSDP(
            transformer.cuda(),
            device_id=self.local_rank,
            sharding_strategy=torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=my_auto_wrap_policy,
        )
        print(f"[BUILD] Student FSDP done ({_time.time()-_t0:.1f}s)", flush=True)

        # ===== guidance model: fake_unet (critic) + real_unet (teacher) =====
        print(f"[BUILD] Loading fake_transformer from {fake_init_model}/transformer ...", flush=True)
        fake_transformer = Flux2Transformer2DModel.from_pretrained(
            fake_init_model, subfolder="transformer"
        ).to(self.weight_dtype)
        fake_transformer.enable_gradient_checkpointing()
        fake_transformer.requires_grad_(True)
        print(f"[BUILD] fake_transformer loaded ({_time.time()-_t0:.1f}s)", flush=True)

        print(f"[BUILD] Loading real_transformer (teacher) from {teacher_model}/transformer ...", flush=True)
        real_transformer = Flux2Transformer2DModel.from_pretrained(
            teacher_model, subfolder="transformer"
        ).to(self.weight_dtype)
        real_transformer.enable_gradient_checkpointing()
        real_transformer.requires_grad_(False)
        print(f"[BUILD] real_transformer loaded ({_time.time()-_t0:.1f}s)", flush=True)

        self.guidance_model = GuidanceModel(
            fake_unet=fake_transformer,
            real_unet=real_transformer,
            args=args,
            scheduler_path=student_model,
            use_guidance_embed=self.use_guidance_embed,
        )
        print(f"[BUILD] Wrapping guidance_model with FSDP ...", flush=True)
        self.guidance_model = FSDP(
            self.guidance_model.cuda(),
            device_id=self.local_rank,
            sharding_strategy=torch.distributed.fsdp.ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=my_auto_wrap_policy,
        )
        print(f"[BUILD] guidance_model FSDP done ({_time.time()-_t0:.1f}s)", flush=True)

        try:
            import xformers
            vae.enable_xformers_memory_efficient_attention()
            print('** enable xformer')
        except Exception:
            pass

        self.vae = vae
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False
        print(f"[BUILD] Moving VAE to GPU ...", flush=True)
        self.vae.cuda()
        print(f"[BUILD] VAE on GPU ({_time.time()-_t0:.1f}s)", flush=True)

        # batch-norm latent stats (FLUX.2 replaces scaling/shift with a BN layer)
        self.batch_norm_eps = self.vae.config.batch_norm_eps

        # ===== VFM GAN (image-space, base-model agnostic) =====
        from senseflow.models.vfmgan import ProjectedDiscriminatorPlus, GANLoss
        from senseflow.models.clip import CLIP

        print(f"[BUILD] Building discriminator + CLIP ...", flush=True)
        dino_name = 'vit_large_patch14_dinov2.lvd142m'
        hooks = [2, 5, 8, 10, 14, 19, 23]
        fix_res_dino = False
        crop_plan = 'none'
        p_crop, use_checkpoint, dis_useatt, ret_cls = 0.5, False, False, False
        dis_conv2d, dsample, diffaug, dino_pretrain = True, 3, True, True
        self.net_d = torch.nn.parallel.DistributedDataParallel(
            ProjectedDiscriminatorPlus(c_dim=768, dino_name=dino_name, hooks=hooks, crop_plan=crop_plan, p_crop=p_crop, use_checkpoint=use_checkpoint,
                fix_res_dino=fix_res_dino, useatt=dis_useatt, ret_cls=ret_cls, conv2d=dis_conv2d, downsample=dsample, diffaug=diffaug, dino_pretrain=dino_pretrain).cuda(),
            device_ids=[self.local_rank],
        )
        self.net_d.train()
        print(f"[BUILD] Discriminator built ({_time.time()-_t0:.1f}s)", flush=True)
        self.cri_gan = GANLoss(
            gan_type="hinge",
            real_label_val=1.0,
            fake_label_val=0.0,
            loss_weight=1.0,
        )
        self.clip = CLIP().cuda().eval().requires_grad_(False)
        print(f"[BUILD] CLIP loaded ({_time.time()-_t0:.1f}s)", flush=True)

        self.use_hybrid = False
        self.use_full_shard = True
        if self.use_hybrid and self.use_full_shard:
            raise NotImplementedError
        print("use hybrid: {}".format(self.use_hybrid))

        # noise scheduler
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            student_model, subfolder="scheduler"
        )
        print(f"[BUILD] build_model ALL done ({_time.time()-_t0:.1f}s)", flush=True)

    def build_optimizer(self):
        assert "optimizer" in self.config, "config does not contain key 'optimizer'"
        optimizer_config = self.config["optimizer"]

        use_8bit_adamw = True
        print('** 8bit adamw', use_8bit_adamw)
        if use_8bit_adamw:
            import bitsandbytes as bnb
            self.optimizer = bnb.optim.AdamW8bit(self.model.parameters(), lr=1.0,
                betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
                weight_decay=optimizer_config["weight_decay"], eps=optimizer_config["eps"],)
            self.optimizer_guidance = bnb.optim.AdamW8bit([param for param in self.guidance_model.parameters() if param.requires_grad], lr=1.0,
                betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
                weight_decay=optimizer_config["weight_decay"], eps=optimizer_config["eps"],)
            self.optimizer_d = bnb.optim.AdamW8bit(
                list(self.net_d.module.heads.parameters()),
                lr=1.0,
                betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
                eps=optimizer_config["eps"],
                weight_decay=optimizer_config["weight_decay"],
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=1.0,
                betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
                eps=optimizer_config["eps"],
                weight_decay=optimizer_config["weight_decay"],
            )
            self.optimizer_guidance = torch.optim.AdamW(
                [param for param in self.guidance_model.parameters() if param.requires_grad],
                lr=1.0,
                betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
                eps=optimizer_config["eps"],
                weight_decay=optimizer_config["weight_decay"],
            )
            self.optimizer_d = torch.optim.AdamW(
                list(self.net_d.module.heads.parameters()),
                lr=1.0,
                betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
                eps=optimizer_config["eps"],
                weight_decay=optimizer_config["weight_decay"],
            )

    def build_lr_scheduler(self):
        assert (
            "lr_scheduler" in self.config
        ), "config does not contain key 'lr_scheduler'"
        scheduler_config = self.config["lr_scheduler"]
        scheduler = instantiate_from_config(scheduler_config)
        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda=scheduler.schedule)
        guidance_lr_scheduler = instantiate_from_config(scheduler_config)
        self.guidance_lr_scheduler = LambdaLR(self.optimizer_guidance, lr_lambda=guidance_lr_scheduler.schedule)
        d_lr_scheduler = instantiate_from_config(scheduler_config)
        self.d_lr_scheduler = LambdaLR(self.optimizer_d, lr_lambda=d_lr_scheduler.schedule)

    def _bn_stats(self, device, dtype):
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
        std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.batch_norm_eps
        ).to(device, dtype)
        return mean, std

    @torch.no_grad()
    def encode_first_stage_model(self, data):
        """image -> vae.encode -> patchify -> batch-norm normalize. Returns (B, 128, h, w)."""
        images = data.cuda()
        latents = self.vae.encode(images).latent_dist.sample()
        latents = _patchify_latents(latents)
        mean, std = self._bn_stats(latents.device, latents.dtype)
        latents = (latents - mean) / std
        return latents.to(self.weight_dtype)

    def differentiable_decode_first_stage(self, z):
        """(B, 128, h, w) -> un-batch-norm -> unpatchify -> vae.decode. Returns image."""
        mean, std = self._bn_stats(z.device, z.dtype)
        z = z * std + mean
        z = _unpatchify_latents(z)
        return self.vae.decode(z).sample

    @torch.no_grad()
    def sample_backward(self, noisy_image, denoising_cond_dict):
        batch_size = noisy_image.shape[0]
        device = noisy_image.device

        # choose a random step shared across all gpu
        selected_step = torch.randint(low=0, high=self.num_denoising_step, size=(1,), device=device, dtype=torch.long)

        generated_image = noisy_image
        latent_image_ids = _prepare_latent_ids(noisy_image).to(device)

        for constant in self.denoising_step_list[:selected_step]:
            current_timesteps = constant
            current_sigmas = (current_timesteps / 1000.0).to(torch.bfloat16)
            cur_noise = torch.randn_like(
                generated_image.unsqueeze(dim=0).repeat(self.world_size, 1, 1, 1, 1)
            )[self.rank].cuda()

            noisy_image = current_sigmas * cur_noise + (1.0 - current_sigmas) * generated_image

            packed_noisy_model_input = _pack_latents(noisy_image)
            current_timesteps = torch.ones(batch_size, device=device, dtype=torch.long) * current_sigmas * self.noise_scheduler.config.num_train_timesteps

            model_pred = self.model(
                hidden_states=packed_noisy_model_input.to(self.weight_dtype),
                timestep=current_timesteps / 1000.0,
                guidance=None,
                encoder_hidden_states=denoising_cond_dict['prompt_embeds'].to(self.weight_dtype),
                txt_ids=denoising_cond_dict['text_ids'],
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]
            model_pred = model_pred[:, :packed_noisy_model_input.size(1)]
            model_pred = _unpack_latents(model_pred, noisy_image.shape[2], noisy_image.shape[3])

            generated_image = (noisy_image - current_sigmas * model_pred).to(noisy_image.dtype)

        return_timesteps = self.denoising_step_list[selected_step] * torch.ones(batch_size, device=device, dtype=torch.long)
        return generated_image, return_timesteps, selected_step

    @torch.no_grad()
    def prepare_denoising_data(self, denoising_dict, real_train_dict, noise):
        indices = torch.randint(
            0, self.num_denoising_step, (noise.shape[0],), device=noise.device, dtype=torch.long
        )
        timesteps = self.denoising_step_list.to(noise.device)[indices]
        denoising_cond_dict = self.compute_embeddings_fn(denoising_dict['caption'] * noise.shape[0])

        if real_train_dict is not None:
            real_cond_dict = self.compute_embeddings_fn(real_train_dict['caption'] * noise.shape[0])
            real_train_dict['text_embedding'] = real_cond_dict['prompt_embeds']
            real_train_dict['text_ids'] = real_cond_dict['text_ids']

        if self.backward_simulation:
            cur_noise = torch.randn_like(
                noise.unsqueeze(dim=0).repeat(self.world_size, 1, 1, 1, 1)
            )[self.rank].cuda()
            clean_images, timesteps, indices = self.sample_backward(cur_noise, denoising_cond_dict)
        else:
            clean_images = denoising_dict['image'].to(noise.device)

        cur_sigmas = (timesteps / 1000.0).to(torch.bfloat16)
        cur_sigmas_d = self.append_dims(cur_sigmas, noise.ndim)
        noisy_image = cur_sigmas_d * noise + (1.0 - cur_sigmas_d) * clean_images

        return timesteps, cur_sigmas, denoising_cond_dict, real_train_dict, noisy_image, clean_images, indices

    def append_dims(self, x, target_dims):
        """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
        dims_to_append = target_dims - x.ndim
        if dims_to_append < 0:
            raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}, which is less")
        return x[(...,) + (None,) * dims_to_append]

    def get_isg_guidance(
            self,
            noisy_image,
            packed_noisy_model_input,
            latent_image_ids,
            h,
            w,
            timestep_indice,
            generator_pred,
            cond_dict,
        ):
        """
        Intra-Segment Guidance (ISG) loss for FLUX.2 klein.
        Samples an intermediate timestep between timestep and timestep_prev,
        and compares generator's direct path with the reference path through
        the intermediate timestep. klein has no guidance-embed (guidance=None).
        """
        timestep = self.denoising_step_list[timestep_indice]

        # last denoising step -> previous timestep is 0
        if int(timestep_indice) == self.num_denoising_step - 1:
            timestep_prev = torch.zeros_like(timestep).to(torch.float32).to('cuda')
        else:
            timestep_prev = self.denoising_step_list[timestep_indice + 1]

        # For 1-NFE, sample in the structure-dominant region (medium noise).
        # High noise (>800) is mostly noise; low noise (<200) is near-clean.
        # Medium noise (200-800) contributes most to global structure.
        if self.num_denoising_step == 1:
            low = 200
            high = 800
        else:
            low = torch.ceil(timestep_prev + 20).int()
            high = torch.floor(timestep - 20).int() + 1

        if int(high) <= int(low):
            # segment too small; skip ISG
            zero = torch.zeros((), device='cuda', dtype=torch.float32)
            return zero, noisy_image, noisy_image
        timestep_mid = torch.randint(int(low), int(high), (1,)).to(torch.float32).to('cuda')

        with torch.no_grad():
            real_score_pred = self.guidance_model.real_unet(
                hidden_states=packed_noisy_model_input.to(self.weight_dtype),
                timestep=(timestep / 1000.0).to(self.weight_dtype),
                guidance=None,
                encoder_hidden_states=cond_dict['prompt_embeds'].to(self.weight_dtype),
                txt_ids=cond_dict['text_ids'],
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]
            real_score_pred = real_score_pred[:, :packed_noisy_model_input.size(1)]
            real_score_pred = _unpack_latents(real_score_pred, h, w)
            x_mid = noisy_image + ((timestep_mid - timestep) / 1000.0 * real_score_pred).to(noisy_image.dtype)
            packed_x_mid = _pack_latents(x_mid)
            model_pred = self.model(
                hidden_states=packed_x_mid.to(self.weight_dtype),
                timestep=(timestep_mid / 1000.0).to(self.weight_dtype),
                guidance=None,
                encoder_hidden_states=cond_dict['prompt_embeds'].to(self.weight_dtype),
                txt_ids=cond_dict['text_ids'],
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]
            model_pred = model_pred[:, :packed_x_mid.size(1)]
            model_pred = _unpack_latents(model_pred, h, w)
            target_x_prev = x_mid + ((timestep_prev - timestep_mid) / 1000.0 * model_pred).to(x_mid.dtype)
        generated_x_prev = noisy_image + ((timestep_prev - timestep) / 1000.0 * generator_pred).to(noisy_image.dtype)
        isg_guidance_loss = torch.mean(torch.sqrt((generated_x_prev.float() - target_x_prev.float()) ** 2 + 0.001**2) - 0.001)
        return isg_guidance_loss, target_x_prev, generated_x_prev

    def train(self):
        iter_time_list = []
        torch.cuda.synchronize()
        dist.barrier()
        iter_begin_time = time.time()

        self.num_total_iters = 10000000
        self.network_context_manager = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        # FLUX.2 working latent space: 128 channels (=vae_latent(32) x 4 packed),
        # spatial = resolution // 16. The noise tensor below is built directly from
        # the encoded latent shape, so these are informational only.
        self.latent_channel = 128
        self.latent_resolution = self.resolution // 16
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()

        current_iter = 0
        for index in range(self.num_total_iters):
            current_iter += 1
            COMPUTE_GENERATOR_GRADIENT = current_iter % self.GD == 0
            self.backward_simulation = torch.rand(1).item() > 0.5
            denoising_dict = next(self.denoising_dataloader)
            ori_image = denoising_dict['image'].cuda()
            denoising_dict['image'] = self.encode_first_stage_model(denoising_dict['image'].to(torch.bfloat16))

            latent_image_ids = _prepare_latent_ids(denoising_dict['image']).to('cuda')

            noise = torch.randn(
                self.batch_size, denoising_dict['image'].shape[1],
                denoising_dict['image'].shape[2], denoising_dict['image'].shape[3]
            ).cuda()
            noise = torch.randn_like(
                noise.unsqueeze(dim=0).repeat(self.world_size, 1, 1, 1, 1)
            )[self.rank].cuda()

            # generator forward
            timesteps, sigmas, denoising_cond_dict, _, noisy_image, clean_image, timestep_indice = self.prepare_denoising_data(
                    denoising_dict, None, noise
                )
            uncond_dict = self.compute_embeddings_fn([''] * noise.shape[0])

            packed_noisy_model_input = _pack_latents(noisy_image)
            sigmas_d = self.append_dims(sigmas, noisy_image.ndim)

            if COMPUTE_GENERATOR_GRADIENT:
                with self.network_context_manager:
                    model_pred = self.model(
                        hidden_states=packed_noisy_model_input,
                        timestep=timesteps / 1000.0,
                        guidance=None,
                        encoder_hidden_states=denoising_cond_dict['prompt_embeds'],
                        txt_ids=denoising_cond_dict['text_ids'],
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
                    model_pred = model_pred[:, :packed_noisy_model_input.size(1)]
                    model_pred = _unpack_latents(model_pred, noisy_image.shape[2], noisy_image.shape[3])

                    isg_guidance_loss, target_x_prev, generated_x_prev = self.get_isg_guidance(
                        noisy_image=noisy_image,
                        packed_noisy_model_input=packed_noisy_model_input,
                        latent_image_ids=latent_image_ids,
                        h=noisy_image.shape[2],
                        w=noisy_image.shape[3],
                        timestep_indice=timestep_indice,
                        generator_pred=model_pred,
                        cond_dict=denoising_cond_dict,
                    )
                    print('isg_guidance_loss: ', isg_guidance_loss)
            else:
                with torch.no_grad():
                    with self.network_context_manager:
                        model_pred = self.model(
                            hidden_states=packed_noisy_model_input,
                            timestep=timesteps / 1000.0,
                            guidance=None,
                            encoder_hidden_states=denoising_cond_dict['prompt_embeds'],
                            txt_ids=denoising_cond_dict['text_ids'],
                            img_ids=latent_image_ids,
                            return_dict=False,
                        )[0]
                        model_pred = model_pred[:, :packed_noisy_model_input.size(1)]
                        model_pred = _unpack_latents(model_pred, noisy_image.shape[2], noisy_image.shape[3])

            generated_image = (noisy_image - sigmas_d * model_pred).to(noisy_image.dtype)

            with torch.no_grad():
                clipcond = self.clip.encode_text(denoising_dict["caption"])

            if COMPUTE_GENERATOR_GRADIENT:
                generator_data_dict = {
                    "image": generated_image,
                    "cond": denoising_cond_dict,
                    "uncond": uncond_dict,
                    "real_train_dict": None,
                }
                self.guidance_model.requires_grad_(False)
                generator_loss_dict, generator_log_dict = self.guidance_model(
                    generator_turn=True,
                    guidance_turn=False,
                    generator_data_dict=generator_data_dict
                )
                with torch.cuda.amp.autocast(enabled=True, dtype=torch.float32):
                    imgres = self.differentiable_decode_first_stage(generated_image.float())
                with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                    fake_g_pred = self.net_d(imgres.float(), clipcond, ori_image.float())
            else:
                generator_loss_dict = {}
                generator_log_dict = {}
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=True, dtype=torch.float32):
                        imgres = self.differentiable_decode_first_stage(generated_image.float())
                    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                        fake_g_pred = self.net_d(imgres.float(), clipcond, ori_image.float())

            l_g_gan = self.gan_weight * self.cri_gan(
                        fake_g_pred, True, is_disc=False, keepdim=True
                    )
            # time weighting: (1 - sigma)^2 vanishes for 1-NFE (sigma=1); use uniform weight instead
            timew = (1 - sigmas) ** 2
            if self.num_denoising_step == 1:
                timew = torch.ones_like(timew)
            generator_loss_dict['l_g_gan'] = (l_g_gan * timew).mean()

            generator_log_dict["guidance_data_dict"] = {
                "image": generated_image.detach(),
                "cond": denoising_cond_dict,
                "uncond": uncond_dict,
            }
            generator_log_dict['denoising_timestep'] = timesteps
            generator_log_dict['denoising_sigmas'] = sigmas

            generator_loss = 0.0
            if COMPUTE_GENERATOR_GRADIENT:
                generator_loss += generator_loss_dict["loss_dm"]
                generator_loss += (timew * l_g_gan).mean()
                generator_loss += isg_guidance_loss

                generator_loss.backward()
                self.model.clip_grad_norm_(1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.optimizer_guidance.zero_grad()

                if self.ida_w != 1.0:
                    with torch.no_grad():
                        target_model_named_parm_dict = dict(self.guidance_model.fake_unet.named_parameters())
                        for name_A, param_A in self.model.named_parameters():
                            param_B = target_model_named_parm_dict[name_A]
                            if param_A.requires_grad:
                                param_B.data.mul_(self.ida_w).add_(param_A.data, alpha=1 - self.ida_w)

            self.lr_scheduler.step()

            self.guidance_model.requires_grad_(True)
            self.guidance_model.real_unet.requires_grad_(False)
            guidance_loss_dict, guidance_log_dict = self.guidance_model(
                generator_turn=False,
                guidance_turn=True,
                guidance_data_dict=generator_log_dict['guidance_data_dict']
            )
            guidance_loss = 0
            guidance_loss += guidance_loss_dict["loss_fake_mean"]

            guidance_loss.backward()
            self.guidance_model.clip_grad_norm_(1.0)
            self.optimizer_guidance.step()
            self.optimizer.zero_grad()
            self.optimizer_guidance.zero_grad()
            self.guidance_lr_scheduler.step()

            # train discriminator
            d_loss_dict = {}
            gt = ori_image
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                real_d_pred, _ref, _fea = self.net_d(
                    gt, clipcond, ori_image, return_ref=True
                )
                l_d_real = self.cri_gan(real_d_pred, True, is_disc=True, keepdim=True)
                l_d_real = torch.mean(l_d_real * timew)
                d_loss_dict["l_d_real"] = l_d_real
                d_loss_dict["out_d_real"] = torch.mean(real_d_pred.detach())
                l_d_real.backward()

                fake_d_pred = self.net_d(imgres.detach(), clipcond, ori_image)
                l_d_fake = self.cri_gan(fake_d_pred, False, is_disc=True, keepdim=True)
                l_d_fake = torch.mean(l_d_fake * timew)
                d_loss_dict["l_d_fake"] = l_d_fake
                d_loss_dict["out_d_fake"] = torch.mean(fake_d_pred.detach())
                l_d_fake.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.net_d.module.heads.parameters(), 1.0
                )
                self.optimizer_d.step()
                self.optimizer_d.zero_grad()
                self.d_lr_scheduler.step()

            torch.cuda.synchronize()
            dist.barrier()

            iter_end_time = time.time()
            iter_time = iter_end_time - iter_begin_time
            iter_begin_time = iter_end_time
            iter_time_list.append(iter_time)
            if len(iter_time_list) > 100:
                _ = iter_time_list.pop(0)

            # save tensors
            self.image_logger_save_dir = self.save_path
            if current_iter % 15 == 0 and self.rank == 0:
                with torch.no_grad():
                    batchid = 0
                    model_pred_img = self.differentiable_decode_first_stage(generated_image.to(self.weight_dtype))
                    clean_img = self.differentiable_decode_first_stage(clean_image.to(self.weight_dtype))
                    x_start_img = self.differentiable_decode_first_stage(denoising_dict['image'].to(self.weight_dtype).cuda())
                    if COMPUTE_GENERATOR_GRADIENT:
                        dmtrain_pred_real_image = self.differentiable_decode_first_stage(generator_log_dict['dmtrain_pred_real_image'].to(self.weight_dtype).cuda())
                        dmtrain_pred_fake_image = self.differentiable_decode_first_stage(generator_log_dict['dmtrain_pred_fake_image'].to(self.weight_dtype).cuda())
                        target_x_prev_img = self.differentiable_decode_first_stage(target_x_prev.to(self.weight_dtype).cuda())
                        generated_x_prev_img = self.differentiable_decode_first_stage(generated_x_prev.to(self.weight_dtype).cuda())
                    faketrain_x0_pred = self.differentiable_decode_first_stage(guidance_log_dict['faketrain_x0_pred'].to(self.weight_dtype))
                    print(f"save image {denoising_dict['caption'][batchid]}")
                    if COMPUTE_GENERATOR_GRADIENT:
                        save_model_pred_img, save_clean_img, save_x_start_img, save_dmtrain_pred_real_image, save_dmtrain_pred_fake_image, save_faketrain_x0_pred, save_target_x_prev_img, save_generated_x_prev_img = \
                            model_pred_img[[batchid]].float(), clean_img[[batchid]].float(), x_start_img[[batchid]].float(), dmtrain_pred_real_image[[batchid]].float(), dmtrain_pred_fake_image[[batchid]].float(), faketrain_x0_pred[[batchid]].float(), target_x_prev_img[[batchid]].float(), generated_x_prev_img[[batchid]].float()
                    else:
                        save_model_pred_img, save_clean_img, save_x_start_img, save_faketrain_x0_pred = \
                            model_pred_img[[batchid]].float(), clean_img[[batchid]].float(), x_start_img[[batchid]].float(), faketrain_x0_pred[[batchid]].float()
                    th2np = lambda x: x[batchid].detach().permute(1, 2, 0).cpu().numpy()
                    np2save = lambda x: ((x + 1).clip(0, 2) / 2. * 255).astype(np.uint8)
                    res = []
                    if COMPUTE_GENERATOR_GRADIENT:
                        for item in [save_model_pred_img, save_clean_img, save_x_start_img, save_dmtrain_pred_real_image, save_dmtrain_pred_fake_image, save_faketrain_x0_pred, save_target_x_prev_img, save_generated_x_prev_img]:
                            res.append(np2save(th2np(item)))
                    else:
                        for item in [save_model_pred_img, save_clean_img, save_x_start_img, save_faketrain_x0_pred]:
                            res.append(np2save(th2np(item)))
                    os.makedirs(os.path.join(self.image_logger_save_dir, 'image_log'), exist_ok=True)
                    tpath = os.path.join(self.image_logger_save_dir, 'image_log', 'image_log-%d-%d.jpg' % (current_iter, generator_log_dict['denoising_timestep'][0].cpu().item()))
                    print('log img save', tpath)
                    res = np.concatenate(res, axis=1)
                    Image.fromarray(res).save(tpath)

            if current_iter % 15 == 0 and self.rank == 0:
                if COMPUTE_GENERATOR_GRADIENT:
                    print(
                        "iter {}/{}, generator_loss: {}, loss_dm: {}, isg_guidance_loss: {}, guidance_loss: {}, loss_fake_mean: {}, l_g_gan: {}, l_d_real: {}, l_d_fake: {}, lr: {}, guidance_lr: {}, iter time avg: {}, iter time: {}".format(
                            current_iter,
                            self.num_total_iters,
                            generator_loss,
                            generator_loss_dict["loss_dm"].mean().detach().cpu().item(),
                            isg_guidance_loss,
                            guidance_loss,
                            guidance_loss_dict["loss_fake_mean"],
                            float(generator_loss_dict["l_g_gan"].detach().cpu()),
                            float(d_loss_dict["l_d_real"].detach().cpu()),
                            float(d_loss_dict["l_d_fake"].detach().cpu()),
                            self.optimizer.param_groups[0]["lr"],
                            self.optimizer_guidance.param_groups[0]["lr"],
                            sum(iter_time_list) / len(iter_time_list),
                            iter_time,
                        )
                    )
                else:
                    print(
                        "iter {}/{}, generator_loss: {}, guidance_loss: {}, loss_fake_mean: {}, l_g_gan: {}, l_d_real: {}, l_d_fake: {}, lr: {}, guidance_lr: {}, iter time avg: {}, iter time: {}".format(
                            current_iter,
                            self.num_total_iters,
                            generator_loss,
                            guidance_loss,
                            guidance_loss_dict["loss_fake_mean"],
                            float(generator_loss_dict["l_g_gan"].detach().cpu()),
                            float(d_loss_dict["l_d_real"].detach().cpu()),
                            float(d_loss_dict["l_d_fake"].detach().cpu()),
                            self.optimizer.param_groups[0]["lr"],
                            self.optimizer_guidance.param_groups[0]["lr"],
                            sum(iter_time_list) / len(iter_time_list),
                            iter_time,
                        )
                    )

            if (current_iter + 1) % self.save_interval == 0:
                self.save(current_iter + 1)

    def get_current_state_dict(self):
        fullstate_save_policy = FullStateDictConfig(
            offload_to_cpu=True, rank0_only=True
        )
        with FSDP.state_dict_type(
            self.model, StateDictType.FULL_STATE_DICT, fullstate_save_policy
        ):
            model_state = self.model.state_dict()
        return model_state

    def save(self, save_iter):
        fullstate_save_policy = FullStateDictConfig(
            offload_to_cpu=True, rank0_only=True
        )
        with FSDP.state_dict_type(
            self.model, StateDictType.FULL_STATE_DICT, fullstate_save_policy
        ):
            model_state = self.model.state_dict()
        with FSDP.state_dict_type(
            self.guidance_model, StateDictType.FULL_STATE_DICT, fullstate_save_policy
        ):
            guidance_model_state = self.guidance_model.state_dict()

        if self.rank == 0:
            model = {"model": model_state}
            guidance = {"guidance_model": guidance_model_state}
            model_save_path = osp.join(
                self.save_path, "ckpt_model_{}.pth".format(save_iter)
            )
            guidance_save_path = osp.join(
                self.save_path, "ckpt_guidance_{}.pth".format(save_iter)
            )
            print("saving checkpoint to {}".format(model_save_path))
            torch.save(model, model_save_path)
            torch.save(guidance, guidance_save_path)
            with open(osp.join(self.save_path, "last_iter"), "w+") as f:
                f.writelines([str(save_iter)])
                f.close()
            print("save done")

        torch.cuda.synchronize()
        dist.barrier()


from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3


class GuidanceModel(nn.Module):
    def __init__(self, fake_unet, real_unet, args, scheduler_path, use_guidance_embed=False):
        super().__init__()
        self.fake_unet = fake_unet
        self.real_unet = real_unet
        self.real_unet = self.real_unet.to(torch.bfloat16)
        self.use_guidance_embed = use_guidance_embed
        # noise scheduler
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            scheduler_path, subfolder="scheduler"
        )
        self.sigmas = torch.flip(self.noise_scheduler.sigmas, dims=[0]).to('cuda')
        self.num_train_timesteps = args.num_train_timesteps
        self.weight_dtype = torch.bfloat16
        self.network_context_manager = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
        sigmas = self.noise_scheduler.sigmas.to(device='cuda', dtype=dtype)
        schedule_timesteps = self.noise_scheduler.timesteps.cuda()
        timesteps = timesteps.cuda()
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def compute_distribution_matching_loss(
        self,
        latents,
        cond,
        uncond=None,
    ):
        original_latents = latents
        batch_size = latents.shape[0]
        with torch.no_grad():
            u = compute_density_for_timestep_sampling(
                    weighting_scheme='logit_normal',
                    batch_size=batch_size,
                    logit_mean=0.0,
                    logit_std=1.0,
                    mode_scale=1.29,
                )
            indices = (u * self.noise_scheduler.config.num_train_timesteps).long()
            timesteps = self.noise_scheduler.timesteps[indices].to(device=latents.device)
            sigmas = self.get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)

            noise = torch.randn_like(latents)
            noisy_image = (1.0 - sigmas) * latents + sigmas * noise

            packed_noisy_model_input = _pack_latents(noisy_image)
            latent_image_ids = _prepare_latent_ids(noisy_image).to('cuda')

            pred_fake_noise = self.fake_unet(
                hidden_states=packed_noisy_model_input.to(self.weight_dtype),
                timestep=timesteps / 1000.0,
                guidance=None,
                encoder_hidden_states=cond['prompt_embeds'].to(self.weight_dtype),
                txt_ids=cond['text_ids'],
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]
            pred_fake_noise = pred_fake_noise[:, :packed_noisy_model_input.size(1)]
            pred_fake_noise = _unpack_latents(pred_fake_noise, noisy_image.shape[2], noisy_image.shape[3])
            pred_fake_image = (noisy_image - sigmas * pred_fake_noise).to(noisy_image.dtype)

            pred_real_noise = self.real_unet(
                hidden_states=packed_noisy_model_input.to(self.weight_dtype),
                timestep=timesteps / 1000.0,
                guidance=None,
                encoder_hidden_states=cond['prompt_embeds'].to(self.weight_dtype),
                txt_ids=cond['text_ids'],
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]
            pred_real_noise = pred_real_noise[:, :packed_noisy_model_input.size(1)]
            pred_real_noise = _unpack_latents(pred_real_noise, noisy_image.shape[2], noisy_image.shape[3])
            pred_real_image = (noisy_image - sigmas * pred_real_noise).to(noisy_image.dtype)

            p_real = (latents - pred_real_image)
            p_fake = (latents - pred_fake_image)

            grad = (p_real - p_fake) / torch.abs(p_real).mean(dim=[1, 2, 3], keepdim=True)
            grad = torch.nan_to_num(grad)

        loss = 0.5 * F.mse_loss(original_latents.float(), (original_latents - grad).detach().float(), reduction="mean")

        loss_dict = {"loss_dm": loss}
        dm_log_dict = {
            "dmtrain_noisy_latents": noisy_image.detach().float(),
            "dmtrain_pred_real_image": pred_real_image.detach().float(),
            "dmtrain_pred_fake_image": pred_fake_image.detach().float(),
            "dmtrain_grad": grad.detach().float(),
            "dmtrain_gradient_norm": torch.norm(grad).item()
        }
        return loss_dict, dm_log_dict

    def compute_loss_fake(
        self,
        latents,
        cond,
        uncond=None,
    ):
        latents = latents.detach()
        batch_size = latents.shape[0]
        u = compute_density_for_timestep_sampling(
                weighting_scheme='logit_normal',
                batch_size=batch_size,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )
        indices = (u * self.noise_scheduler.config.num_train_timesteps).long()
        timesteps = self.noise_scheduler.timesteps[indices].to(device=latents.device)
        sigmas = self.get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)

        noise = torch.randn_like(latents)
        noisy_image = (1.0 - sigmas) * latents + sigmas * noise
        weighting = compute_loss_weighting_for_sd3(weighting_scheme='logit_normal', sigmas=sigmas)

        packed_noisy_model_input = _pack_latents(noisy_image)
        latent_image_ids = _prepare_latent_ids(noisy_image).to('cuda')

        pred_fake_noise = self.fake_unet(
            hidden_states=packed_noisy_model_input.to(self.weight_dtype),
            timestep=timesteps / 1000.0,
            guidance=None,
            encoder_hidden_states=cond['prompt_embeds'].to(self.weight_dtype),
            txt_ids=cond['text_ids'],
            img_ids=latent_image_ids,
            return_dict=False,
        )[0]
        pred_fake_noise = pred_fake_noise[:, :packed_noisy_model_input.size(1)]
        pred_fake_noise = _unpack_latents(pred_fake_noise, noisy_image.shape[2], noisy_image.shape[3])

        pred_fake_noise = pred_fake_noise.float()
        target = noise - latents
        loss_fake = torch.mean(
            (weighting.float() * (pred_fake_noise - target.float()) ** 2).reshape(target.shape[0], -1),
            1,
        )
        loss_fake = loss_fake.mean()

        fake_x0_pred = (noisy_image - sigmas * pred_fake_noise).to(noisy_image.dtype)

        loss_dict = {"loss_fake_mean": loss_fake}
        fake_log_dict = {
            "faketrain_latents": latents.detach().float(),
            "faketrain_noisy_latents": noisy_image.detach().float(),
            "faketrain_x0_pred": fake_x0_pred.detach().float()
        }
        return loss_dict, fake_log_dict

    def generator_forward(self, image, cond, uncond):
        loss_dict = {}
        log_dict = {}
        dm_dict, dm_log_dict = self.compute_distribution_matching_loss(image, cond, uncond)
        loss_dict.update(dm_dict)
        log_dict.update(dm_log_dict)
        return loss_dict, log_dict

    def guidance_forward(self, image, cond, uncond):
        fake_dict, fake_log_dict = self.compute_loss_fake(image, cond, uncond)
        loss_dict = fake_dict
        log_dict = fake_log_dict
        return loss_dict, log_dict

    def forward(
        self,
        generator_turn=False,
        guidance_turn=False,
        generator_data_dict=None,
        guidance_data_dict=None
    ):
        if generator_turn:
            loss_dict, log_dict = self.generator_forward(
                image=generator_data_dict["image"],
                cond=generator_data_dict["cond"],
                uncond=generator_data_dict["uncond"]
            )
        elif guidance_turn:
            loss_dict, log_dict = self.guidance_forward(
                image=guidance_data_dict["image"],
                cond=guidance_data_dict["cond"],
                uncond=guidance_data_dict["uncond"],
            )
        else:
            raise NotImplementedError
        return loss_dict, log_dict
<div align="center">

# No Critic, Real Data: Reference-Informed Few-Step Diffusion Distillation

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/XXXX.XXXXX)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://your-project-page.github.io/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

**Yiwei Xie**¹, **Bahetiyaer Bare**², **Wansen Feng**²

¹ Huazhong University of Science and Technology &nbsp;&nbsp; ² Vivo

</div>

## 📖 Abstract

Few-step distillation accelerates diffusion and flow sampling, yet teacher matching alone inherits systematic teacher bias, whereas real-data adversarial critics introduce minimax instability. Non-adversarial statistical matching avoids discriminators by comparing unpaired feature marginals, but cannot restore prompt-paired conditional errors. We introduce *Reference-Informed Non-adversarial Few-step Distillation* (**RINFD**), a critic-free framework that supervises student clean predictions across two complementary real-data scopes. At the instance level, Teacher-to-Data restoration (**T2D**) pairs real latents with matched-guidance teacher reconstructions and regresses remaining zero-mean structural residuals along noisy bridge queries to correct conditional bias without overshoot. At the distribution level, Frequency-sensitive Sliced Wasserstein Distillation (**FD-SWD**) aligns multi-scale frequency-band patch marginals to anchor global color balance and fine texture statistics left unconstrained by T2D. Experiments demonstrate that RINFD achieves leading performance across SDXL, SD3.5 Large, and FLUX.1-dev, especially in human preference and compositional fidelity.

<p align="center">
  <img src="assets/framework.png" width="90%" alt="Overview of RINFD">
</p>
<p align="center">
  <em><b>Overview of RINFD.</b> Built on teacher-guided DMD and ISG without an adversarial critic, RINFD grounds student clean predictions in real data across two complementary scopes: <b>(a)</b> T2D constructs matched-reference reconstruction–observation pairs and regresses remaining zero-DC displacements along noisy bridge queries, <b>(b)</b> transferring detached instance-level corrections to student predictions alongside online generator tracking, while <b>(c)</b> FD-SWD aligns multi-scale, frequency-sensitive endpoint patch statistics with real latents. Post-burn-in function-space LoRA tail merging consolidates the student into a single 4-step generator with zero inference overhead.</em>
</p>

> See [SOTA_MODIFICATIONS_AND_PIPELINE.md](SOTA_MODIFICATIONS_AND_PIPELINE.md) for detailed documentation of the matched-guidance Zero-DC T2D formulation, SNR weighting, and automatic 5-node Polyak–Ruppert ergodic checkpoint saving (`ckpt_model_swa5.pth`).

## 📋 Contents

- [📖 Abstract](#-abstract)
- [📁 Project Structure](#-project-structure)
- [🛠 Installation](#-installation)
- [📦 Data Preparation](#-data-preparation)
- [🏋 Training](#-training)
  - [SDXL](#sdxl)
  - [SD35 L](#sd35-l)
  - [FLUX.1 dev](#flux1-dev)
- [🚀 Inference](#-inference)
  - [SDXL](#sdxl-1)
  - [SD35 L](#sd35-l-1)
  - [FLUX.1 dev](#flux1-dev-1)
- [📊 Evaluation](#-evaluation)
  - [COCO-5K](#coco-5k)
  - [GenEval Benchmark](#geneval-benchmark)
  - [CFM Evaluation](#cfm-evaluation)
- [📈 Results](#-results)
  - [Qualitative Comparisons](#qualitative-comparisons)
  - [Quantitative Comparisons](#quantitative-comparisons)
- [📝 Citation](#-citation)
- [📄 License & 🙏 Acknowledgements](#-license---acknowledgements)

## 📁 Project Structure

```text
fewstepdistillation/
├── assets/                                  # Framework diagram & 4-step qualitative comparisons
│   ├── framework.png                        # Overview of RINFD (T2D + FD-SWD)
│   ├── qualitative_flow.png                 # 4-NFE comparisons on SD3.5 Large & FLUX.1-dev
│   ├── qualitative_sdxl.png                 # 4-NFE comparisons on SDXL
│   ├── qualitative_sdxl_ablation.png        # Component ablation on SDXL (Base / T2D / FD-SWD / Ours)
│   └── qualitative_flow_more.png            # Additional SD3.5 Large & FLUX.1-dev comparisons
├── Train/                                   # Training & 4-step inference codebase
│   ├── configs/{sdxl,SD35,FLUX}/            # 4-GPU, 2-GPU & ablation YAML configs
│   ├── exp_{sdxl,sd35,flux}/                # Launch scripts & FLUX no-guidance converter
│   ├── scripts_{sdxl,sd35,flux}/            # Unified 4-NFE inference (COCO-5K & GenEval)
│   ├── senseflow/trainer/rinfd/             # SOTA RINFD trainers (auto-saves ckpt_model_swa5.pth)
│   ├── torch_utils/                         # Distributed & custom CUDA utilities
│   └── main_trainer_*_rinfd.py              # Training entrypoints for SDXL / SD3.5L / FLUX.1-dev
├── Eval/                                    # Evaluation & T2D diagnostic suite
│   ├── eval.py                              # COCO-5K evaluation (CLIP, HPSv2, PickScore, ImageReward)
│   ├── eval_cfm.py                          # CFM perceptual color-fidelity evaluation
│   ├── diag_t2d_heldout_bridge.py           # Held-out bridge displacement diagnostic
│   ├── diag_t2d_student_query.py            # Student-query correction diagnostic
│   └── {CFM,HPSv2,cleanfid}/                # Bundled metric toolkits
├── SOTA_MODIFICATIONS_AND_PIPELINE.md       # Detailed SOTA algorithm & train/eval pipeline guide
├── requirements.txt                         # Python dependencies (includes editable -e ./Train)
├── LICENSE                                  # Apache-2.0 License
└── README.md
```

## 🛠 Installation

```bash
# Clone the repository
git clone https://github.com/YiweiXie/fewstepdistillation.git
cd fewstepdistillation

# Create conda environment
conda create -n rinfd python=3.10
conda activate rinfd

# Install dependencies (including editable senseflow package under Train/)
pip install -r requirements.txt
```

Create the FLUX.1-dev transformer without guidance embedding using the bundled converter script (strips `guidance_embedder` tensors and sets `"guidance_embeds": false` in `config.json`):

```bash
cd Train
python exp_flux/convert_flux_no_guidance.py \
    --src /path/to/FLUX.1-dev/transformer \
    --dst exp_flux/flux-wo-guidance-embed/transformer \
    --overwrite
```

## 📦 Data Preparation

Download the required datasets and organize them as follows:

```text
datasets/
├── lmdb_dataset/
│   ├── flux_sd3.5_laion_500k_aesthetic/
│   ├── sdxl_vae_latents_laion_500k_lmdb/
│   └── dataset.json
└── coco2017/
    ├── imgs/
    ├── dataset.json
    └── prompts.pkl
```

## 🏋 Training

At the end of training, every trainer automatically computes and saves the exact 5-node function-space Polyak–Ruppert ergodic averaged Generator LoRA weights directly to **`<save_path>/ckpt_model_swa5.pth`** (as a lightweight block-concatenated rank-`320` LoRA adapter with matched `lora_alpha`, which fuses cleanly into a vanilla 4-NFE backbone during inference).

> All commands below run from `Train/`. For 2-GPU training with equivalent global batch size 8 (`accum=4`), replace `4` with `2` and use the companion `*_2gpu.yaml` config (`sdxl_rinfd_2gpu.yaml`, `sd35_large_rinfd_2gpu.yaml`, `flux_rinfd_2gpu.yaml`).

### SDXL

```bash
sh exp_sdxl/train_sdxl_rinfd.sh \
    1 4 \
    configs/sdxl/sdxl_rinfd.yaml \
    /path/to/save/sdxl_rinfd
```
*(4 GPUs: `9,000` iters, `save_interval=1500` → auto-merges `[3000, 4500, 6000, 7500, 9000]` into `ckpt_model_swa5.pth`. Ablation configs `sdxl_rinfd_t2d_only.yaml`, `sdxl_rinfd_a0.yaml`, and `sdxl_rinfd_a0_t2d_only.yaml` are provided alongside.)*

### SD35 L

```bash
sh exp_sd35/train_SD35_large_rinfd.sh \
    1 4 \
    configs/SD35/sd35_large_rinfd.yaml \
    /path/to/save/sd35l_rinfd
```
*(4 GPUs: `54,000` iters, `save_interval=3000` → auto-merges `[18000, 27000, 36000, 45000, 54000]` into `ckpt_model_swa5.pth`. Ablation config `sd35_large_rinfd_t2d_only.yaml` is provided alongside.)*

### FLUX.1 dev

```bash
sh exp_flux/train_flux_rinfd.sh \
    1 4 \
    configs/FLUX/flux_rinfd.yaml \
    /path/to/save/flux_rinfd
```
*(4 GPUs: `24,000` iters, `save_interval=2000` → auto-merges `[8000, 12000, 16000, 20000, 24000]` into `ckpt_model_swa5.pth`. Ablation config `flux_rinfd_t2d_only.yaml` is provided alongside.)*

## 🚀 Inference

All three inference scripts auto-detect `lora_rank` and `lora_alpha` from `ckpt_model_swa5.pth` (or from any single `ckpt_model_<iter>.pth`), fuse the adapter into the base model in FP32, and support both single-GPU `python` and multi-GPU `torchrun --nproc_per_node=4`. You can also pass `--benchmark both` to generate `COCO-5K` and `GenEval` images in one run, or pass `--run_dir /path/to/save/...` to dynamically re-merge a custom checkpoint window (`--iters` / `--tail_start_fraction`).

### SDXL

```bash
torchrun --nproc_per_node=4 scripts_sdxl/test_sdxl_rinfd.py \
    --sdxl_ckpt /path/to/stable-diffusion-xl-base-1.0 \
    --checkpoint /path/to/save/sdxl_rinfd/ckpt_model_swa5.pth \
    --benchmark both \
    --prompts_file /path/to/datasets/coco2017/prompts.pkl \
    --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
    --output_dir /path/to/Results/senseflow_img \
    --folder_name sdxl_rinfd \
    --batch_size 8
```

### SD35 L

```bash
torchrun --nproc_per_node=4 scripts_sd35/test_rinfd_sd35_large.py \
    --sd35_ckpt /path/to/stable-diffusion-3.5-large \
    --checkpoint /path/to/save/sd35l_rinfd/ckpt_model_swa5.pth \
    --benchmark both \
    --prompts_file /path/to/datasets/coco2017/prompts.pkl \
    --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
    --output_dir /path/to/Results/senseflow_img \
    --folder_name sd35l_rinfd \
    --batch_size 4
```

### FLUX.1 dev

```bash
torchrun --nproc_per_node=4 scripts_flux/test_flux_finfd.py \
    --flux_wo_guidance_embed exp_flux/flux-wo-guidance-embed \
    --flux_dev /path/to/FLUX.1-dev \
    --checkpoint /path/to/save/flux_rinfd/ckpt_model_swa5.pth \
    --benchmark both \
    --prompts_file /path/to/datasets/coco2017/prompts.pkl \
    --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
    --output_dir /path/to/Results/senseflow_img \
    --folder_name flux_rinfd \
    --batch_size 4
```

## 📊 Evaluation

### COCO-5K

**Step 1: Generate images for evaluation** (add `--benchmark coco5k` if skipping GenEval)

```bash
torchrun --nproc_per_node=4 scripts_sdxl/test_sdxl_rinfd.py \
    --sdxl_ckpt /path/to/stable-diffusion-xl-base-1.0 \
    --checkpoint /path/to/save/sdxl_rinfd/ckpt_model_swa5.pth \
    --benchmark coco5k \
    --prompts_file /path/to/datasets/coco2017/prompts.pkl \
    --start_idx 0 \
    --num_prompts 5000 \
    --output_dir /path/to/Results/senseflow_img \
    --folder_name sdxl_rinfd \
    --batch_size 8
```

**Step 2: Evaluate generated images**

```bash
cd ../Eval
python eval.py \
    --evaluate_model False \
    --clip_score True \
    --compute_image_reward True \
    --hpsv2 True \
    --PickScore True \
    --distilled_dir /path/to/Results/senseflow_img/sdxl_rinfd \
    --captions_dir /path/to/datasets/coco2017/prompts.pkl \
    --total_eval_samples 5000 \
    --output_json eval_result_sdxl_rinfd.json
```

### GenEval Benchmark

**Step 1: Generate GenEval images (`553` prompts × `4` samples = `2,212` PNGs + `metadata.jsonl`)**

Use `--benchmark geneval` (or `--benchmark both`) with any of the three inference scripts above:

```bash
cd Train
# SDXL (replace with scripts_sd35/test_rinfd_sd35_large.py or scripts_flux/test_flux_finfd.py for flow backbones)
torchrun --nproc_per_node=4 scripts_sdxl/test_sdxl_rinfd.py \
    --sdxl_ckpt /path/to/stable-diffusion-xl-base-1.0 \
    --checkpoint /path/to/save/sdxl_rinfd/ckpt_model_swa5.pth \
    --benchmark geneval \
    --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
    --output_dir /path/to/Results/senseflow_img \
    --folder_name sdxl_rinfd
```

**Step 2: Evaluate generated images (native `mmdet` Mask2Former)**

```bash
python /path/to/geneval/evaluation/evaluate_images.py \
    /path/to/Results/senseflow_img/sdxl_rinfd_geneval \
    --outfile /path/to/Results/senseflow_img/results_sdxl_rinfd.jsonl \
    --model-path /path/to/geneval/models

python /path/to/geneval/evaluation/summary_scores.py \
    /path/to/Results/senseflow_img/results_sdxl_rinfd.jsonl
```

### CFM Evaluation

```bash
cd Eval
python eval_cfm.py \
    --image_dir /path/to/Results/senseflow_img/sdxl_rinfd \
    --prompt_file /path/to/datasets/coco2017/prompts.pkl \
    --checkpoint Nineve/CFM_7B \
    --batch_size 8 \
    --output results/cfm_results/sdxl_rinfd.json
```

## 📈 Results

### Qualitative Comparisons

<p align="center">
  <img src="assets/qualitative_flow.png" width="96%" alt="Qualitative comparisons on SD3.5 Large and FLUX.1-dev">
</p>
<p align="center">
  <em><b>4-NFE qualitative comparisons on SD3.5 Large and FLUX.1-dev</b> across prompt adherence, global composition, color rendition, and local texture.</em>
</p>

<p align="center">
  <img src="assets/qualitative_sdxl.png" width="84%" alt="Qualitative comparisons on SDXL">
</p>
<p align="center">
  <em><b>4-NFE qualitative comparisons on SDXL</b> against the 80-step teacher, DMD2, SwD, and SenseFlow under shared prompts and seeds.</em>
</p>

<p align="center">
  <img src="assets/qualitative_sdxl_ablation.png" width="94%" alt="Qualitative component ablation on SDXL">
</p>
<p align="center">
  <em><b>Qualitative component ablation on SDXL.</b> Combining instance-level T2D bridge restoration with distribution-level FD-SWD alignment yields the strongest prompt adherence, lighting, and visual polish.</em>
</p>

<details>
<summary><b>Click to expand: Additional 4-NFE Qualitative Comparisons on SD3.5 Large & FLUX.1-dev</b></summary>
<br>
<p align="center">
  <img src="assets/qualitative_flow_more.png" width="96%" alt="Additional qualitative comparisons on SD3.5 Large and FLUX.1-dev">
</p>
</details>

### Quantitative Comparisons

#### Stable Diffusion XL

| Method | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
|---|---|---|---|---|---|---|---|---|
| SDXL | 80 | 0.3398 | 0.2822 | 21.10 | 0.2858 | 13.03 | 0.5362 | -- |
| LCM-SDXL | 4 | 0.3308 | 0.2730 | 20.84 | 0.1052 | **13.23** | 0.5002 | 6.17 |
| Flash-SDXL | 4 | 0.3236 | 0.2724 | 20.86 | 0.0856 | 13.08 | 0.4702 | 7.17 |
| SDXL-Lightning | 4 | 0.3314 | 0.2818 | 21.31 | 0.2284 | 12.91 | 0.5328 | 5.50 |
| Hyper-SDXL | 4 | 0.3353 | <u>0.2888</u> | 21.32 | 0.4367 | 12.72 | 0.5354 | 4.17 |
| DMD2-SDXL | 4 | **0.3412** | 0.2849 | 21.24 | 0.4533 | 12.34 | **0.5839** | 3.50 |
| SwD-SDXL | 4 | <u>0.3398</u> | 0.2824 | <u>21.41</u> | <u>0.6116</u> | <u>13.12</u> | 0.5650 | <u>2.67</u> |
| SenseFlow | 4 | 0.3394 | 0.2848 | 21.23 | 0.1741 | 12.94 | 0.5463 | 4.67 |
| **RINFD** | 4 | 0.3334 | **0.2924** | **21.71** | **0.6568** | 13.11 | <u>0.5830</u> | **2.17** |

#### Stable Diffusion 3.5 Large

| Method | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
|---|---|---|---|---|---|---|---|---|
| SD 3.5 | 80 | 0.3334 | 0.2901 | 21.71 | 0.9408 | 13.13 | 0.7069 | -- |
| SD 3.5 Turbo | 4 | 0.3284 | 0.2826 | 21.57 | 0.7748 | <u>13.14</u> | 0.6845 | 3.67 |
| SwD-SD 3.5 | 4 | **0.3348** | <u>0.2911</u> | **21.78** | **1.0235** | 13.06 | <u>0.7215</u> | **1.67** |
| SenseFlow | 4 | <u>0.3329</u> | **0.2927** | 21.69 | 0.9671 | 12.86 | 0.6988 | 2.67 |
| **RINFD** | 4 | 0.3318 | 0.2900 | <u>21.73</u> | <u>0.9951</u> | **13.16** | **0.7336** | <u>2.00</u> |

#### FLUX.1-dev

| Method | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
|---|---|---|---|---|---|---|---|---|
| FLUX.1-dev | 50 | 0.3264 | 0.2937 | 22.02 | 0.9245 | 12.90 | 0.6658 | -- |
| FLUX.1-schnell | 4 | **0.3328** | 0.2886 | 21.39 | 0.6952 | 12.83 | 0.6436 | 4.33 |
| Hyper-FLUX | 4 | 0.3262 | 0.2886 | 21.95 | <u>0.9240</u> | 12.92 | 0.6699 | 3.50 |
| FLUX-Turbo-Alpha | 4 | 0.3264 | 0.2843 | 21.85 | 0.8553 | **13.08** | 0.6162 | 4.67 |
| SwD-FLUX | 4 | 0.3275 | **0.2940** | <u>21.96</u> | 0.9195 | 9.75 | <u>0.6737</u> | <u>2.83</u> |
| SenseFlow | 4 | 0.3267 | 0.2935 | **21.98** | 0.8759 | <u>12.97</u> | 0.6420 | 3.17 |
| **RINFD** | 4 | <u>0.3324</u> | <u>0.2939</u> | 21.93 | **0.9935** | 12.91 | **0.7024** | **2.33** |

*Four-step comparisons on COCO-5K and GenEval. Teachers serve as references and are excluded from ranking. Avg. Rank averages competition ranks over all six metrics within each backbone block (ties receive the same rank). **Bold**/<u>Underline</u>: best/second-best four-step student per block.*

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{xie2026rinfd,
  title={No Critic, Real Data: Reference-Informed Few-Step Diffusion Distillation},
  author={Yiwei Xie and Bahetiyaer Bare and Wansen Feng},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

## 📄 License ＆ 🙏 Acknowledgements

This project is licensed under the Apache-2.0 License - see the [LICENSE](LICENSE) file for details.
This work is built upon the following excellent projects:

- [SenseFlow](https://github.com/XingtongGe/SenseFlow/tree/main)
- [GenEval](https://github.com/djghosh13/geneval)
- [Stable Diffusion XL](https://github.com/Stability-AI/generative-models)
- [Stable Diffusion 3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)
- [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)

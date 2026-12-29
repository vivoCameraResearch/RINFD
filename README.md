<div align="center">

# No Critic, Real Data: Reference-Informed Few-Step Diffusion Distillation

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/XXXX.XXXXX)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://your-project-page.github.io/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/INF01/RINFD)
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

## 📋 Contents

- [No Critic, Real Data: Reference-Informed Few-Step Diffusion Distillation](#no-critic-real-data-reference-informed-few-step-diffusion-distillation)
  - [📖 Abstract](#-abstract)
  - [📋 Contents](#-contents)
  - [📁 Project Structure](#-project-structure)
  - [🤗 Pretrained Models](#-pretrained-models)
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
      - [Stable Diffusion XL](#stable-diffusion-xl)
      - [Stable Diffusion 3.5 Large](#stable-diffusion-35-large)
      - [FLUX.1-dev](#flux1-dev-2)
  - [📝 Citation](#-citation)
  - [📄 License ＆ 🙏 Acknowledgements](#-license---acknowledgements)

## 📁 Project Structure

```text
fewstepdistillation/
├── assets/                  # Framework & qualitative comparison figures
├── Train/                   # Training & 4-step inference
│   ├── configs/             # YAML configs (SDXL, SD3.5 Large, FLUX.1-dev)
│   ├── exp_*/               # Distributed training launch scripts
│   ├── scripts_*/           # 4-step inference scripts (COCO-5K & GenEval)
│   └── senseflow/           # Core RINFD trainers, models, and datasets
├── Eval/                    # Evaluation
├── requirements.txt
├── LICENSE
└── README.md
```

## 🤗 Pretrained Models

Pretrained 4-step RINFD LoRA checkpoints (`ckpt_model_swa5.pth`) are hosted on [Hugging Face](https://huggingface.co/INF01/RINFD):

| Model | Base Backbone | NFE | Checkpoint |
|---|---|---|---|
| **RINFD-SDXL** | [Stable Diffusion XL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | 4 | [🤗 `sdxl_rinfd`](https://huggingface.co/INF01/RINFD/tree/main/sdxl_rinfd) |
| **RINFD-SD3.5-Large** | [Stable Diffusion 3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) | 4 | [🤗 `sd35l_rinfd`](https://huggingface.co/INF01/RINFD/tree/main/sd35l_rinfd) |
| **RINFD-FLUX.1-dev** | [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 4 | [🤗 `flux_rinfd`](https://huggingface.co/INF01/RINFD/tree/main/flux_rinfd) |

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
│   ├── laion_500k_aesthetic/
│   ├── sdxl_vae_latents_laion_500k_lmdb/
│   └── dataset.json
└── coco2017/
    ├── imgs/
    ├── dataset.json
    └── prompts.pkl
```

## 🏋 Training

Run from `Train/`. Training automatically saves the final checkpoint to `<save_path>/ckpt_model_swa5.pth`.

### SDXL

```bash
sh exp_sdxl/train_sdxl_rinfd.sh \
    1 4 \
    configs/sdxl/sdxl_rinfd.yaml \
    /path/to/save/sdxl_rinfd
```

### SD35 L

```bash
sh exp_sd35/train_SD35_large_rinfd.sh \
    1 4 \
    configs/SD35/sd35_large_rinfd.yaml \
    /path/to/save/sd35l_rinfd
```

### FLUX.1 dev

```bash
sh exp_flux/train_flux_rinfd.sh \
    1 4 \
    configs/FLUX/flux_rinfd.yaml \
    /path/to/save/flux_rinfd
```

## 🚀 Inference

Run from `Train/` to generate `COCO-5K` and `GenEval` benchmarks (`--benchmark coco5k | geneval | both`).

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
    --batch_size 4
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

**Step 1: Generate GenEval images**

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
  <em><b>4-NFE qualitative comparisons on SD3.5 Large and FLUX.1-dev.</b></em>
</p>

<p align="center">
  <img src="assets/qualitative_sdxl.png" width="84%" alt="Qualitative comparisons on SDXL">
</p>
<p align="center">
  <em><b>4-NFE qualitative comparisons on SDXL</b> against the 80-step teacher, DMD2, SwD, and SenseFlow under shared prompts and seeds.</em>
</p>

<!-- <p align="center">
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
</details> -->

### Quantitative Comparisons

#### Stable Diffusion XL

| Method | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
|---|---|---|---|---|---|---|---|---|
| SDXL | 80 | 0.3398 | 0.2822 | 21.10 | 0.2858 | 13.03 | 0.5362 | -- |
| LCM-SDXL | 4 | 0.3308 | 0.2730 | 20.84 | 0.1052 | **13.23** | 0.5002 | 6.17 |
| Flash-SDXL | 4 | 0.3236 | 0.2724 | 20.86 | 0.0856 | 13.08 | 0.4702 | 7.17 |
| SDXL-Lightning | 4 | 0.3314 | 0.2818 | 21.31 | 0.2284 | 12.91 | 0.5328 | 5.50 |
| Hyper-SDXL | 4 | 0.3353 | <ins>0.2888</ins> | 21.32 | 0.4367 | 12.72 | 0.5354 | 4.17 |
| DMD2-SDXL | 4 | **0.3412** | 0.2849 | 21.24 | 0.4533 | 12.34 | **0.5839** | 3.50 |
| SwD-SDXL | 4 | <ins>0.3398</ins> | 0.2824 | <ins>21.41</ins> | <ins>0.6116</ins> | <ins>13.12</ins> | 0.5650 | <ins>2.67</ins> |
| SenseFlow | 4 | 0.3394 | 0.2848 | 21.23 | 0.1741 | 12.94 | 0.5463 | 4.67 |
| **RINFD** | 4 | 0.3334 | **0.2924** | **21.71** | **0.6568** | 13.11 | <ins>0.5830</ins> | **2.17** |

#### Stable Diffusion 3.5 Large

| Method | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
|---|---|---|---|---|---|---|---|---|
| SD 3.5 | 80 | 0.3334 | 0.2901 | 21.71 | 0.9408 | 13.13 | 0.7069 | -- |
| SD 3.5 Turbo | 4 | 0.3284 | 0.2826 | 21.57 | 0.7748 | <ins>13.14</ins> | 0.6845 | 3.67 |
| SwD-SD 3.5 | 4 | **0.3348** | <ins>0.2911</ins> | **21.78** | **1.0235** | 13.06 | <ins>0.7215</ins> | **1.67** |
| SenseFlow | 4 | <ins>0.3329</ins> | **0.2927** | 21.69 | 0.9671 | 12.86 | 0.6988 | 2.67 |
| **RINFD** | 4 | 0.3318 | 0.2900 | <ins>21.73</ins> | <ins>0.9951</ins> | **13.16** | **0.7336** | <ins>2.00</ins> |

#### FLUX.1-dev

| Method | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
|---|---|---|---|---|---|---|---|---|
| FLUX.1-dev | 50 | 0.3264 | 0.2937 | 22.02 | 0.9245 | 12.90 | 0.6658 | -- |
| FLUX.1-schnell | 4 | **0.3328** | 0.2886 | 21.39 | 0.6952 | 12.83 | 0.6436 | 4.33 |
| Hyper-FLUX | 4 | 0.3262 | 0.2886 | 21.95 | <ins>0.9240</ins> | 12.92 | 0.6699 | 3.50 |
| FLUX-Turbo-Alpha | 4 | 0.3264 | 0.2843 | 21.85 | 0.8553 | **13.08** | 0.6162 | 4.67 |
| SwD-FLUX | 4 | 0.3275 | **0.2940** | <ins>21.96</ins> | 0.9195 | 9.75 | <ins>0.6737</ins> | <ins>2.83</ins> |
| SenseFlow | 4 | 0.3267 | 0.2935 | **21.98** | 0.8759 | <ins>12.97</ins> | 0.6420 | 3.17 |
| **RINFD** | 4 | <ins>0.3324</ins> | <ins>0.2939</ins> | 21.93 | **0.9935** | 12.91 | **0.7024** | **2.33** |

*Four-step comparisons on COCO-5K and GenEval. Teachers serve as references and are excluded from ranking. Avg. Rank averages competition ranks over all six metrics within each backbone block (ties receive the same rank). **Bold**/<ins>Underline</ins>: best/second-best four-step student per block.*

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

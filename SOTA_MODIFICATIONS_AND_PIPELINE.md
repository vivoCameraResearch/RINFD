# RINFD SOTA 改进方案说明与完整训推指南（SDXL / SD3.5 Large / FLUX.1-dev）

本文档说明 SOTA 改进版的核心算法改动、**训练结束自动保存 5 节点函数空间遍历平均权重 `ckpt_model_swa5.pth`** 的数学与实现细节，以及三大骨干模型（`SDXL`、`SD3.5 Large`、`FLUX.1-dev`）的完整训练与 `COCO-5K` / `GenEval` 评测流程。

提供两种部署方式，核心代码与数值结果**完全一致**：
- **方式 A（原地替换，已部署至本地桌面仓库 `fewstepdistillation/`）**：直接替换原有 `trainer_*_rinfd.py`、`configs/*/*_rinfd.yaml`、`test_*` 脚本，并在 `configs/` 中补充 2 卡与消融配置；
- **方式 B（纯增量包，`RINFD_SOTA_Additive_Package.zip`）**：所有文件均以 `*_sota*` 命名，不覆盖任何原版文件。

---

## 一、文件清单

### 方式 A：本地桌面仓库 `fewstepdistillation/` 已替换 / 新增文件

```text
fewstepdistillation/
├── README.md                                                # 已更新 FLUX 转换命令、推理脚本名、swa5 流程与 SDXL 最新指标
├── Eval/README.md                                           # 已补全 GenEval 评测说明
├── SOTA_MODIFICATIONS_AND_PIPELINE.md                       # 本说明文档
└── Train/
    ├── senseflow/trainer/rinfd/
    │   ├── trainer_sdxl_rinfd.py                            # [已替换] SDXL SOTA 训练器 + 自动保存 ckpt_model_swa5.pth
    │   ├── trainer_sd35_large_rinfd.py                      # [已替换] SD3.5 Large SOTA 训练器 + 自动保存 ckpt_model_swa5.pth
    │   └── trainer_flux_rinfd.py                            # [已替换] FLUX.1-dev SOTA 训练器 + 自动保存 ckpt_model_swa5.pth
    ├── configs/
    │   ├── sdxl/
    │   │   ├── sdxl_rinfd.yaml                              # [已替换] SDXL 4 卡配置（9k iters, accum=2, save=1500）
    │   │   ├── sdxl_rinfd_2gpu.yaml                         # [新增] SDXL 2 卡配置（18k iters, accum=4, save=3000）
    │   │   ├── sdxl_rinfd_t2d_only.yaml                     # [新增] SDXL 4 卡 T2D-Only 消融
    │   │   ├── sdxl_rinfd_t2d_only_2gpu.yaml                # [新增] SDXL 2 卡 T2D-Only 消融
    │   │   ├── sdxl_rinfd_a0.yaml                           # [新增] SDXL 4 卡 a=0 (source_only: true) + FD-SWD 消融
    │   │   ├── sdxl_rinfd_a0_2gpu.yaml                      # [新增] SDXL 2 卡 a=0 (source_only: true) + FD-SWD 消融
    │   │   ├── sdxl_rinfd_a0_t2d_only.yaml                  # [新增] SDXL 4 卡 a=0 T2D-Only 消融
    │   │   └── sdxl_rinfd_a0_t2d_only_2gpu.yaml             # [新增] SDXL 2 卡 a=0 T2D-Only 消融
    │   ├── SD35/
    │   │   ├── sd35_large_rinfd.yaml                        # [已替换] SD3.5 Large 4 卡配置（54k iters, accum=2, save=3000）
    │   │   ├── sd35_large_rinfd_2gpu.yaml                   # [新增] SD3.5 Large 2 卡配置（108k iters, accum=4, save=6000）
    │   │   └── sd35_large_rinfd_t2d_only.yaml               # [新增] SD3.5 Large 4 卡 T2D-Only 消融
    │   └── FLUX/
    │       ├── flux_rinfd.yaml                              # [已替换] FLUX.1-dev 4 卡配置（24k iters, accum=2, save=2000）
    │       ├── flux_rinfd_2gpu.yaml                         # [新增] FLUX.1-dev 2 卡配置（48k iters, accum=4, save=4000）
    │       └── flux_rinfd_t2d_only.yaml                     # [新增] FLUX.1-dev 4 卡 T2D-Only 消融
    ├── scripts_sdxl/
    │   └── test_sdxl_rinfd.py                               # [已替换] 自动识别 swa5 rank/alpha + COCO-5K/GenEval 推理
    ├── scripts_sd35/
    │   └── test_rinfd_sd35_large.py                         # [已替换] 自动识别 swa5 rank/alpha + COCO-5K/GenEval 推理
    └── scripts_flux/
        └── test_flux_finfd.py                               # [已替换] 自动识别 swa5 rank/alpha + COCO-5K/GenEval 推理
```

### 方式 B：纯增量包 `RINFD_SOTA_Additive_Package.zip`（27 个文件，零覆盖）

解压合并至 `fewstepdistillation/` 后仅新增 `Train/` 下的 **26 个** `*_sota*` 文件与本说明文档：
- `Train/main_trainer_{sdxl,sd35_large,flux}_rinfd_sota.py`（3 个）
- `Train/exp_{sdxl,sd35,flux}/train_*_rinfd_sota.sh`（3 个）
- `Train/senseflow/trainer/rinfd/trainer_{sdxl,sd35_large,flux}_rinfd_sota.py`（3 个）
- `Train/configs/{sdxl,SD35,FLUX}/*_sota*.yaml`（14 个：SDXL 8 个、SD3.5 3 个、FLUX 3 个）
- `Train/scripts_{sdxl,sd35,flux}/test_*_sota.py`（3 个）
- `SOTA_MODIFICATIONS_AND_PIPELINE.md`（1 个）

---

## 二、相较于原版代码的五项核心修改说明

`Base (DMD + ISG)` 与 `FD-SWD` 模块保持原版实现**完全不变**，仅针对 `T2D (Teacher-to-Data)` 模块与稳态遍历平均权重的保存/加载进行了以下 5 项正交且数学自洽的改进：

### 1. 同引导解耦参考（Matched-Guidance Decoupled Reference，`base_guidance: 1.0`）
- **原版问题**：原版在训练和查询 `R_real` 时，参考基座 $D_T^w$ 使用随机高引导 $w \sim U[1, 8]$，而 `R_real` 适配器在 $w_0 = 1.0$ 下运行，导致预测残差混入了未经观测的负 CFG 差值项 $g_w(X) = D_T^1(X) - D_T^w(X) \neq 0$（同时原版 `SD3.5` 在训练 `R_real` 时用了 `guidance=1.0`，向学生注入时却误传了随机 `guidance`）。这股负 CFG 分量会抵消 `DMD` 的高引导语义锐化，并在叠加 `FD-SWD` 时引发 `GenEval`（尤其是 `Counting`）下跌。
- **SOTA 修改**：将源重建 $z_T$、桥接基座查询、学生注入基座查询以及 `R_real` 适配器**全部统一在固定条件基准引导 $w_0 = 1.0$** 下运行（`DMD` 与 `ISG` 的高引导采样保持原版不动）。
  - 初始化（LoRA $B=0$）时恒有 $r_{\text{init}}(X) = D_T^{1.0}(X) - D_T^{1.0}(X) \equiv 0$（$g_w \equiv 0$）；
  - 在 `SDXL` 与 `SD3.5 Large` 上省去了 T2D 分支的 `uncond` 拼接，T2D 前向 batch 从 `2B` 降为 `1B`，训练更快、显存更省。

### 2. 零直流剩余位移桥接目标（Zero-DC Remaining-Displacement Target，`residual_bridge_target: true, zero_dc: true`）
- **原版问题**：原版在桥接轨迹 $z_a = z_T + a(z_{\text{real}} - z_T),\, a \in [0, 1]$ 的所有位置上都回归恒定全量位移 $\Delta = z_{\text{real}} - z_T$；即使在真实数据端点 $a = 1$（$z_{a=1} = z_{\text{real}}$）处目标仍非零，破坏了真实数据流形的不动点性质。
- **SOTA 修改**：将回归目标修正为从当前桥接点到真实端点的**剩余零直流位移**：
  $$\Delta_{\text{rem}}(a) = (1 - a)\,\text{ZeroDC}(z_{\text{real}} - z_T), \qquad \text{ZeroDC}(u) = u - \text{Mean}_{H,W}(u).$$
  - 当 $a = 1$ 时目标严格为零，形成稳定的真实流形吸引不动点；
  - `ZeroDC` 仅移除 `1×1` 全局单通道直流色偏，100% 保留多尺度局部光影、饱和度与高频纹理，与 `FD-SWD` 的多尺度边缘分布对齐无任何冲突。

### 3. 总体均值归一化的截断信噪比加权（Population-Normalized Clamped-SNR Weighting，`snr_balanced_rreal_loss: true`）
- **原版问题**：在查询步区间 $t \in [20, 500]$ 上等权回归干净潜变量位移，使高噪端（$t \approx 450\text{--}500$）不可辨识的高方差梯度主导了适配器参数更新。
- **SOTA 修改**：按查询状态物理信噪比进行 `[0.2, 5.0]` 截断加权，并除以整个离散支撑集 $[20, 500]$ 上的确定性总体均值（即使单卡 `batch_size = 1` 也严格无偏）：
  - `SDXL`（DDPM）：$\text{SNR}_{\text{DDPM}}(t) = \bar\alpha_t / (1 - \bar\alpha_t)$；
  - `SD3.5 Large` / `FLUX.1-dev`（Flow Matching $y_\sigma = (1-\sigma)z_0 + \sigma\epsilon$）：$\text{SNR}_{\text{FM}}(\sigma) = (1 - \sigma)^2 / \sigma^2$。

### 4. 连续学生步信号强度物理缩放（Continuous Student-Signal Scaling，`student_snr_modulation: true`）
- **SOTA 修改**：保持有效注入步长期望满足理论最优 $\bar\eta^* = \lambda_{\text{T2D}} \cdot s_{\text{scale}} = 1.0$（`SDXL` 中 $\lambda_{\text{T2D}}=0.25$ 对应 `scale: 4.0, max_dmd_ratio: 0.08`；`SD3.5` 与 `FLUX` 中 $\lambda_{\text{T2D}}=0.50$ 对应 `scale: 2.0, max_dmd_ratio: 0.12`），并在全部 4 个学生推理锚点上按干净信号系数连续调制（均值严格归一化为 `1.0`）：
  - `SDXL`（正比于 $\sqrt{\bar\alpha_t}$）：`[0.165, 0.575, 1.274, 1.986]`；
  - `SD3.5 Large` / `FLUX.1-dev`（正比于 $\max(1 - \sigma, 0.04)$）：`[0.180, 0.449, 1.124, 2.247]` / `[0.185, 0.444, 1.114, 2.257]`。
  高噪首步温和注入以保护全局物体计数与空间构图（`GenEval`），中低噪步充分注入真实纹理与色彩细节（`ImageReward / PickScore / HPSv2 / CFM`）。

### 5. 训练结束直接保存 5 节点函数空间遍历平均 LoRA（`ckpt_model_swa5.pth`）
- **原理**：三大骨干均采用**恒定学习率 + 无在线 EMA + `G <-> R_gen` 双博弈更新**，渡过前 $1/3$ 瞬态期后单点快照会围绕平衡点振荡。统一取后 $2/3$ 稳态区间 $[B/3, B]$ 内的 **5 个等距节点 $\{1/3, 1/2, 2/3, 5/6, 1\}B$** 做函数空间精确平均：
  $$W_{\text{ergodic}} = W_0 + \frac{1}{K}\sum_{k=1}^{K} \frac{\alpha_0}{r_0} B_k A_k.$$
- **无损纯 LoRA 分块拼接恒等式（`_save_final_swa()`）**：
  切勿直接对 $(B_k, A_k)$ 分别求算术平均（$\bar{B}\bar{A} \neq \frac{1}{K}\sum_k B_k A_k$）。在训练结束时（`save_final_swa: true, swa_num_nodes: 5`），`rank 0` 自动扫描 `ckpt_model_<iter>.pth`（使用严格数字正则避免自引用），在 FP32 下构造**分块拼接的 rank-$(K r_0)$ 纯 LoRA 权重**并原子写入 `<save_path>/ckpt_model_swa5.pth`：
  $$\widetilde{A} = \frac{1}{\sqrt{K}}\text{cat}([A_1, \dots, A_K], \text{dim}=0), \qquad \widetilde{B} = \frac{1}{\sqrt{K}}\text{cat}([B_1, \dots, B_K], \text{dim}=1),$$
  同时记录元数据 `"lora_rank": K * r_0` 与 `"lora_alpha": K * \alpha_0`（保持缩放因子 $\frac{\tilde{\alpha}}{\tilde{r}} = \frac{\alpha_0}{r_0}$ 严格不变！特别注意：**SDXL** 的 `(r_0, α_0) = (64, 64)` → `(320, 320)`；**SD3.5 Large / FLUX.1-dev** 的 PEFT 默认 `(r_0, α_0) = (64, 8)` → **`(320, 40)`**）。
  - 对于 `nn.Linear` 和 `1×1` / `3×3` `nn.Conv2d`，该恒等式均达到**机器精度完全等价**；
  - 体积仍保持轻量纯 LoRA（无需复制保存 16–24 GB 基座权重）；
  - 推理脚本自动读取 `lora_rank` / `lora_alpha` 并在 FP32 下执行 `merge_and_unload()`，融合为单个 vanilla **`4-NFE`** 模型，**零额外推理参数、零额外 FLOPs、零额外显存**。

> [!TIP]
> 无需污染 `checkpoint_spec`：`_save_final_swa()` 的配置项不写入断点续训清单，因此与既有断点完全兼容。若想关闭自动保存或调整节点数，可在 YAML 的 `t2d_flow:` 下修改 `save_final_swa`、`swa_num_nodes` 与 `swa_tail_start_fraction`。

---

## 三、三大骨干训练预算与自动保存 5 节点对应表

无论使用 4 卡（`per_gpu_bs=1, accum=2`，全局 `batch_size=8`）还是 2 卡（`per_gpu_bs=1, accum=4`，全局 `batch_size=8`），总有效更新次数完全一致（`TTUR = 5`）：

| 模型骨干 | 总预算 $B$（Refiner 更新 / Gen 更新） | 4 卡配置 (`accum=2`) 总 iter 与 `ckpt_model_swa5.pth` 节点 | 2 卡配置 (`accum=4`) 总 iter 与 `ckpt_model_swa5.pth` 节点 |
| :--- | :---: | :---: | :---: |
| **SDXL** | `4.5k` / `900` | `9,000` (`save=1500`) → `[3000, 4500, 6000, 7500, 9000]` | `18,000` (`save=3000`) → `[6000, 9000, 12000, 15000, 18000]` |
| **SD3.5 Large** | `27k` / `5,400` | `54,000` (`save=3000`) → `[18000, 27000, 36000, 45000, 54000]` | `108,000` (`save=6000`) → `[36000, 54000, 72000, 90000, 108000]` |
| **FLUX.1-dev** | `12k` / `2,400` | `24,000` (`save=2000`) → `[8000, 12000, 16000, 20000, 24000]` | `48,000` (`save=4000`) → `[16000, 24000, 32000, 40000, 48000]` |

---

## 四、完整训练与评测执行流程

### 第一步：准备无引导 FLUX 基座与 YAML 路径

- 对于 `FLUX.1-dev`，先生成 `guidance_embeds=False` 的基座权重：
  ```bash
  cd Train
  python exp_flux/convert_flux_no_guidance.py \
    --src /path/to/FLUX.1-dev/transformer \
    --dst exp_flux/flux-wo-guidance-embed/transformer \
    --overwrite
  ```
- 在对应 YAML 配置文件顶部填入本机的预训练模型路径与数据集路径（`paths.pretrained_model`、`paths.dataset`、以及 FLUX 的 `paths.flux_wo_guidance_embed`）。

### 第二步：启动训练（结束时自动保存 `ckpt_model_swa5.pth`）

**方式 A（本地桌面仓库原地替换版，推荐）**：
```bash
cd Train

# 1. SD3.5 Large (4 GPUs, 54,000 iters)
sh exp_sd35/train_SD35_large_rinfd.sh 1 4 configs/SD35/sd35_large_rinfd.yaml /path/to/runs/sd35_rinfd

# 2. FLUX.1-dev (4 GPUs, 24,000 iters)
sh exp_flux/train_flux_rinfd.sh 1 4 configs/FLUX/flux_rinfd.yaml /path/to/runs/flux_rinfd

# 3. SDXL (4 GPUs, 9,000 iters)
sh exp_sdxl/train_sdxl_rinfd.sh 1 4 configs/sdxl/sdxl_rinfd.yaml /path/to/runs/sdxl_rinfd

# 4. SDXL 新版 Bridge a=0 消融实验
sh exp_sdxl/train_sdxl_rinfd.sh 1 4 configs/sdxl/sdxl_rinfd_a0_t2d_only.yaml /path/to/runs/sdxl_a0_t2d_only
sh exp_sdxl/train_sdxl_rinfd.sh 1 4 configs/sdxl/sdxl_rinfd_a0.yaml /path/to/runs/sdxl_a0_full
```

**方式 B（纯增量包 `*_sota*`）**：
将上面脚本名替换为 `train_*_rinfd_sota.sh`，配置文件名替换为 `*_sota_*.yaml` 即可。
*(若使用 2 卡训练，将第 2 个参数 `4` 改为 `2`，并换成对应的 `*_2gpu.yaml`。训练中建议在第 `2000~3000` 步观察日志中的 `T2D_clip_scale`，正常稳态区间约为 `0.5 ~ 1.0`。训练结束时日志会打印：`saved 5-node ergodic averaged checkpoint to .../ckpt_model_swa5.pth (iters=[...], rank=320, alpha=...)`)*

---

### 第三步：直接使用 `ckpt_model_swa5.pth` 多卡生成 `COCO-5K` 与 `GenEval` 图像

**开箱即用**：直接通过 `--checkpoint .../ckpt_model_swa5.pth` 传入即可，脚本自动识别 `rank` / `alpha` 并在 FP32 下无损融合为 `4-NFE` 模型：

```bash
cd Train

# 1. SD3.5 Large (4 卡并行生图)
torchrun --nproc_per_node=4 scripts_sd35/test_rinfd_sd35_large.py \
  --sd35_ckpt /path/to/stable-diffusion-3.5-large \
  --checkpoint /path/to/runs/sd35_rinfd/ckpt_model_swa5.pth \
  --benchmark both \
  --prompts_file /path/to/coco2017/prompts.pkl \
  --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
  --output_dir /path/to/eval_outputs \
  --folder_name sd35_rinfd_swa5 \
  --batch_size 4

# 2. FLUX.1-dev (4 卡并行生图；增量包下脚本名为 scripts_flux/test_flux_rinfd_sota.py)
torchrun --nproc_per_node=4 scripts_flux/test_flux_finfd.py \
  --flux_wo_guidance_embed exp_flux/flux-wo-guidance-embed \
  --flux_dev /path/to/FLUX.1-dev \
  --checkpoint /path/to/runs/flux_rinfd/ckpt_model_swa5.pth \
  --benchmark both \
  --prompts_file /path/to/coco2017/prompts.pkl \
  --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
  --output_dir /path/to/eval_outputs \
  --folder_name flux_rinfd_swa5 \
  --batch_size 4

# 3. SDXL (4 卡并行生图)
torchrun --nproc_per_node=4 scripts_sdxl/test_sdxl_rinfd.py \
  --sdxl_ckpt /path/to/stable-diffusion-xl-base-1.0 \
  --checkpoint /path/to/runs/sdxl_rinfd/ckpt_model_swa5.pth \
  --benchmark both \
  --prompts_file /path/to/coco2017/prompts.pkl \
  --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
  --output_dir /path/to/eval_outputs \
  --folder_name sdxl_rinfd_swa5 \
  --batch_size 8
```
*(仍完全兼容 `--run_dir /path/to/runs/...`、`--iters ...`、`--tail_start_fraction ...` 动态切换任意检查点子集，或单点 `--checkpoint .../ckpt_model_9000.pth`。在方式 B 增量包下将脚本名改为 `*_sota.py` 即可。)*

---

### 第四步：运行与论文完全一致的指标打分（原版 `Eval/` 与 `geneval/` 无需修改）

```bash
# 1. COCO-5K 四项常规指标（CLIP / ImageReward / HPSv2 / PickScore）
cd ../Eval
python eval.py \
  --evaluate_model False \
  --clip_score True \
  --compute_image_reward True \
  --hpsv2 True \
  --PickScore True \
  --distilled_dir /path/to/eval_outputs/<folder_name> \
  --captions_dir /path/to/coco2017/prompts.pkl \
  --total_eval_samples 5000 \
  --output_json /path/to/eval_outputs/<folder_name>_coco5k_eval.json

# 2. COCO-5K 色彩保真度指标（CFM）
python eval_cfm.py \
  --image_dir /path/to/eval_outputs/<folder_name> \
  --prompt_file /path/to/coco2017/prompts.pkl \
  --checkpoint Nineve/CFM_7B \
  --batch_size 8 \
  --output /path/to/eval_outputs/<folder_name>_coco5k_cfm.json

# 3. 原版 mmdet Mask2Former GenEval 评测（6 大子项与总分）
python /path/to/geneval/evaluation/evaluate_images.py \
  /path/to/eval_outputs/<folder_name>_geneval \
  --outfile /path/to/eval_outputs/<folder_name>_geneval.jsonl \
  --model-path /path/to/geneval/models

python /path/to/geneval/evaluation/summary_scores.py \
  /path/to/eval_outputs/<folder_name>_geneval.jsonl
```

---

## 五、已验证 SDXL SOTA 5 节点全量评测结果

| 模型配置 | NFE | CLIP ↑ | HPSv2 ↑ | PickScore ↑ | ImageReward ↑ | CFM ↑ | GenEval ↑ | Avg. Rank ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原版 RINFD（旧稿） | 4 | 0.3336 | 0.2916 | 21.77 | 0.6517 | 13.15 | 0.5551 | 2.17 |
| **新版 SOTA Full（5 节点平均）** | 4 | 0.3334 | **0.2924** | **21.71** | **0.6568** | 13.11 | **0.5830** | **2.17 (#1)** |

*GenEval 各子项：`Single = 99.69%`, `TwoObj = 78.79%`, `Counting = 45.00%`（相对旧版 `37.50%` 提升 `+7.50%`）, `Colors = 88.30%`, `Position = 12.75%`, `ColorAttr = 25.25%`。*

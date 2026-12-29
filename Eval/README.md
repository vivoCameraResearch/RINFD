## COCO-5K评估
eval.py在实际使用时需要对配置进行一些修改，使用本地下载好的模型权重

line 130 ==> CLIP Score
    clip_model_path = "/path/to/utils/clip-ViT-B-32/0_CLIPModel"

line 197-line 200 ==> PickScore
    proc = AutoProcessor.from_pretrained("/path/to/utils/CLIP-ViT-H-14-laion2B-s32B-b79K")
    model = AutoModel.from_pretrained("/path/to/utils/PickScore_v1").eval().to(device)

Eval/HPSv2/hpsv2/img_score.py下

line 48 ==> HPSv2
    cp = "/path/to/utils/HPSv2/HPS_v2_compressed.pt"

path_to_miniconda3/envs/senseflow/lib/python3.10/site-packages/ImageReward/utils.py

line 67 ==> ImageReward
    _local_root = "/path/to/utils/ImageReward"


## CFM 评估
eval_cfm.py下

line 9 路径可能需要修改


Eval/CFM/cfm/config/CFM_7B.yaml

line 8
需要手动导入本地权重路径

## GenEval 评估
训练完成后，三个训练器均会自动保存精确的 5 节点函数空间遍历平均权重 `ckpt_model_swa5.pth`。直接在 `Train/` 目录下使用 `--benchmark geneval`（或 `--benchmark both`）生成标准的 `553 × 4 = 2,212` 张图像及 `metadata.jsonl`：

```bash
cd ../Train

# SDXL（SD3.5 Large 替换为 scripts_sd35/test_rinfd_sd35_large.py；FLUX.1-dev 替换为 scripts_flux/test_flux_finfd.py）
torchrun --nproc_per_node=4 scripts_sdxl/test_sdxl_rinfd.py \
    --sdxl_ckpt /path/to/stable-diffusion-xl-base-1.0 \
    --checkpoint /path/to/save/sdxl_rinfd/ckpt_model_swa5.pth \
    --benchmark geneval \
    --geneval_metadata /path/to/geneval/prompts/evaluation_metadata.jsonl \
    --output_dir /path/to/Results/senseflow_img \
    --folder_name sdxl_rinfd
```

随后调用原版 `mmdet` Mask2Former 评测脚本计算总分与 6 大子项指标：

```bash
python /path/to/geneval/evaluation/evaluate_images.py \
    /path/to/Results/senseflow_img/sdxl_rinfd_geneval \
    --outfile /path/to/Results/senseflow_img/results_sdxl_rinfd.jsonl \
    --model-path /path/to/geneval/models

python /path/to/geneval/evaluation/summary_scores.py \
    /path/to/Results/senseflow_img/results_sdxl_rinfd.jsonl
```

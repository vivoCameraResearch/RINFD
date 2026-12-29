# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
CUDA_VISIBLE_DEVICES=0 python eval.py  \
    --evaluate_model True \
    --clip_score True \
    --compute_image_reward True \
    --hpsv2 True \
    --PickScore True \
    --ref_dir ../Results/origin_img/sd35_large \
    --distilled_dir ../Results/senseflow_img/sd35l_lora_refiner_0914_9000 \
    --output_json ../Results/eval_result_sd35l_lora_refiner_0914_9000.json

# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
# CUDA_VISIBLE_DEVICES=1 python eval.py  \
#     --evaluate_model True \
#     --clip_score True \
#     --compute_image_reward True \
#     --hpsv2 True \
#     --PickScore True \
#     --ref_dir ../Results/origin_img/sd35_large \
#     --distilled_dir ../Results/senseflow_img/sd35l_lora_refiner_0725_swd_4NFE_0821_diagnose_30000 \
#     --output_json ../Results/eval_result_sd35l_lora_refiner_0725_swd_4NFE_0821_diagnose_30000.json
# echo ========== 所有任务执行完毕！ ==========

# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
CUDA_VISIBLE_DEVICES=0 python eval.py  \
    --evaluate_model True \
    --clip_score True \
    --compute_image_reward True \
    --hpsv2 True \
    --PickScore True \
    --ref_dir ../Results/origin_img/flux \
    --distilled_dir ../Results/senseflow_img/flux_lora_refiner_0725_swd_4NFE_0822 \
    --output_json ../Results/eval_result_flux_lora_refiner_0725_swd_4NFE_0822.json
# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: 4KVAE评估 ==========
# CUDA_VISIBLE_DEVICES= python eval_4kvae.py  \
#     --clip_score False \
#     --compute_image_reward True \
#     --hpsv2 True \
#     --PickScore True \
#     --root_dir ../4K_VAE/benchmark_figs_4k/flashflux \
#     --output_json ../eval_result_flash_4k.json

# echo ========== 所有任务执行完毕！ ==========

# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
CUDA_VISIBLE_DEVICES=1 python eval.py  \
    --evaluate_model True \
    --clip_score True \
    --compute_image_reward True \
    --hpsv2 True \
    --PickScore True \
    --ref_dir ../Results/origin_img/sdxl \
    --distilled_dir ../Results/senseflow_img/sdxl_lora_refiner_0904_full_cfg_1.0 \
    --output_json ../eval_result_sdxl_lora_refiner_0904_full_cfg_1.0.json

# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
# CUDA_VISIBLE_DEVICES=0 python eval.py  \
#     --evaluate_model False \
#     --clip_score True \
#     --compute_image_reward True \
#     --hpsv2 True \
#     --PickScore True \
#     --ref_dir ../Results/origin_img/sdxl \
#     --distilled_dir ../Results/senseflow_img/sdxl_lora_refiner_0725_swd_4to2NFE_v2_2000 \
#     --output_json ../Results/senseflow_img/sdxl_lora_refiner_0725_swd_4to2NFE_v2_2000.json

# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: FLUX_SenseFlow评估 ==========
# CUDA_VISIBLE_DEVICES=1 python eval.py  \
#     --evaluate_model True \
#     --clip_score True \
#     --compute_image_reward True \
#     --hpsv2 True \
#     --PickScore True \
#     --ref_dir ../Results/origin_img/flux \
#     --distilled_dir ../Results/senseflow_img/flux_lora_refiner_0904_18000 \
#     --output_json ../eval_result_flux_lora_refiner_0904_18000.json

# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: FLUX klein评估 ==========
# CUDA_VISIBLE_DEVICES=0 python eval.py  \
#     --evaluate_model True \
#     --clip_score True \
#     --compute_image_reward True \
#     --hpsv2 False \
#     --PickScore True \
#     --ref_dir ../Results/origin_img/flux2_klein \
#     --distilled_dir ../Results/pruned_img/flux2_klein_0.5_200_adaptive_nu \
#     --output_json ../Results/eval_result_flux2_klein_0.5_200_adaptive_nu.json

# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
# CUDA_VISIBLE_DEVICES=0 python eval.py  \
#     --evaluate_model False \
#     --clip_score True \
#     --compute_image_reward True \
#     --hpsv2 True \
#     --PickScore True \
#     --ref_dir ../Results/origin_img/flux2_klein \
#     --distilled_dir ../Results/distilled_img/step_00025000_0615 \
#     --output_json ../Results/eval_result_flux2_klein_step_00025000_0615.json

# echo ========== 所有任务执行完毕！ ==========


# echo ========== 开始执行任务 2: SD3.5L_SenseFlow评估 ==========
# CUDA_VISIBLE_DEVICES=0 python eval.py  \
#     --evaluate_model False \
#     --clip_score False \
#     --compute_image_reward False \
#     --hpsv2 True \
#     --PickScore False \
#     --ref_dir ../Results/origin_img/flux2_klein \
#     --distilled_dir ../Results/origin_img/flux2_klein \
#     --output_json ../Results/eval_result_flux2_klein.json

# echo ========== 所有任务执行完毕！ ==========
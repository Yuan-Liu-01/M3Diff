#!/bin/bash
set -euo pipefail

export PYTHONWARNINGS="ignore"

usage() {
    echo "Usage: $0 --model-path PATH --data-path PATH --image-folder PATH --output-dir PATH --vision-tower PATH [--gpu-ids IDS]"
}

model_path=""
data_path=""
image_folder=""
output_dir=""
vision_tower=""
gpu_ids="0,1,2,3,4,5,6,7"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --model-path) model_path=${2:?"--model-path requires a value"}; shift 2 ;;
        --data-path) data_path=${2:?"--data-path requires a value"}; shift 2 ;;
        --image-folder) image_folder=${2:?"--image-folder requires a value"}; shift 2 ;;
        --output-dir) output_dir=${2:?"--output-dir requires a value"}; shift 2 ;;
        --vision-tower) vision_tower=${2:?"--vision-tower requires a value"}; shift 2 ;;
        --gpu-ids) gpu_ids=${2:?"--gpu-ids requires a value"}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [ -z "$model_path" ] || [ -z "$data_path" ] || [ -z "$image_folder" ] || [ -z "$output_dir" ] || [ -z "$vision_tower" ]; then
    echo "Missing required arguments." >&2
    usage >&2
    exit 1
fi

if [ ! -f "$data_path" ]; then
    echo "Training annotation not found: $data_path" >&2
    exit 1
fi
if [ ! -d "$image_folder" ]; then
    echo "Image folder not found: $image_folder" >&2
    exit 1
fi

# --mm_vision_select_layer selects four intermediate vision-tower layers for multi-scale features.
# --mm_resampler_type mdp enables Multi-Scale Differential Perception over those features.

mkdir -p "$output_dir" logs
log_file="logs/$(basename "$output_dir").log"

deepspeed --include "localhost:${gpu_ids}" llava/train/train_mem.py \
    --deepspeed ./scripts/config/zero2.json \
    --model_name_or_path "$model_path" \
    --version qwen_2 \
    --output_dir "$output_dir" \
    --data_path "$data_path" \
    --image_folder "$image_folder" \
    --image_aspect_ratio pad \
    --vision_tower "$vision_tower" \
    --mm_vision_select_layer '[-11,-8,-5,-2]' \
    --unfreeze_mm_vision_tower True \
    --mm_vision_tower_lr 2e-6 \
    --mm_projector_type mlp2x_gelu \
    --mm_projector_lr 1e-5 \
    --mm_patch_merge_type flat \
    --mm_resampler_type mdp \
    --mdp_args '{"num_refinement_layers":2,"feature_dim":1152,"ffn_hidden_dim":4608,"attention_downsample_rate":1}' \
    --tune_mm_vision_resampler True \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 1 \
    --evaluation_strategy "no" \
    --logging_steps 1 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --group_by_modality_length True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --bf16 True \
    --tf32 True \
    --report_to "none" 2>&1 | tee "$log_file"

#!/bin/bash
set -euo pipefail

usage() { echo "Usage: $0 --model-path PATH --question-file PATH --image-folder PATH --output-dir PATH [--extra-prompt TEXT] [--num-chunks N] [--temperature VALUE]"; }
model_path=""; question_path=""; image_folder=""; base_answer_path=""
extra_prompt=""; N=8; temperature=0; gpu_ids=(); pids=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --model-path) model_path=${2:?"--model-path requires a value"}; shift 2 ;;
        --question-file) question_path=${2:?"--question-file requires a value"}; shift 2 ;;
        --image-folder) image_folder=${2:?"--image-folder requires a value"}; shift 2 ;;
        --output-dir) base_answer_path=${2:?"--output-dir requires a value"}; shift 2 ;;
        --extra-prompt) extra_prompt=${2:?"--extra-prompt requires a value"}; shift 2 ;;
        --num-chunks) N=${2:?"--num-chunks requires a value"}; shift 2 ;;
        --temperature) temperature=${2:?"--temperature requires a value"}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done
if [ -z "$model_path" ] || [ -z "$question_path" ] || [ -z "$image_folder" ] || [ -z "$base_answer_path" ]; then
    echo "Missing required arguments." >&2; usage >&2; exit 1
fi
if ! [[ "$N" =~ ^[1-9][0-9]*$ ]]; then
    echo "--num-chunks must be a positive integer." >&2; exit 1
fi

dataset_name="OmniDiff_Render"
mkdir -p "$base_answer_path"

# Respect a caller-provided physical GPU list. If there are more chunks than
# GPUs, place chunks on the selected GPUs in round-robin order.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
fi

for (( chunk_id=0; chunk_id<N; chunk_id++ ))
do
    answer_path="${base_answer_path}/${dataset_name}_${chunk_id}.jsonl"
    [ -f "$answer_path" ] && rm "$answer_path"
    if [ "${#gpu_ids[@]}" -gt 0 ]; then
        gpu_id="${gpu_ids[$((chunk_id % ${#gpu_ids[@]}))]}"
    else
        gpu_id="$chunk_id"
    fi
    CUDA_VISIBLE_DEVICES="$gpu_id" python3 llava/eval/model_vqa_qwen_OmniDiff_Render.py \
        --model-path "$model_path" \
        --question-file "$question_path" \
        --answers-file "$answer_path" \
        --num-chunks "$N" \
        --chunk-idx "$chunk_id" \
        --image-folder "$image_folder" \
        --extra-prompt "$extra_prompt" \
        --temperature "$temperature" &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done
if [ "$failed" -ne 0 ]; then
    echo "One or more evaluation chunks failed; partial files were not merged." >&2
    exit 1
fi

merged_file="${base_answer_path}/${dataset_name}.jsonl"
[ -f "$merged_file" ] && rm "$merged_file"

for ((i=0; i<N; i++)); do
    cat "${base_answer_path}/${dataset_name}_${i}.jsonl" >> "$merged_file"
done

for (( chunk_id=0; chunk_id<N; chunk_id++ ))
do
    rm -f "${base_answer_path}/${dataset_name}_${chunk_id}.jsonl"
done

echo "Results merged to: $merged_file"

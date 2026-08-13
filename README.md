# M³Diff: Fine-grained Image Difference Captioning

Official implementation of **M³Diff**, introduced in
**[OmniDiff: A Comprehensive Benchmark for Fine-grained Image Difference Captioning](https://openaccess.thecvf.com/content/ICCV2025/html/Liu_OmniDiff_A_Comprehensive_Benchmark_for_Fine-grained_Image_Difference_Captioning_ICCV_2025_paper.html)**
(ICCV 2025).

M³Diff extends LLaVA-OneVision-7B with a plug-and-play **Multi-scale
Differential Perception (MDP)** module. MDP models the differences between two
images at multiple vision-encoder depths and injects change-aware features
into the language model for detailed difference captioning.

This repository contains the model implementation, training and evaluation
code, evaluation prompts, and reference captions. The instruction-tuning
annotations, trained M³Diff weights, base-model weights, and dataset images
are hosted separately and are not stored in this source repository.

## Highlights

- **OmniDiff benchmark:** 15,598 human-captioned image pairs from 324 indoor
  and outdoor scenes, including 8,609 real-world and 6,989 rendered pairs.
- **Fine-grained annotations:** 12 change types and approximately 60 words per
  caption on average.
- **Multi-scale perception:** features from SigLIP layers 17, 20, 23, and 26
  are processed by two stacked MDP layers.
- **Broad evaluation:** launchers and references for OmniDiff-Real,
  OmniDiff-Render, Spot-the-Diff, IEdit, CLEVR-Change, and CLEVR-DC.

## Repository layout

```text
.
├── data/
│   ├── training/                 # Downloaded instruction-tuning annotation
│   └── evaluation/
│       ├── prompt/               # Evaluation prompts and relative image paths
│       └── reference/            # COCO-format reference captions
├── llava/
│   ├── model/multimodal_resampler/mdp.py
│   ├── train/
│   └── eval/
├── scripts/
│   ├── config/                   # DeepSpeed ZeRO configurations
│   ├── training/
│   └── evaluation/
├── docs/GITHUB_RELEASE.md        # Maintainer release and upload checklist
├── merge_lora_weights.py
└── metrics.py
```

The distribution is named `m3diff`, while the Python package remains `llava`
for compatibility with LLaVA-OneVision checkpoints and configuration files.

## Installation

The reference environment targets **Linux (Ubuntu 18.04), Python 3.10, CUDA
12.1, and PyTorch 2.2.2**. Ubuntu 18.04 does not provide Python 3.10 in its
default repositories, so the Conda environment below is recommended. Ensure
that the installed NVIDIA driver supports CUDA 12.1.

```bash
git clone https://github.com/Yuan-Liu-01/M3Diff.git
cd M3Diff

conda create -n m3diff python=3.10 -y
conda activate m3diff
python -m pip install --upgrade pip
python -m pip install -e ".[train,eval]"
```

The provided training launcher selects FlashAttention 2 and therefore requires
`flash-attn`. Install it after PyTorch:

```bash
python -m pip install flash-attn --no-build-isolation
```

Evaluation can run without FlashAttention by passing `--no-flash-attention`
to the underlying Python launcher. `requirements.txt` is a convenience entry
point for the same editable installation.

## Model preparation

Download both the LLaVA-OneVision base checkpoint and the standalone SigLIP
vision tower from Hugging Face:

```bash
mkdir -p models

hf download lmms-lab/llava-onevision-qwen2-7b-ov \
  --local-dir models/llava-onevision-qwen2-7b-ov

hf download google/siglip-so400m-patch14-384 \
  --local-dir models/siglip-so400m-patch14-384
```

Source pages:

- [LLaVA-OneVision-Qwen2-7B-OV](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)
- [SigLIP SO400M patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384)

The model IDs may also be passed directly to the training script, in which
case Hugging Face downloads and caches the files automatically. Local paths
are recommended for reproducible multi-GPU runs.

### Trained M³Diff checkpoint

The released, merged M³Diff checkpoint is available from
[IVC-liuyuan/M3Diff](https://huggingface.co/IVC-liuyuan/M3Diff). Download it
for evaluation or inference with:

```bash
mkdir -p checkpoints
hf download IVC-liuyuan/M3Diff \
  --local-dir checkpoints/M3Diff
```

This repository contains the complete model configuration, tokenizer, and
four `safetensors` weight shards. It can be passed directly as
`--model-path checkpoints/M3Diff`; `--model-base` and LoRA merging are not
required for this released checkpoint.

## Data preparation

The 896K mixed instruction-tuning records described in the paper are hosted
in the [IVC-liuyuan/training_m3diff](https://huggingface.co/datasets/IVC-liuyuan/training_m3diff)
dataset repository. Download the annotation into the path expected by the
training launcher:

```bash
mkdir -p data/training
hf download IVC-liuyuan/training_m3diff training_m3diff.json \
  --repo-type dataset \
  --local-dir data/training
```

The downloaded `data/training/training_m3diff.json` stores image paths
relative to one dataset root and does not contain image files. It is ignored
by Git and should not be committed to this source repository. Evaluation
prompts and COCO-format references are included under `data/evaluation/`.

Create a separate image root:

```bash
mkdir -p datasets
```

### OmniDiff

Download the official [OmniDiff dataset](https://huggingface.co/datasets/IVC-liuyuan/OmniDiff)
and extract the real and rendered subsets:

```bash
hf download IVC-liuyuan/OmniDiff \
  --repo-type dataset \
  --local-dir datasets/OmniDiff

unzip datasets/OmniDiff/Real.zip -d datasets/OmniDiff
unzip datasets/OmniDiff/Render.zip -d datasets/OmniDiff
```

After extraction, `datasets/OmniDiff/Real/` and
`datasets/OmniDiff/Render/` should exist.

### Source datasets

Download the remaining source datasets from their official paper or
repository pages and preserve the directory names shown below:

- **CLEVR-Change:** [paper](https://arxiv.org/pdf/1901.02527),
  [official code and dataset](https://github.com/Seth-Park/RobustChangeCaptioning).
  Download `clevr_change.tar.gz` as described in that repository, extract its
  `data/` contents, and rename the extracted directory to `CLEVR-Change`.
- **CLEVR-DC:** clone the [official repository](https://github.com/hsgkim/clevr-dc)
  as `datasets/CLEVR-DC`; its root contains `bef/` and `aft/`.
- **IEdit (Image Editing Request):** [paper](https://arxiv.org/pdf/1906.07689)
  and [official data repository](https://github.com/airsplay/VisualRelationships).
  Follow the repository's image-pair download link and place the images under
  `datasets/IEdit/images/`.
- **Spot-the-Diff:** clone the [official repository](https://github.com/harsh19/spot-the-diff)
  as `datasets/spot-the-diff`. If its images are under `data/resized_images/`,
  expose that directory at `datasets/spot-the-diff/resized_images/` (move it
  or create a symbolic link).
- **Birds-to-Words:** clone the [official repository](https://github.com/google-research-datasets/birds-to-words)
  as `datasets/birds-to-words` and follow its official data instructions.

The final training layout must be:

```text
datasets/
├── OmniDiff/
│   ├── Real/
│   └── Render/
├── CLEVR-Change/
│   ├── images/
│   ├── nsc_images/
│   └── sc_images/
├── CLEVR-DC/
│   ├── bef/
│   └── aft/
├── IEdit/images/
├── spot-the-diff/resized_images/
└── birds-to-words/
    ├── train_images/
    ├── val_images/
    └── test_images/
```

Dataset names and filesystems are case-sensitive. You can verify that all
paths referenced by the training annotation resolve before launching a long
run:

```bash
python scripts/data/check_image_paths.py \
  --annotation data/training/training_m3diff.json \
  --image-root datasets
```

The Apache-2.0 license in this repository covers the source code only. It does
not relicense third-party datasets, downloaded images, base checkpoints, or
other model artifacts. Review and follow every source's terms before use or
redistribution.

## Training

The paper initializes M³Diff from LLaVA-OneVision-7B, whose language model is
Qwen2 and whose vision encoder is SigLIP. The LLM is adapted with LoRA
(`r=128`, `alpha=256`); the vision encoder, projector, and MDP are fully
fine-tuned. The reported run uses 8 NVIDIA A100 40GB GPUs, global batch size
256, and takes approximately 26 hours.

```bash
bash scripts/training/M3Diff-lora-finetune.sh \
  --model-path models/llava-onevision-qwen2-7b-ov \
  --data-path data/training/training_m3diff.json \
  --image-folder datasets \
  --output-dir checkpoints/m3diff-lora \
  --vision-tower models/siglip-so400m-patch14-384 \
  --gpu-ids 0,1,2,3,4,5,6,7
```

The provided launcher uses the following settings:

| Setting | Value |
| --- | --- |
| Vision layers | `[-11, -8, -5, -2]` (layers 17, 20, 23, 26) |
| MDP layers | 2 |
| LLM learning rate | `1e-5` |
| Vision encoder learning rate | `2e-6` |
| Scheduler | cosine with 3% linear warm-up |
| Precision | BF16 / TF32 |
| DeepSpeed | ZeRO-2 |

The default launcher uses four samples per GPU and gradient accumulation of
eight; with eight GPUs this gives a global batch size of 256. Adjust these
values in the launcher if the number of GPUs changes.

To merge the LoRA adapter with its base checkpoint:

```bash
python merge_lora_weights.py \
  --model-path checkpoints/m3diff-lora \
  --model-base models/llava-onevision-qwen2-7b-ov \
  --save-model-path checkpoints/m3diff-merged
```

## Evaluation

Each launcher shards a prompt file across `N` visible GPUs and merges the
generated JSONL files. For example, evaluate OmniDiff-Real on eight GPUs with:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/evaluation/eval_multiprocess_OmniDiff_Real.sh \
  --model-path checkpoints/M3Diff \
  --question-file data/evaluation/prompt/OmniDiff_Real_test.json \
  --image-folder datasets/OmniDiff \
  --output-dir results/OmniDiff_Real \
  --num-chunks 8 \
  --temperature 0
```

Use the corresponding launcher for the other benchmarks. For OmniDiff prompts,
set `--image-folder` to `datasets/OmniDiff`; for the other included prompts,
set it to `datasets`. If `CUDA_VISIBLE_DEVICES` is not set, chunk IDs are used
as CUDA device IDs.

Compute the COCO caption metrics (BLEU-4, METEOR, ROUGE-L, CIDEr-D, and
SPICE) with:

```bash
python metrics.py \
  --reference data/evaluation/reference/OmniDiff_Real.json \
  --prediction results/OmniDiff_Real/OmniDiff_Real.jsonl
```

The first METEOR/SPICE run may require Java and may download metric resources,
depending on the installed COCO-caption implementation.

## Citation

```bibtex
@inproceedings{Liu_2025_ICCV,
  author    = {Liu, Yuan and Hou, Saihui and Hou, Saijie and Du, Jiabao and Meng, Shibei and Huang, Yongzhen},
  title     = {OmniDiff: A Comprehensive Benchmark for Fine-grained Image Difference Captioning},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month     = {October},
  year      = {2025},
  pages     = {21440--21449}
}
```

## Acknowledgements

This codebase is derived from
[LLaVA](https://github.com/haotian-liu/LLaVA) and
[LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT). M³Diff also builds on
Qwen2, SigLIP, Hugging Face Transformers, PEFT, and DeepSpeed. Please cite and
follow the licenses of the corresponding projects and datasets.

## License

The source code is released under the [Apache License 2.0](LICENSE). See
[NOTICE](NOTICE) for upstream attribution. Dataset images, annotations derived
from third-party datasets, and pretrained model weights remain subject to
their respective terms.

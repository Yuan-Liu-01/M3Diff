# Annotations

This directory contains the evaluation annotations included with M³Diff. It
does not contain dataset images or the large training annotation.

- `training/training_m3diff.json`: 896,015 mixed instruction-tuning records,
  downloaded separately from
  [IVC-liuyuan/training_m3diff](https://huggingface.co/datasets/IVC-liuyuan/training_m3diff).
  The downloaded file is ignored by Git.
- `evaluation/prompt/`: benchmark prompts with paths relative to the image
  root described in the top-level README.
- `evaluation/reference/`: COCO-format reference captions used by
  `metrics.py`.

Download the training annotation from the repository root with:

```bash
mkdir -p data/training
hf download IVC-liuyuan/training_m3diff training_m3diff.json \
  --repo-type dataset \
  --local-dir data/training
```

The repository's Apache-2.0 license applies to the source code. Third-party
images and derived annotations remain subject to their source datasets' terms;
consult the dataset links in the top-level README before use or redistribution.

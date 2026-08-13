# GitHub release guide

This checklist prepares a public `M3Diff` repository without uploading model
weights, dataset images, generated results, credentials, or machine-specific
files.

## 1. Keep large artifacts outside GitHub

The 896K training annotation is hosted at
[IVC-liuyuan/training_m3diff](https://huggingface.co/datasets/IVC-liuyuan/training_m3diff),
and the trained checkpoint is hosted at
[IVC-liuyuan/M3Diff](https://huggingface.co/IVC-liuyuan/M3Diff).

`data/training/*.json`, model weights, dataset images, checkpoints, and results
are ignored by Git. Do not add them to the source repository or Git history.

## 2. Final local checks

From the repository root:

```bash
bash -n scripts/training/*.sh scripts/evaluation/*.sh
python -m compileall -q llava merge_lora_weights.py metrics.py scripts/data
python -m pip install -e ".[train,eval,dev]"
ruff check llava merge_lora_weights.py metrics.py scripts/data
python -m build
```

Check for files that should not be public:

```bash
find . -type f -size +90M -not -path './.git/*' -print
rg -n --hidden -g '!data/**' -g '!*.pyc' \
  '(/home/|/mnt/|api[_-]?key|access[_-]?token|password|BEGIN [A-Z ]*PRIVATE KEY)'
```

The size scan should not list any intended source-repository file. Review every
secret-scan match manually; words in documentation or argument names can be
harmless.

## 3. Create the first commit

The current project directory is not initialized as a Git repository. Create
the history only after the checks above pass:

```bash
git init
git checkout -b main
git add .
git diff --cached --check
git status --short
git commit -m "Initial open-source release of M3Diff"
```

Generated `__pycache__`, `*.egg-info`, and downloaded training annotation files
may exist locally, but `.gitignore` prevents them from entering the commit.

## 4. Create and push the GitHub repository

Replace `OWNER` with the GitHub user or organization that will own the project:

```bash
# Install GitHub CLI first if `gh --version` is unavailable. For Conda users:
conda install gh --channel conda-forge

gh auth login
gh repo create OWNER/M3Diff \
  --public \
  --source=. \
  --remote=origin \
  --description "Official M3Diff implementation for fine-grained image difference captioning" \
  --push
```

If the empty repository was created in the GitHub web interface instead:

```bash
git remote add origin https://github.com/OWNER/M3Diff.git
git push -u origin main
```

Do not initialize the remote with a README, license, or `.gitignore` when using
the second workflow; those files already exist locally.

### Replacing an interrupted pre-release LFS push

If an unpublished initial commit referenced the old Git LFS training file and
the first push was interrupted, amend that initial commit before retrying. A
later deletion commit is not sufficient because the earlier commit would still
reference the LFS object:

```bash
git add -A
git diff --cached --check
git commit --amend --no-edit

# Both commands should produce no training-file entry.
git lfs ls-files
git ls-tree -r --name-only HEAD | grep training_m3diff || true

git push -u origin main
```

This workflow is appropriate only while the initial commit has not been
successfully published. Do not rewrite shared public history without first
coordinating with repository collaborators.

## 5. Configure the public project

After the push:

1. Confirm that the README clone URL points to the final public repository.
2. Add repository topics such as `image-difference-captioning`, `multimodal`,
   `llava`, `siglip`, `pytorch`, and `iccv-2025`.
3. Enable Issues and Discussions as desired, then protect `main` by requiring a
   pull request and passing checks before merge.
4. Confirm the GitHub license detector recognizes Apache-2.0 and that the
   citation panel reads `CITATION.cff`.
5. Clone the repository into a fresh directory and run the README installation,
   annotation download, and path checker. This catches files accidentally
   available only in the maintainer's working directory.
6. Create a `v0.1.0` tag and GitHub Release after the clean-clone check:

```bash
git tag -a v0.1.0 -m "M3Diff initial open-source release"
git push origin v0.1.0
gh release create v0.1.0 --generate-notes --title "M3Diff v0.1.0"
```

Do not attach checkpoints or third-party datasets to the GitHub Release unless
their licenses explicitly allow redistribution. Host model checkpoints in a
dedicated Hugging Face model repository and link them from the README instead.

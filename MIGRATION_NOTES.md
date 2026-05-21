# Migration Notes

This repository is a GitHub-friendly migration snapshot of `/root/autodl-tmp`.

The original server directory contains source code plus local runtime artifacts, Conda environments, datasets, pretrained weights, and many training checkpoints. Those large/generated artifacts are intentionally excluded from Git because GitHub rejects files larger than 100 MB and the full directory is about 60 GB.

Included:

- Source code and configuration from the project directories under `/root/autodl-tmp`.
- Documentation, scripts, lightweight images, and environment files.
- `EXCLUDED_LARGE_FILES.tsv`, a size/path manifest for files larger than about 95 MB in the original directory.

Excluded:

- `miniconda3/`
- `downloads/`
- `data/`
- `datasets/`
- `checkpoints*/`
- `VLA-Adapter/pretrained_models/`
- generated caches and training/evaluation outputs
- model/data/archive formats such as `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.zip`, and `*.tar.gz`

To fully reproduce a server run, restore the excluded artifacts separately from the original machine, object storage, GitHub Releases, Hugging Face, or another large-file storage location.

# Pursuit-Evader Policy Based on VLA-Adapter

This repository is a migrated research workspace for pursuit-evasion robot policy learning with VLA-Adapter-style policy components. It combines code and experiments from vision-based pursuit-evasion, VLA-Adapter, CALVIN evaluation utilities, and local reproduction scripts used for teacher policy training.

The repository was migrated from an AutoDL server workspace. Large runtime artifacts such as Conda environments, datasets, pretrained model weights, and training checkpoints are intentionally excluded from GitHub. See [MIGRATION_NOTES.md](MIGRATION_NOTES.md) and [EXCLUDED_LARGE_FILES.tsv](EXCLUDED_LARGE_FILES.tsv) for details.

## Repository Layout

```text
.
├── VLA-Adapter/                 # VLA-Adapter source, VLM/VLA modules, training and evaluation scripts
├── vision-based-pursuit-main/   # Pursuit-evasion robot environment and RSL-RL code
├── vla_adapter_repro/           # Local reproduction code for teacher strategy training
├── rsl_rl_adapter/              # Bridge code between VLA-style actor logic and RSL-RL
├── calvin/                      # CALVIN benchmark source and evaluation utilities
├── calvin_env/                  # Local CALVIN environment helper files
├── cms_blind/                   # Lightweight normalization/statistic files retained from experiments
├── cms_sources/                 # Additional local source files retained from the server workspace
├── MIGRATION_NOTES.md           # What was included and what was excluded during migration
└── EXCLUDED_LARGE_FILES.tsv     # Manifest of large files excluded from Git
```

## Main Components

- `VLA-Adapter/`: upstream VLA-Adapter implementation with local modifications for robot policy experiments.
- `vision-based-pursuit-main/`: source code for the ICRA 2024 vision-based pursuit-evasion robot policy environment.
- `vla_adapter_repro/`: training and reproduction scripts for pursuit-evasion teacher policy experiments.
- `rsl_rl_adapter/VLAActorBridge.py`: bridge layer for integrating VLA-style actor outputs with RSL-RL style policy execution.
- `calvin/`: CALVIN benchmark code used by VLA evaluation workflows.

## Environment Setup

Create a Python environment for the reproduction code:

```bash
conda create -n pursuit-vla python=3.10 -y
conda activate pursuit-vla
pip install -r vla_adapter_repro/requirements.txt
```

Install VLA-Adapter in editable mode:

```bash
cd VLA-Adapter
pip install -e .
cd ..
```

The pursuit-evasion simulation depends on NVIDIA Isaac Gym. Download Isaac Gym from NVIDIA, extract it, and install the Python package:

```bash
cd /path/to/isaacgym/python
pip install -e .
```

More environment notes are available in [vla_adapter_repro/ENVIRONMENT_SETUP.md](vla_adapter_repro/ENVIRONMENT_SETUP.md).

## Data and Model Artifacts

Large files are not stored in this Git repository. In the original server workspace, the following categories were excluded:

- `miniconda3/`
- `data/`, `datasets/`, and `downloads/`
- `checkpoints*/`
- `VLA-Adapter/pretrained_models/`
- model and archive files such as `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.zip`, and `*.tar.gz`

Before running training or evaluation, restore required datasets, pretrained models, and checkpoints to the expected paths. The file [EXCLUDED_LARGE_FILES.tsv](EXCLUDED_LARGE_FILES.tsv) records the large files found in the original workspace during migration.

## Training

The main local teacher-training entry point is:

```bash
cd vla_adapter_repro/train
python train_teacher.py \
    --env pursuit_evasion_game \
    --steps 100000 \
    --rollout-length 100 \
    --save-dir checkpoints \
    --isaac-headless
```

To resume or continue a teacher policy run:

```bash
cd vla_adapter_repro/train
python resume_teacher.py --help
```

Training requires a CUDA-capable GPU and a working Isaac Gym installation.

## VLA-Adapter and CALVIN Evaluation

VLA-Adapter scripts are located under `VLA-Adapter/vla-scripts/`. For example:

```bash
cd VLA-Adapter
python vla-scripts/evaluate_calvin.py --help
```

Follow the original VLA-Adapter documentation in [VLA-Adapter/README.md](VLA-Adapter/README.md) for model preparation, VLA training, and benchmark-specific setup.

## Pursuit-Evasion Environment

The pursuit-evasion environment code is under:

```text
vision-based-pursuit-main/legged_games_gym/
vision-based-pursuit-main/rsl_rl/
```

See [vision-based-pursuit-main/README.md](vision-based-pursuit-main/README.md) for the original project context and citation.

## Notes for Reproducibility

This repository is a code snapshot, not a full server image. To reproduce the original AutoDL state, restore the excluded artifacts separately and keep them outside Git or in large-file storage such as object storage, GitHub Releases, Hugging Face, or a private dataset store.

When adding new experiment outputs, keep checkpoints, datasets, logs, and generated artifacts out of Git unless they are intentionally small and necessary for source-level reproducibility.

## References

- VLA-Adapter: <https://github.com/OpenHelix-Team/VLA-Adapter>
- Vision-based Pursuit-Evasion Robot Policies: <https://abajcsy.github.io/vision-based-pursuit/>
- CALVIN benchmark: <https://github.com/mees/calvin>

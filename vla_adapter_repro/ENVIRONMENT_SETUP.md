# Environment Setup Guide

## Project: VLA Adapter for Teacher Strategy Training

### 1. Core Dependencies

The project dependencies are defined in `requirements.txt`. Install them with:

```bash
pip install -r requirements.txt
```

### 2. Isaac Gym Environment (Required)

This project requires the Isaac Gym Python package for the pursuit-evasion environment simulation.

#### Installation Steps:

1. **Download Isaac Gym** from NVIDIA's Isaac Gym website (https://developer.nvidia.com/isaac-gym)

2. **Extract the package** to your preferred location:
   ```bash
   tar -xzf isaacgym-python-sdk.tar.gz
   cd isaacgym/python
   ```

3. **Install Isaac Gym Python package**:
   ```bash
   pip install -e .
   ```

4. **Obtain the pursuit-evasion environment**:
   - The code expects `vision-based-pursuit-main/legged_games_gym/` in the parent directory
   - This environment is typically available from research repositories

#### Directory Structure Expected:
```
vla_adapter_repro/
├── vision-based-pursuit-main/
│   └── legged_games_gym/
│       ├── legged_gym/
│       │   ├── envs/
│       │   └── utils/
│       └── isaacgym/
└── VLA-Adapter/
    └── pretrained_models/
```

### 3. Qwen Model (Optional)

For the text encoder component, the code can optionally use Qwen2.5-0.5B from HuggingFace:

```bash
# The code will automatically download if qwen_model_name is not specified
# Local path can also be provided via --qwen-model-name argument
```

### 4. Verification

To verify the setup:

```bash
cd /path/to/vla_adapter_repro/train
python -c "from vla_adapter.model import PrivilegedVLAAdapter; print('Dependencies OK')"
```

### 5. Training Command

After installing all dependencies:

```bash
cd /path/to/vla_adapter_repro/train
python train_teacher.py \
    --env pursuit_evasion_game \
    --steps 100000 \
    --rollout-length 100 \
    --save-dir checkpoints \
    --isaac-headless
```

### 6. Notes

- Isaac Gym is a proprietary NVIDIA product requiring license agreement
- The `DummyVLAEnv` option has been removed from the codebase
- Training requires a physical or virtual GPU with CUDA support

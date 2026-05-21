import os
# ensure OpenCV/Qt runs headless when DISPLAY not available
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("DISPLAY", "")
import argparse
from collections import Counter, defaultdict
import logging
import os
from pathlib import Path
import sys
import time
import numpy as np
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from termcolor import colored
import torch
from tqdm.auto import tqdm
# Ensure repo root is on sys.path so local packages import correctly
sys.path.insert(0, Path(__file__).absolute().parents[3].as_posix())

from calvin_env.utils.env_loader import get_env
from calvin_env.envs.tasks import Tasks

# This is for using the locally installed repo clone when using slurm
from calvin_agent.models.calvin_base_model import CalvinBaseModel

sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())

from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import (
    collect_plan,
    count_success,
    create_tsne,
    get_default_model_and_env,
    get_env_state_for_initial_condition,
    get_log_dir,
    join_vis_lang,
    print_and_save,
)
from calvin_agent.utils.utils import get_all_checkpoints, get_checkpoints_for_epochs, get_last_checkpoint

logger = logging.getLogger(__name__)

EP_LEN = 360
NUM_SEQUENCES = 1000


def get_epoch(checkpoint):
    if "=" not in checkpoint.stem:
        return "0"
    checkpoint.stem.split("=")[1]


def make_env(dataset_path):
    """
    创建 CALVIN 环境，使用默认 static camera 和空 scene 配置，
    支持自定义 dataset_path，即使 dataset 下没有 merged_config.yaml。
    """
    # Use the robust hydra-free get_env from calvin_env.utils.env_loader
    env = get_env(dataset_path=dataset_path, debug=True, custom_model=False)
    print("DEBUG: make_env returned env of type:", type(env))
    # If the returned object is a config (no instantiated env), provide a minimal fallback
    from omegaconf import DictConfig

    if isinstance(env, DictConfig) or not hasattr(env, "reset"):
        # Minimal debug-only environment that supports the methods used by evaluate_policy
        import numpy as _np

        class MinimalEnv:
            def __init__(self):
                self.step_count = 0

            def reset(self, robot_obs=None, scene_obs=None):
                self.step_count = 0
                return self.get_obs()

            def get_obs(self):
                rgb = _np.zeros((200, 200, 3), dtype=_np.uint8)
                depth = _np.zeros((200, 200), dtype=_np.float32)
                return {"rgb_obs": {"rgb_static": rgb}, "depth_obs": {"depth_static": depth}}

            def get_info(self):
                return {"robot_info": {"uid": -1}, "scene_info": {}}

            def step(self, action):
                self.step_count += 1
                return self.get_obs(), 0, False, self.get_info()

            def render(self, mode="rgb_array"):
                return self.get_obs()["rgb_obs"]["rgb_static"]

        return MinimalEnv()

    return env


class CustomModel(CalvinBaseModel):
    def __init__(self):
        # logger.warning("Please implement these methods as an interface to your custom model architecture.")
        # raise NotImplementedError
        pass

    def reset(self):
        # """
        # This is called
        # """
        # raise NotImplementedError
        pass

    def step(self, obs, goal):
        # """
        # Args:
        #     obs: environment observations
        #     goal: embedded language goal
        # Returns:
        #     action: predicted action
        # """
        # raise NotImplementedError
        # 返回7维 action
        import numpy as np
        print(obs.keys())
        return np.random.uniform(-1, 1, size=(7,))


def evaluate_policy(model, env, epoch, eval_log_dir=None, debug=False, create_plan_tsne=False):
    """
    Run this function to evaluate a model on the CALVIN challenge.

    Args:
        model: Must implement methods of CalvinBaseModel.
        env: (Wrapped) calvin env.
        epoch:
        eval_log_dir: Path where to log evaluation results. If None, logs to /tmp/evaluation/
        debug: If True, show camera view and debug info.
        create_plan_tsne: Collect data for TSNE plots of latent plans (does not work for your custom model)

    Returns:
        Dictionary with results
    """
    conf_dir = Path(__file__).absolute().parents[2] / "conf"
    # Load tasks config without Hydra and instantiate Tasks directly
    task_file = conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"
    try:
        import yaml as _yaml

        task_cfg = _yaml.safe_load(task_file.read_text())
        tasks_dict = task_cfg.get("tasks", {}) if isinstance(task_cfg, dict) else {}
    except Exception:
        tasks_dict = {}
    task_oracle = Tasks(tasks_dict)

    # Load validation annotations (using OmegaConf if available)
    try:
        val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    except Exception:
        val_annotations = {}

    eval_log_dir = get_log_dir(eval_log_dir)

    eval_sequences = get_sequences(NUM_SEQUENCES)

    results = []
    plans = defaultdict(list)

    if not debug:
        eval_sequences = tqdm(eval_sequences, position=0, leave=True)

    for initial_state, eval_sequence in eval_sequences:
        result = evaluate_sequence(env, model, task_oracle, initial_state, eval_sequence, val_annotations, plans, debug)
        results.append(result)
        if not debug:
            eval_sequences.set_description(
                " ".join([f"{i + 1}/5 : {v * 100:.1f}% |" for i, v in enumerate(count_success(results))]) + "|"
            )

    if create_plan_tsne:
        create_tsne(plans, eval_log_dir, epoch)
    print_and_save(results, eval_sequences, eval_log_dir, epoch)

    return results


def evaluate_sequence(env, model, task_checker, initial_state, eval_sequence, val_annotations, plans, debug):
    """
    Evaluates a sequence of language instructions.
    """
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    success_counter = 0
    if debug:
        time.sleep(1)
        print()
        print()
        print(f"Evaluating sequence: {' -> '.join(eval_sequence)}")
        print("Subtask: ", end="")
    for subtask in eval_sequence:
        success = rollout(env, model, task_checker, subtask, val_annotations, plans, debug)
        if success:
            success_counter += 1
        else:
            return success_counter
    return success_counter


def rollout(env, model, task_oracle, subtask, val_annotations, plans, debug):
    """
    Run the actual rollout on one subtask (which is one natural language instruction).
    """
    if debug:
        print(f"{subtask} ", end="")
        time.sleep(0.5)
    obs = env.get_obs()
    # get lang annotation for subtask
    lang_annotation = val_annotations[subtask][0]
    model.reset()
    start_info = env.get_info()

    for step in range(EP_LEN):
        action = model.step(obs, lang_annotation)
        obs, _, _, current_info = env.step(action)
        if debug:
            img = env.render(mode="rgb_array")
            join_vis_lang(img, lang_annotation)
            # time.sleep(0.1)
        if step == 0:
            # for tsne plot, only if available
            collect_plan(model, plans, subtask)

        # check if current step solves a task (guard against minimal/fake envs missing scene info)
        try:
            current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
        except Exception:
            current_task_info = set()
        if len(current_task_info) > 0:
            if debug:
                print(colored("success", "green"), end=" ")
            return True
    if debug:
        print(colored("fail", "red"), end=" ")
    return False


def main():
    seed_everything(0, workers=True)  # type:ignore
    parser = argparse.ArgumentParser(description="Evaluate a trained model on multistep sequences with language goals.")
    parser.add_argument("--dataset_path", type=str, help="Path to the dataset root directory.")

    # arguments for loading default model
    parser.add_argument(
        "--train_folder", type=str, help="If calvin_agent was used to train, specify path to the log dir."
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        help="Comma separated list of epochs for which checkpoints will be loaded",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path of the checkpoint",
    )
    parser.add_argument(
        "--last_k_checkpoints",
        type=int,
        help="Specify the number of checkpoints you want to evaluate (starting from last). Only used for calvin_agent.",
    )

    # arguments for loading custom model or custom language embeddings
    parser.add_argument(
        "--custom_model", action="store_true", help="Use this option to evaluate a custom model architecture."
    )

    parser.add_argument("--debug", action="store_true", help="Print debug info and visualize environment.")

    parser.add_argument("--eval_log_dir", default=None, type=str, help="Where to log the evaluation results.")

    parser.add_argument("--device", default=0, type=int, help="CUDA device")
    args = parser.parse_args()

    # evaluate a custom model
    if args.custom_model:
        model = CustomModel()
        env = make_env(args.dataset_path)
        evaluate_policy(model, env, epoch=0, debug=args.debug)
    else:
        assert "train_folder" in args

        checkpoints = []
        if args.checkpoints is None and args.last_k_checkpoints is None and args.checkpoint is None:
            print("Evaluating model with last checkpoint.")
            checkpoints = [get_last_checkpoint(Path(args.train_folder))]
        elif args.checkpoints is not None:
            print(f"Evaluating model with checkpoints {args.checkpoints}.")
            checkpoints = get_checkpoints_for_epochs(Path(args.train_folder), args.checkpoints)
        elif args.checkpoints is None and args.last_k_checkpoints is not None:
            print(f"Evaluating model with last {args.last_k_checkpoints} checkpoints.")
            checkpoints = get_all_checkpoints(Path(args.train_folder))[-args.last_k_checkpoints :]
        elif args.checkpoint is not None:
            checkpoints = [Path(args.checkpoint)]

        env = None
        for checkpoint in checkpoints:
            epoch = get_epoch(checkpoint)
            model, env, _ = get_default_model_and_env(
                args.train_folder,
                args.dataset_path,
                checkpoint,
                env=env,
                device_id=args.device,
            )
            evaluate_policy(model, env, epoch, eval_log_dir=args.eval_log_dir, debug=args.debug, create_plan_tsne=True)


if __name__ == "__main__":
    main()

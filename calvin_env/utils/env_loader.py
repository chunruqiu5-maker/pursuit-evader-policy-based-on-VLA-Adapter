"""
Stable get_env() helper to load PlayTableSimEnv without Hydra.
- Avoids importing tactile sensor (stubs it to use StaticCamera)
- Loads camera static config if available, with safe fallbacks
- Returns an instantiated environment object (not a Hydra config)

Usage:
from calvin_env.utils.env_loader import get_env
env = get_env(dataset_path="../dataset/calvin_debug_dataset", debug=True)

This module purposely avoids Hydra and makes a best-effort instantiation
of `calvin_env.envs.play_table_env.PlayTableSimEnv` while preventing
imports that require the `tacto` package.
"""

from __future__ import annotations
import os
import sys
import importlib
import importlib.util
import types
import logging

logger = logging.getLogger(__name__)

# Try to import yaml but degrade gracefully
try:
    import yaml
except Exception:
    yaml = None


def _find_package_path(pkg_name: str) -> str:
    spec = importlib.util.find_spec(pkg_name)
    if spec is None:
        raise ImportError(f"package {pkg_name!r} not found")
    if spec.submodule_search_locations:
        return spec.submodule_search_locations[0]
    # fallback to directory of origin
    return os.path.dirname(spec.origin)


def _load_yaml_file(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    if yaml is None:
        logger.debug("PyYAML not available, skipping YAML loading: %s", path)
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        logger.exception("Failed to load YAML: %s", path)
        return None


def _make_tactile_stub(static_camera_cls):
    """Create a fake module `calvin_env.camera.tactile_sensor` exposing
    `TactileSensor` that delegates to `StaticCamera` to avoid importing
    real tactile/tacto dependencies.
    """
    mod = types.ModuleType("calvin_env.camera.tactile_sensor")

    class TactileSensor:
        def __init__(self, cid, robot_id, objects=None, *args, **kwargs):
            # instantiate a StaticCamera under the hood
            try:
                self._static = static_camera_cls(cid, robot_id, objects or [], *args, **kwargs)
            except Exception:
                # fallback: keep attributes so PlayTableSimEnv can proceed
                self._static = None

        def __getattr__(self, name):
            if self._static is not None:
                return getattr(self._static, name)
            raise AttributeError(name)

    mod.TactileSensor = TactileSensor
    return mod


def get_env(dataset_path: str | None = None, debug: bool = False, custom_model: bool = False, **kwargs):
    """
    Instantiate and return a PlayTableSimEnv without using Hydra.

    Behavior:
    - If `calvin_env.camera.tactile_sensor` would import `tacto` and fail,
      we inject a stub that delegates to `StaticCamera`.
    - Try to load `calvin_env/conf/cameras/cameras/static.yaml` if present.
    - Best-effort instantiate `PlayTableSimEnv` trying a few common signatures.

    Returns: an env instance (or raises a clear ImportError / Exception).
    """
    # 1) Prepare to avoid tactile/tacto import errors by ensuring a stub exists
    try:
        # Prefer importing StaticCamera if available
        StaticCamera = importlib.import_module("calvin_env.camera.static_camera").StaticCamera
    except Exception:
        StaticCamera = None

    tactile_mod_name = "calvin_env.camera.tactile_sensor"
    if tactile_mod_name not in sys.modules:
        if StaticCamera is not None:
            sys.modules[tactile_mod_name] = _make_tactile_stub(StaticCamera)
        else:
            # If there's no StaticCamera either, inject a minimal stub class
            m = types.ModuleType(tactile_mod_name)

            class MinimalTactile:
                def __init__(self, *a, **k):
                    pass

            m.TactileSensor = MinimalTactile
            sys.modules[tactile_mod_name] = m

    # 2) Try to load camera config from package path
    cam_cfg = None
    try:
        pkg_path = _find_package_path("calvin_env")
        static_yaml = os.path.join(pkg_path, "conf", "cameras", "cameras", "static.yaml")
        cam_cfg = _load_yaml_file(static_yaml)
        if cam_cfg:
            logger.debug("Loaded camera config: %s", static_yaml)
    except Exception:
        logger.debug("Could not locate calvin_env package or static.yaml; using defaults")

    # 3) Import PlayTableSimEnv
    try:
        PlayTableSimEnv = importlib.import_module("calvin_env.envs.play_table_env").PlayTableSimEnv
    except Exception as e:
        logger.exception("Failed to import PlayTableSimEnv")
        raise

    # 4) Try to instantiate PlayTableSimEnv with a few likely signatures.
    tried_exceptions = []
    candidate_kwargs = [
        {},
        {"debug": debug} if isinstance(debug, bool) else {},
        {"camera_config": cam_cfg} if cam_cfg is not None else {},
        {"cameras": cam_cfg.get("cameras") if isinstance(cam_cfg, dict) and cam_cfg.get("cameras") else cam_cfg} if cam_cfg is not None else {},
    ]
    # Deduplicate
    seen = set()
    candidate_kwargs = [d for d in candidate_kwargs if not (tuple(sorted(d.items())) in seen or seen.add(tuple(sorted(d.items())))]

    env = None
    for kw in candidate_kwargs:
        try:
            env = PlayTableSimEnv(**kw)
            logger.debug("Instantiated PlayTableSimEnv with kwargs: %s", kw)
            break
        except TypeError as e:
            tried_exceptions.append((kw, e))
            continue
        except Exception as e:
            # If other exception happens during construction, re-raise (likely real error)
            logger.exception("Error constructing PlayTableSimEnv with %s", kw)
            raise

    if env is None:
        # final fallback try without args
        try:
            env = PlayTableSimEnv()
            logger.debug("Instantiated PlayTableSimEnv with no args (fallback)")
        except Exception:
            logger.exception("All attempts to instantiate PlayTableSimEnv failed. Tried: %s", tried_exceptions)
            raise

    # 5) Ensure cameras in the env are usable for debug rendering (rgb_array)
    # We avoid creating tactile-specific objects here; the earlier stub ensures
    # any attempt to instantiate a tactile sensor will yield a StaticCamera-like object.
    # As an extra safety, if env has an attribute `cameras` that contains callable factories
    # or dict specs, try to materialize them into actual objects only if safe.
    try:
        if hasattr(env, "cameras"):
            cams = getattr(env, "cameras")
            # If cameras is a list of callables or factory dicts, attempt safe instantiation
            if isinstance(cams, list) and len(cams) and not all(callable(c) for c in cams):
                new_cams = []
                for c in cams:
                    if isinstance(c, dict) and "_target_" in c:
                        # avoid hydra.instantiate; only allow StaticCamera target
                        target = c.get("_target_")
                        if target and "static_camera" in target:
                            # instantiate StaticCamera if available
                            if StaticCamera is not None:
                                # best-effort: try to construct with placeholders if needed
                                try:
                                    new_cams.append(StaticCamera(0, getattr(env, "robot_id", 0), getattr(env, "objects", [])))
                                except Exception:
                                    new_cams.append(StaticCamera)
                            else:
                                new_cams.append(c)
                        else:
                            # skip/convert unknown targets to a minimal stub
                            new_cams.append(c)
                    else:
                        new_cams.append(c)
                try:
                    setattr(env, "cameras", new_cams)
                except Exception:
                    logger.debug("Unable to replace env.cameras safely")
    except Exception:
        logger.exception("Error while sanitizing env.cameras (non-fatal)")

    return env

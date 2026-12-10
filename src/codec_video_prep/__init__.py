"""Codec-aware video preprocessing for training and inference."""

from .config import PreinferConfig

__all__ = ["PreinferConfig", "PreinferResult", "run_preinfer"]


def run_preinfer(*args, **kwargs):
    from .api import run_preinfer as _run_preinfer

    return _run_preinfer(*args, **kwargs)


def __getattr__(name):
    if name == "PreinferResult":
        from .api import PreinferResult

        return PreinferResult
    if name == "InferenceResult":
        from .inference import InferenceResult
        return InferenceResult
    raise AttributeError(name)


def prepare_video(*args, **kwargs):
    from .inference import prepare_video as run
    return run(*args, **kwargs)


def load_inference_result(out_dir):
    from .inference import load_inference_result as load
    return load(out_dir)


def build_inference_config(*args, **kwargs):
    from .inference import build_inference_config as build
    return build(*args, **kwargs)


__all__ += ["prepare_video", "load_inference_result", "build_inference_config", "InferenceResult"]

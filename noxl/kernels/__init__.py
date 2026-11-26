import importlib.util
import os

TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None
FORCE_TRITON = os.environ.get("NOXL_FORCE_TRITON") == "1"


def use_triton(x) -> bool:
    return FORCE_TRITON or (TRITON_AVAILABLE and x.is_cuda)

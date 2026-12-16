"""Torch device selection shared by training, evaluation, and planning scripts."""
import torch


def get_device(prefer=None):
    """Return `prefer` if given, else the best available device: CUDA -> Apple MPS -> CPU."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device):
    """Preferred CUDA autocast dtype: native hardware bfloat16 when supported, else float16."""
    dev = torch.device(device)
    if dev.type == "cuda":
        try:
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            native_bf16 = torch.cuda.is_bf16_supported()
        if native_bf16:
            return torch.bfloat16
    return torch.float16

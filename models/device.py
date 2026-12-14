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

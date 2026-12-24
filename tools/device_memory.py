import torch

def empty_device_cache(device=None):
    """Release the memory cache of the specified device (GPU or MPS) to free up memory."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device is not None and "mps" in str(device) \
                and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass

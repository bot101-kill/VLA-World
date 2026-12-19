import random
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms can reduce speed or reject unsupported ops; log the setting.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

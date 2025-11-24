from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer: Optional[str] = None) -> torch.device:
    """Select device ('cuda' if available else 'cpu', unless forced)."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> str:
    """Create directory if not exists and return its string path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def save_yaml_config(cfg: Dict[str, Any], out_path: str | Path) -> None:
    """Save dict as YAML."""
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML config file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)



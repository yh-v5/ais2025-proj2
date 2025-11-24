from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import csv
import json

import torch
from torch.utils.data import DataLoader

from src.utils.common import ensure_dir


def _extract_head_weight_1bit(model: torch.nn.Module) -> Tuple[torch.Tensor, float]:
    """Return sign matrix (+1/-1) and global scale for the final FC head."""
    head = getattr(model, "head", None)
    if head is None:
        raise ValueError("Model does not have a 'head' attribute.")

    # Unwrap common wrappers (e.g., PTQLinearWithAct with 'base' module)
    if not hasattr(head, "weight"):
        base = getattr(head, "base", None)
        if base is not None and hasattr(base, "weight"):
            head = base
        else:
            raise ValueError("Model does not have a 'head' with a weight parameter.")

    with torch.no_grad():
        w_fp = head.weight.detach().cpu()
        if w_fp.dim() != 2 or w_fp.shape[1] != 4:
            raise ValueError(
                f"Expected head weight of shape (out_features, 4), got {tuple(w_fp.shape)}"
            )
        max_val = float(w_fp.abs().max())
        if max_val <= 0.0:
            scale = 1.0
            w_sign = torch.ones_like(w_fp)
        else:
            w_sign = w_fp.sign()
            w_sign[w_sign == 0] = 1.0
            scale = max_val
    return w_sign, scale


def _tile_to_2x2_blocks(w_sign: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Split head weight into 2x2 tiles for mapping to RRAM_2x2 units.

    - For shape (4,4): tiles A,B,C,D (four 2x2 blocks)
    - For shape (2,4): tiles A,B (two 2x2 blocks)
    """
    rows, cols = w_sign.shape
    if cols != 4 or rows not in (2, 4):
        raise ValueError(f"Unsupported sign matrix shape {tuple(w_sign.shape)} for 2x2 tiling.")

    tiles: Dict[str, torch.Tensor] = {}
    tiles["A"] = w_sign[0:2, 0:2].clone()
    tiles["B"] = w_sign[0:2, 2:4].clone()
    if rows == 4:
        tiles["C"] = w_sign[2:4, 0:2].clone()
        tiles["D"] = w_sign[2:4, 2:4].clone()
    return tiles


def _write_head_weights_text(
    w_sign: torch.Tensor,
    scale: float,
    input_scale: float | None,
    tiles: Dict[str, torch.Tensor],
    out_dir: Path,
) -> None:
    """Write human-readable representation of the head weights for documentation/debug."""
    ensure_dir(out_dir)
    txt_path = out_dir / "head_1bit_weights.txt"
    rows, cols = w_sign.shape
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("# Final head weights (1-bit, bipolar) for RRAM mapping\n")
        f.write("# W_q = scale * sign(W_fp), scale = max |W_fp|\n")
        f.write(f"shape: {rows}x{cols}\n")
        f.write(f"scale_weight: {scale:.8g}\n")
        if input_scale is not None:
            f.write(f"scale_input: {input_scale:.8g}\n")
            f.write(f"scale_total: {scale * input_scale:.8g}\n")
        f.write("\n")

        f.write("# Full sign matrix (rows = outputs, cols = inputs 0..3)\n")
        for r in range(rows):
            row = " ".join(f"{int(v):+d}" for v in w_sign[r])
            f.write(row + "\n")

        f.write("\n# 2x2 tiles mapped to RRAM_2x2_unit instances:\n")
        if rows == 4:
            f.write("# A: rows 0-1, cols 0-1\n")
            f.write("# B: rows 0-1, cols 2-3\n")
            f.write("# C: rows 2-3, cols 0-1\n")
            f.write("# D: rows 2-3, cols 2-3\n\n")
        else:
            f.write("# A: rows 0-1, cols 0-1\n")
            f.write("# B: rows 0-1, cols 2-3\n\n")
        for name, tile in tiles.items():
            f.write(f"tile {name}:\n")
            for r in range(2):
                row = " ".join(f"{int(v):+d}" for v in tile[r])
                f.write(row + "\n")
            f.write("\n")


def _write_head_weights_hex(
    w_sign: torch.Tensor,
    out_dir: Path,
) -> None:
    """Write a simple HEX-style encoding of the sign matrix (4 inputs per row)."""
    ensure_dir(out_dir)
    hex_path = out_dir / "head_1bit_weights_rows.hex"
    rows, cols = w_sign.shape
    if cols != 4:
        raise ValueError("HEX export assumes exactly 4 input columns.")
    with open(hex_path, "w", encoding="utf-8") as f:
        for r in range(rows):
            bits = 0
            for c in range(4):
                v = int(w_sign[r, c].item())
                bit = 1 if v > 0 else 0
                bits |= (bit << c)
            f.write(f"{bits:01X}\n")


def export_head_weights_1bit(
    model: torch.nn.Module,
    out_dir: Path,
    input_scale: float | None = None,
) -> Dict[str, float]:
    """Export final 1-bit head weights in multiple formats for RRAM mapping.

    If input_scale is provided, also record it and the combined scale_total.
    """
    out_dir = Path(ensure_dir(out_dir))
    w_sign, scale = _extract_head_weight_1bit(model)
    tiles = _tile_to_2x2_blocks(w_sign)

    _write_head_weights_text(w_sign, scale, input_scale, tiles, out_dir)
    _write_head_weights_hex(w_sign, out_dir)

    json_path = out_dir / "head_1bit_weights.json"
    serializable = {
        "scale_weight": scale,
        "sign_matrix": w_sign.int().tolist(),
        "tiles": {k: v.int().tolist() for k, v in tiles.items()},
    }
    if input_scale is not None:
        serializable["scale_input"] = input_scale
        serializable["scale_total"] = scale * input_scale
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    out_info: Dict[str, float] = {"scale_weight": scale}
    if input_scale is not None:
        out_info["scale_input"] = input_scale
        out_info["scale_total"] = scale * input_scale
    return out_info


def _compute_input_scale(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    max_samples: int | None = None,
    code_bits: int = 4,
) -> float:
    """Compute a global activation scale for the last FC input (z) for given bit-width.

    We use:
        scale_input = max_abs_z / (2^code_bits - 1)
    over up to `max_samples` samples.
    """
    feature_extractor = getattr(model, "feature_extractor", None)
    if feature_extractor is None:
        raise ValueError("Model must expose 'feature_extractor' for input scale computation.")

    model.eval()
    max_abs = 0.0
    seen = 0
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)
            z = feature_extractor(inputs)
            max_abs = max(max_abs, float(z.abs().max().item()))
            seen += z.size(0)
            if max_samples is not None and seen >= max_samples:
                break

    if max_abs <= 0.0:
        return 1.0
    qmax = (1 << code_bits) - 1
    return max_abs / float(qmax)


def export_test_vectors(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    max_samples: int | None = 128,
) -> None:
    """Export (latent feature, logits, label) pairs for RRAM TB comparison."""
    out_dir = Path(ensure_dir(out_dir))
    csv_path = out_dir / "test_vectors.csv"

    feature_extractor = getattr(model, "feature_extractor", None)
    head = getattr(model, "head", None)
    if feature_extractor is None or head is None:
        raise ValueError("Model must expose 'feature_extractor' and 'head' for test vector export.")

    model.eval()
    rows: List[Dict[str, float]] = []
    idx = 0
    latent_dim: int | None = None
    num_classes: int | None = None
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            z = feature_extractor(inputs)
            y = head(z)
            if latent_dim is None:
                latent_dim = int(z.size(1))
                num_classes = int(y.size(1))
            for i in range(z.size(0)):
                row = {
                    "idx": float(idx),
                    "label": float(labels[i].item()),
                }
                for k in range(latent_dim):
                    row[f"z{k}"] = float(z[i, k].item())
                for k in range(num_classes):
                    row[f"y{k}"] = float(y[i, k].item())
                rows.append(row)
                idx += 1
                if max_samples is not None and idx >= max_samples:
                    break
            if max_samples is not None and idx >= max_samples:
                break

    if latent_dim is None or num_classes is None:
        return

    fieldnames = (
        ["idx", "label"]
        + [f"z{k}" for k in range(latent_dim)]
        + [f"y{k}" for k in range(num_classes)]
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_tb_subset_vectors(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    input_scale: float,
    subset_size: int = 10,
) -> None:
    """Export a small subset (idx 0..subset_size-1) with integer-coded inputs for TB.

    CSV columns:
      idx,label,
      z0,...,z3,              # real-valued latent features
      z0_code,...,z3_code,    # 4-bit integer codes (0..15)
      y0,...,y(C-1)           # real-valued logits from the quantized head
    """
    out_dir = Path(ensure_dir(out_dir))
    csv_path = out_dir / "tb_vectors_10.csv"

    feature_extractor = getattr(model, "feature_extractor", None)
    head = getattr(model, "head", None)
    if feature_extractor is None or head is None:
        raise ValueError("Model must expose 'feature_extractor' and 'head' for TB vector export.")

    model.eval()
    rows: List[Dict[str, float | int]] = []
    idx = 0
    latent_dim: int | None = None
    num_classes: int | None = None
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            z = feature_extractor(inputs)
            y = head(z)
            if latent_dim is None:
                latent_dim = int(z.size(1))
                num_classes = int(y.size(1))
            for i in range(z.size(0)):
                row: Dict[str, float | int] = {
                    "idx": float(idx),
                    "label": float(labels[i].item()),
                }
                # Real-valued z and integer codes
                for k in range(latent_dim):
                    z_val = float(z[i, k].item())
                    row[f"z{k}"] = z_val
                    code = int(round(z_val / input_scale)) if input_scale > 0 else 0
                    code = max(0, min(15, code))
                    row[f"z{k}_code"] = code
                # Real-valued logits
                for k in range(num_classes or 0):
                    row[f"y{k}"] = float(y[i, k].item())
                rows.append(row)
                idx += 1
                if idx >= subset_size:
                    break
            if idx >= subset_size:
                break

    if not rows or latent_dim is None or num_classes is None:
        return

    fieldnames = (
        ["idx", "label"]
        + [f"z{k}" for k in range(latent_dim)]
        + [f"z{k}_code" for k in range(latent_dim)]
        + [f"y{k}" for k in range(num_classes)]
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_rram_artifacts(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    max_test_samples: int | None = 128,
) -> None:
    """High-level entry point: export weights + test vectors for RRAM TB.

    Creates:
      - head_1bit_weights.txt / .hex / .json (with weight/input/total scale)
      - test_vectors.csv (z_real, y_real, label) for many samples
      - tb_vectors_10.csv (z_real, z_code, y_real, label) for first 10 samples
    """
    out_dir = Path(ensure_dir(out_dir))
    input_scale = _compute_input_scale(model, test_loader, device, max_samples=max_test_samples, code_bits=4)
    export_head_weights_1bit(model, out_dir, input_scale=input_scale)
    export_test_vectors(model, test_loader, device, out_dir, max_samples=max_test_samples)
    export_tb_subset_vectors(model, test_loader, device, out_dir, input_scale=input_scale, subset_size=10)



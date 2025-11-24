from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class RRAMHeadSpec:
    sign_matrix: List[List[int]]
    scale_weight: float
    scale_input: float
    scale_total: float


def _parse_head_weights_txt(path: Path) -> RRAMHeadSpec:
    """Parse head_1bit_weights.txt and return sign matrix and scales."""
    shape = None
    scale_weight = None
    scale_input = None
    scale_total = None
    sign_matrix: List[List[int]] = []

    with path.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() != ""]

    # Parse header lines
    for line in lines:
        if line.startswith("shape:"):
            shape_str = line.split(":", 1)[1].strip()
            parts = shape_str.lower().split("x")
            if len(parts) != 2:
                raise ValueError(f"Unexpected shape format: {shape_str}")
            rows, cols = int(parts[0]), int(parts[1])
            shape = (rows, cols)
        elif line.startswith("scale_weight:"):
            scale_weight = float(line.split(":", 1)[1].strip())
        elif line.startswith("scale_input:"):
            scale_input = float(line.split(":", 1)[1].strip())
        elif line.startswith("scale_total:"):
            scale_total = float(line.split(":", 1)[1].strip())

    if shape is None:
        raise ValueError("Could not find 'shape:' line in head_1bit_weights.txt")
    rows, cols = shape
    if scale_weight is None or scale_input is None or scale_total is None:
        raise ValueError("Missing scale_weight / scale_input / scale_total in head_1bit_weights.txt")

    # Find and parse full sign matrix
    start_idx = None
    for i, line in enumerate(lines):
        if line.startswith("# Full sign matrix"):
            start_idx = i + 1
            break
    if start_idx is None:
        raise ValueError("Could not find '# Full sign matrix' section in head_1bit_weights.txt")

    for r in range(rows):
        tokens = lines[start_idx + r].split()
        if len(tokens) != cols:
            raise ValueError(f"Expected {cols} columns in sign row, got {len(tokens)}")
        row_vals: List[int] = []
        for t in tokens:
            # Tokens are like '+1' or '-1'
            v = int(t)
            if v not in (-1, 1):
                raise ValueError(f"Unexpected sign value {v}, expected +/-1")
            row_vals.append(v)
        sign_matrix.append(row_vals)

    return RRAMHeadSpec(
        sign_matrix=sign_matrix,
        scale_weight=scale_weight,
        scale_input=scale_input,
        scale_total=scale_total,
    )


def _mvm(sign_matrix: List[List[int]], code_vec: List[int]) -> List[float]:
    """Plain Python matrix-vector multiply: y = W_sign @ code_vec."""
    out: List[float] = []
    for row in sign_matrix:
        acc = 0.0
        for w, x in zip(row, code_vec):
            acc += float(w) * float(x)
        out.append(acc)
    return out


def _load_tb_vectors_with_codes(
    path: Path, latent_dim: int, num_classes: int
) -> Tuple[List[List[int]], List[List[float]]]:
    """Load z_code and y_real from tb_vectors_10.csv."""
    codes: List[List[int]] = []
    y_real: List[List[float]] = []

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code_vec = [int(row[f"z{k}_code"]) for k in range(latent_dim)]
            y_vec = [float(row[f"y{k}"]) for k in range(num_classes)]
            codes.append(code_vec)
            y_real.append(y_vec)

    return codes, y_real


def _load_test_vectors_and_quantize(
    path: Path, latent_dim: int, num_classes: int, scale_input: float
) -> Tuple[List[List[int]], List[List[float]]]:
    """Load z_real and y_real from test_vectors.csv and quantize z to integer codes."""
    codes: List[List[int]] = []
    y_real: List[List[float]] = []

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Real latent features
            z_real = [float(row[f"z{k}"]) for k in range(latent_dim)]
            # Quantize to 4-bit codes (0..15), mirroring export_tb_subset_vectors
            code_vec: List[int] = []
            for z in z_real:
                if scale_input > 0.0:
                    code = int(round(z / scale_input))
                else:
                    code = 0
                code = max(0, min(15, code))
                code_vec.append(code)
            codes.append(code_vec)

            # Real logits
            y_vec = [float(row[f"y{k}"]) for k in range(num_classes)]
            y_real.append(y_vec)

    return codes, y_real


def _estimate_bias(
    sign_matrix: List[List[int]],
    codes: List[List[int]],
    y_real: List[List[float]],
    scale_total: float,
) -> List[float]:
    """Estimate constant bias vector b such that y_real ≈ scale_total * W_sign @ code + b."""
    if not codes or not y_real:
        return []
    num_classes = len(y_real[0])
    bias_acc = [0.0 for _ in range(num_classes)]
    n = len(codes)
    for code_vec, y_vec in zip(codes, y_real):
        y_mvm = _mvm(sign_matrix, code_vec)
        for i in range(num_classes):
            bias_acc[i] += y_vec[i] - scale_total * y_mvm[i]
    return [b / float(n) for b in bias_acc]


def _compute_errors(
    sign_matrix: List[List[int]],
    codes: List[List[int]],
    y_real: List[List[float]],
    scale_total: float,
    bias: List[float] | None = None,
) -> Tuple[float, float]:
    """Return (max_abs_error, rms_error) over all outputs."""
    import math

    max_err = 0.0
    sq_sum = 0.0
    count = 0

    for code_vec, y_vec in zip(codes, y_real):
        y_mvm = _mvm(sign_matrix, code_vec)
        for i, y_ref in enumerate(y_vec):
            y_hat = scale_total * y_mvm[i]
            if bias is not None and i < len(bias):
                y_hat += bias[i]
            err = abs(y_hat - y_ref)
            max_err = max(max_err, err)
            sq_sum += err * err
            count += 1

    rms_err = math.sqrt(sq_sum / float(max(count, 1)))
    return max_err, rms_err


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate RRAM export artifacts by reconstructing logits from weight/text CSV files."
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        # 기본 실행 위치를 proj2/fashion 디렉토리로 가정
        #   python3 model_val_sim/validate_rram_export.py
        # 일 때, fashion/results_final/rram_export_ptq_1bit 를 가리키도록 설정
        default="results_final/rram_export_ptq_1bit",
        help="Directory containing head_1bit_weights.txt, tb_vectors_10.csv, test_vectors.csv",
    )
    args = parser.parse_args()

    export_dir = Path(args.export_dir).resolve()
    weights_txt = export_dir / "head_1bit_weights.txt"
    tb_csv = export_dir / "tb_vectors_10.csv"
    test_csv = export_dir / "test_vectors.csv"

    if not weights_txt.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_txt}")
    if not tb_csv.is_file():
        raise FileNotFoundError(f"Missing TB CSV file: {tb_csv}")
    if not test_csv.is_file():
        raise FileNotFoundError(f"Missing test_vectors.csv: {test_csv}")

    spec = _parse_head_weights_txt(weights_txt)
    rows = len(spec.sign_matrix)
    cols = len(spec.sign_matrix[0]) if rows > 0 else 0
    latent_dim = cols
    num_classes = rows

    print("=== RRAM head specification ===")
    print(f"  shape (out_features x in_features): {rows} x {cols}")
    print(f"  scale_weight: {spec.scale_weight:.8g}")
    print(f"  scale_input:  {spec.scale_input:.8g}")
    print(f"  scale_total:  {spec.scale_total:.8g}")
    print()

    # 1) Use tb_vectors_10.csv (z_code already provided)
    tb_codes, tb_y_real = _load_tb_vectors_with_codes(tb_csv, latent_dim, num_classes)
    bias_tb = _estimate_bias(spec.sign_matrix, tb_codes, tb_y_real, spec.scale_total)
    max_err_tb, rms_err_tb = _compute_errors(
        spec.sign_matrix, tb_codes, tb_y_real, spec.scale_total, bias=bias_tb
    )

    print("=== Validation using tb_vectors_10.csv (with provided integer codes) ===")
    print(f"  Estimated bias (per output): {', '.join(f'{b:.6f}' for b in bias_tb)}")
    print(f"  Max abs error over 10 samples: {max_err_tb:.6e}")
    print(f"  RMS error over 10 samples:     {rms_err_tb:.6e}")
    print()

    # 2) Use test_vectors.csv (re-quantize z using scale_input)
    test_codes, test_y_real = _load_test_vectors_and_quantize(
        test_csv, latent_dim, num_classes, spec.scale_input
    )
    max_err_test, rms_err_test = _compute_errors(
        spec.sign_matrix, test_codes, test_y_real, spec.scale_total, bias=bias_tb
    )

    print("=== Validation using test_vectors.csv (codes reconstructed from scale_input) ===")
    print(f"  Using same bias as estimated from tb_vectors_10.csv")
    print(f"  Max abs error over all samples: {max_err_test:.6e}")
    print(f"  RMS error over all samples:     {rms_err_test:.6e}")
    print()
    print("If 위 오차가 충분히 작게 나오면, head_1bit_weights.txt와 tb_vectors_10.csv/test_vectors.csv에")
    print("포함된 정보만으로 RRAM MVM + bias를 재구성할 수 있으며, 하드웨어 설계자가 동일한 규칙으로")
    print("연산을 구현했을 때 소프트웨어 모델과 일관된 결과를 얻을 수 있음을 의미한다.")


if __name__ == "__main__":
    main()



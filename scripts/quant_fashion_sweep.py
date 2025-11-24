from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _add_repo_root_to_path() -> None:
    import sys

    this = Path(__file__).resolve()
    repo_root = this.parent.parent
    sys.path.insert(0, str(repo_root))


_add_repo_root_to_path()

from src.data.fashion import load_fashion_datasets  # noqa: E402
from src.models.fashion_cnn import create_fashion_model  # noqa: E402
from src.models.quant_layers import apply_ptq_to_linear, create_ptq_linear_with_activation  # noqa: E402
from src.training.trainer import evaluate, fit  # noqa: E402
from src.utils.common import ensure_dir, get_device, load_yaml_config, set_seed  # noqa: E402
from src.utils.rram_export import export_rram_artifacts  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fashion-MNIST (grouped 4-class) quantization sweep for final 4x4 FC layer")
    p.add_argument("--config", type=str, default="./configs/fashion_sweep.yaml", help="YAML config for the sweep")
    p.add_argument("--device", type=str, default=None, help="Override device in config (cpu/cuda)")
    return p.parse_args()


def build_loaders(
    datasets,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Dict[str, DataLoader]:
    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    return {
        "train": DataLoader(datasets.train, shuffle=True, **loader_kwargs),
        "val": DataLoader(datasets.val, shuffle=False, **loader_kwargs),
        "test": DataLoader(datasets.test, shuffle=False, **loader_kwargs),
    }


def evaluate_on_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    loss_fn = nn.CrossEntropyLoss()
    loss, acc = evaluate(model, loader, device, loss_fn)
    return {"loss": loss, "acc": acc}


def _setup_logger(log_path: Path) -> logging.Logger:
    ensure_dir(log_path.parent)
    logger = logging.getLogger(f"fashion_sweep_{log_path.stem}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.propagate = False
    return logger


def _save_history_csv(history: List[Dict[str, float]], csv_path: Path) -> None:
    if not history:
        return
    ensure_dir(csv_path.parent)
    keys = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in keys})


def _plot_learning_curve(history: List[Dict[str, float]], png_path: Path, title: str) -> None:
    if not history:
        return
    ensure_dir(png_path.parent)
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_acc"] for h in history]
    va_acc = [h["val_acc"] for h in history]

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, tr_loss, label="train_loss")
    plt.plot(epochs, va_loss, label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, [a * 100.0 for a in tr_acc], label="train_acc")
    plt.plot(epochs, [a * 100.0 for a in va_acc], label="val_acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy [%]")
    plt.title("Accuracy")
    plt.legend()

    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(png_path, dpi=150)
    plt.close()


def _plot_test_summary(results: Dict, png_path: Path) -> None:
    ensure_dir(png_path.parent)
    labels = ["baseline_fp"]
    accs = [results["baseline_fp"]["test_acc"] * 100.0]

    for key, v in results.get("ptq", {}).items():
        labels.append(f"ptq_{key}")
        accs.append(v * 100.0)

    plt.figure(figsize=(8, 4))
    plt.bar(labels, accs)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("test accuracy [%]")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    qat_cfg = cfg.get("qat", {})
    paths_cfg = cfg.get("paths", {})

    data_root = data_cfg.get("root", "./data/fashion")
    val_ratio = float(data_cfg.get("val_ratio", 0.1))
    seed = int(data_cfg.get("seed", 42))
    num_workers = int(data_cfg.get("num_workers", 4))
    pin_memory = bool(data_cfg.get("pin_memory", True))

    batch_size = int(train_cfg.get("batch_size", 128))
    epochs = int(train_cfg.get("epochs", 30))
    lr = float(train_cfg.get("lr", 1e-3))
    patience = int(train_cfg.get("patience", 5))
    min_delta = float(train_cfg.get("min_delta", 5e-4))
    device_str = args.device or train_cfg.get("device")

    qat_epochs = int(qat_cfg.get("epochs", 20))  # kept in config for compatibility, not used in PTQ-only mode
    qat_lr = float(qat_cfg.get("lr", 5e-4))      # kept in config for compatibility, not used in PTQ-only mode
    weight_bits = int(qat_cfg.get("weight_bits", 1))
    input_bits_list = list(qat_cfg.get("input_bits", [32]))

    out_root = Path(ensure_dir(paths_cfg.get("out_dir", "./models/fashion_runs")))
    results_path = Path(paths_cfg.get("results_path", "./results/fashion_quant_results.json"))
    log_root = Path(paths_cfg.get("log_path", "./results/fashion_quant.log"))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_ckpt_root = Path(ensure_dir(out_root / f"run_{run_id}"))
    run_results_root = Path(ensure_dir(results_path.parent / f"run_{run_id}"))
    run_log_path = log_root.parent / f"{log_root.stem}_{run_id}{log_root.suffix or '.log'}"

    logger = _setup_logger(run_log_path)

    set_seed(seed)
    device = get_device(device_str)

    logger.info(f"Using device: {device}")
    logger.info(f"Config loaded from {args.config}")
    logger.info(json.dumps(cfg, indent=2, ensure_ascii=False))

    datasets = load_fashion_datasets(root=data_root, val_ratio=val_ratio, seed=seed)
    loaders = build_loaders(datasets, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)

    num_classes = 2
    latent_dim = 4
    baseline_model = create_fashion_model(num_classes=num_classes, latent_dim=latent_dim, head_type="fp")
    baseline_model.to(device)
    baseline_ckpt_dir = Path(ensure_dir(run_ckpt_root / "baseline_fp"))

    logger.info("Training FP32 baseline...")
    baseline_metrics = fit(
        model=baseline_model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        epochs=epochs,
        lr=lr,
        patience=patience,
        min_delta=min_delta,
        checkpoints_dir=baseline_ckpt_dir,
        log_fn=logger.info,
        progress_desc="baseline_fp",
    )
    baseline_test = evaluate_on_loader(baseline_model, loaders["test"], device)
    baseline_state = torch.load(baseline_ckpt_dir / "best.pt", map_location="cpu")["model"]

    # Save baseline history CSV and plots
    baseline_history = baseline_metrics.get("history", [])
    _save_history_csv(baseline_history, run_results_root / "baseline_history.csv")
    _plot_learning_curve(baseline_history, run_results_root / "baseline_learning_curve.png", "Baseline FP32")

    results = {
        "config": {
            "weight_bits": weight_bits,
            "input_bits": input_bits_list,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
        },
        "baseline_fp": {
            "best_val_acc": baseline_metrics["best_val_acc"],
            "test_acc": baseline_test["acc"],
        },
        "ptq": {},
    }

    # PTQ sweep over input activation bits (weight bit-width fixed), no QAT
    ptq_models: Dict[int, torch.nn.Module] = {}
    for ib in input_bits_list:
        logger.info(f"Running PTQ for weight_bits={weight_bits}, input_bits={ib}...")
        model = create_fashion_model(num_classes=num_classes, latent_dim=latent_dim, head_type="fp")
        model.load_state_dict(baseline_state)
        # Weight PTQ with fixed weight_bits (32면 weight는 사실상 FP 유지)
        apply_ptq_to_linear(model.head, weight_bits)
        # PTQ-quantize FC input activations with configurable bit-width; keep outputs in FP (act_bits_out=32)
        model.head = create_ptq_linear_with_activation(
            model.head,
            act_bits_in=ib,
            act_bits_out=32,
            unsigned_input=True,
        )
        model.to(device)
        ptq_metrics = evaluate_on_loader(model, loaders["test"], device)
        results["ptq"][f"in{ib}"] = ptq_metrics["acc"]
        ptq_models[ib] = model
        logger.info(f"PTQ input_bits={ib} test_acc={ptq_metrics['acc']*100:.2f}%")

    # Save PTQ summary CSV
    ptq_csv = run_results_root / "ptq_summary.csv"
    with open(ptq_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "input_bits", "test_acc"])
        for ib in input_bits_list:
            acc = results["ptq"].get(f"in{ib}", 0.0)
            writer.writerow(["ptq", ib, acc])

    # Export RRAM artifacts for 1-bit PTQ head, if present (use the run with input_bits=4 if available)
    if weight_bits == 1:
        export_ib = 4
        if export_ib in ptq_models:
            rram_dir = run_results_root / "rram_export_ptq_1bit"
            logger.info(f"Exporting RRAM artifacts for PTQ 1-bit head (input_bits={export_ib}) to {rram_dir}")
            export_rram_artifacts(
                model=ptq_models[export_ib],
                test_loader=loaders["test"],
                device=device,
                out_dir=rram_dir,
                max_test_samples=128,
            )
        else:
            logger.info("No PTQ model with input_bits=4 found; skipping RRAM export.")

    # Save summary JSON both per-run and as latest
    ensure_dir(results_path.parent)
    per_run_results_path = run_results_root / "fashion_quant_results.json"
    with open(per_run_results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _plot_test_summary(results, run_results_root / "test_accuracy_summary.png")
    logger.info(f"Saved per-run results to {per_run_results_path}")
    logger.info(f"Saved latest results to {results_path}")


if __name__ == "__main__":
    main()



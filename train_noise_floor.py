#!/usr/bin/env python3
"""Entraîne l'estimateur annexe de plancher de bruit.

Le script charge un ou plusieurs datasets simulés, calcule pour chaque vue le
plancher de bruit attendu (bruit multiplié par le gain du canal), puis entraîne
un réseau 1D à le reconstruire bin par bin.

Exemple :
    python train_noise_floor.py \
        --data-dir data/simulated_2000 \
        --extra-data-dir data/simulated_low_500 \
        --extra-data-dir data/simulated_wide_1000 \
        --extra-data-dir data/simulated_wide_smooth_1000 \
        --output-dir runs/noise_floor_4500 \
        --epochs 80 \
        --batch-size 16 \
        --amp
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from noise_floor import (
    REFERENCE_PERCENTILE,
    LoadedNoiseFloorDataset,
    NoiseFloorDataset,
    NoiseFloorLoss,
    NoiseFloorMetrics,
    NoiseFloorNet1D,
    compute_input_normalization,
    concat_noise_floor_datasets,
    load_noise_floor_dataset,
    noise_floor_metrics,
)
from train_unet import _json_default, resolve_device, set_seed, split_indices


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=enabled,
    )


def _metrics_dict(metrics: NoiseFloorMetrics) -> dict[str, float]:
    return asdict(metrics)


def _batch_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    carrier_mask: torch.Tensor,
    in_band: torch.Tensor,
) -> NoiseFloorMetrics:
    return noise_floor_metrics(
        prediction.detach().float().cpu().numpy()[:, 0],
        target.detach().float().cpu().numpy()[:, 0],
        carrier_mask.detach().cpu().numpy()[:, 0].astype(bool),
        in_band.detach().cpu().numpy()[:, 0].astype(bool),
    )


def _merge_metric_values(
    totals: dict[str, float],
    metrics: NoiseFloorMetrics,
    weight: int,
) -> None:
    for key, value in asdict(metrics).items():
        totals[key] = totals.get(key, 0.0) + float(value) * weight


def _finalize_metrics(
    totals: dict[str, float],
    count: int,
) -> dict[str, float]:
    return {
        key: value / max(1, count)
        for key, value in totals.items()
    }


def train_one_epoch(
    model: NoiseFloorNet1D,
    loader: DataLoader,
    criterion: NoiseFloorLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> tuple[float, dict[str, float]]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    metric_totals: dict[str, float] = {}

    for x, target, carrier_mask, in_band, _ in loader:
        x = x.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        carrier_mask = carrier_mask.to(device, non_blocking=True)
        in_band = in_band.to(device, non_blocking=True)
        batch_size = int(x.size(0))

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp):
            prediction = model(x)
            loss = criterion(prediction, target, carrier_mask, in_band)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        _merge_metric_values(
            metric_totals,
            _batch_metrics(prediction, target, carrier_mask, in_band),
            batch_size,
        )

    return (
        total_loss / max(1, total_samples),
        _finalize_metrics(metric_totals, total_samples),
    )


@torch.no_grad()
def evaluate(
    model: NoiseFloorNet1D,
    loader: DataLoader,
    criterion: NoiseFloorLoss,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    metric_totals: dict[str, float] = {}

    for x, target, carrier_mask, in_band, _ in loader:
        x = x.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        carrier_mask = carrier_mask.to(device, non_blocking=True)
        in_band = in_band.to(device, non_blocking=True)
        batch_size = int(x.size(0))
        with _autocast(device, use_amp):
            prediction = model(x)
            loss = criterion(prediction, target, carrier_mask, in_band)

        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        _merge_metric_values(
            metric_totals,
            _batch_metrics(prediction, target, carrier_mask, in_band),
            batch_size,
        )

    return (
        total_loss / max(1, total_samples),
        _finalize_metrics(metric_totals, total_samples),
    )


def _checkpoint_payload(
    model: NoiseFloorNet1D,
    model_kwargs: dict[str, Any],
    norm_mean: float,
    norm_std: float,
    epoch: int,
    val_metrics: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "model_kwargs": model_kwargs,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "reference_percentile": REFERENCE_PERCENTILE,
        "epoch": int(epoch),
        "val_metrics": val_metrics,
        "target": "N0 * gain_canal(f), exprimé relativement au percentile 5",
        "args": vars(args),
    }


def plot_training_history(
    history: list[dict[str, float]],
    output_path: Path,
    include_val: bool,
) -> None:
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    if include_val:
        axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Évolution de la loss")
    axes[0].grid(True, alpha=0.2)
    axes[0].legend()

    axes[1].plot(
        epochs,
        [row["train_global_floor_mae_db"] for row in history],
        label="train",
    )
    if include_val:
        axes[1].plot(
            epochs,
            [row["val_global_floor_mae_db"] for row in history],
            label="val",
        )
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Erreur (dB)")
    axes[1].set_title("Erreur absolue du plancher global")
    axes[1].grid(True, alpha=0.2)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_noise_floor(
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    true_floor_db: np.ndarray,
    predicted_floor_db: np.ndarray,
    carrier_mask: np.ndarray,
    output_path: Path,
    sample_id: int,
    reference_db: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    freq_mhz = np.asarray(freq_hz, dtype=np.float64) / 1e6
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.plot(freq_mhz, psd_db, color="#1f77b4", linewidth=0.65, label="PSD")
    ax.plot(
        freq_mhz,
        true_floor_db,
        color="#2ca02c",
        linewidth=1.6,
        label="Plancher vrai",
    )
    ax.plot(
        freq_mhz,
        predicted_floor_db,
        color="#d62728",
        linewidth=1.6,
        linestyle="--",
        label="Plancher estimé",
    )
    ax.axhline(
        reference_db,
        color="#777777",
        linewidth=0.7,
        linestyle=":",
        label="Référence (percentile 5)",
    )

    regions = np.flatnonzero(np.diff(np.concatenate(([0], carrier_mask.astype(np.int8), [0]))))
    for start, end in zip(regions[0::2], regions[1::2], strict=True):
        ax.axvspan(
            freq_mhz[start],
            freq_mhz[min(end, freq_mhz.size - 1)],
            color="#ff7f0e",
            alpha=0.15,
            linewidth=0,
        )

    y_floor = float(np.percentile(psd_db, 0.5))
    y_ceil = float(np.max(psd_db))
    ax.set_ylim(y_floor - 2.0, y_ceil + 3.0)
    ax.set_xlabel("Fréquence (MHz)")
    ax.set_ylabel("PSD (dB)")
    ax.set_title(
        f"Vue {sample_id} - plancher de bruit estimé "
        f"(global {np.median(predicted_floor_db):+.2f} dB)"
    )
    handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.2, label="PSD"),
        Line2D([0], [0], color="#2ca02c", linewidth=1.6, label="Plancher vrai"),
        Line2D(
            [0],
            [0],
            color="#d62728",
            linewidth=1.6,
            linestyle="--",
            label="Plancher estimé",
        ),
        Patch(facecolor="#ff7f0e", alpha=0.20, label="Porteuses"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def save_predictions(
    model: NoiseFloorNet1D,
    loader: DataLoader,
    data: LoadedNoiseFloorDataset,
    output_dir: Path,
    device: torch.device,
    use_amp: bool,
    plot_count: int,
) -> None:
    predictions_dir = output_dir / "predictions"
    plots_dir = output_dir / "prediction_plots"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    if plot_count > 0:
        plots_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    plotted = 0
    for x, target, carrier_mask, in_band, sample_ids in loader:
        x = x.to(device, non_blocking=True)
        with _autocast(device, use_amp):
            prediction = model(x)
        prediction = prediction.float().cpu().numpy()[:, 0]
        target = target.numpy()[:, 0]
        carrier_mask = carrier_mask.numpy()[:, 0].astype(bool)
        in_band = in_band.numpy()[:, 0].astype(bool)

        for batch_index, sample_id in enumerate(sample_ids.tolist()):
            sample_id = int(sample_id)
            sample_index = data.sample_to_index[sample_id]
            reference_db = float(data.reference_db[sample_index])
            psd_db = data.x_rel[sample_index].astype(np.float64) + reference_db
            true_floor_db = target[batch_index].astype(np.float64) + reference_db
            pred_floor_db = prediction[batch_index].astype(np.float64) + reference_db
            in_band_values = pred_floor_db[in_band[batch_index]]
            global_floor_db = (
                float(np.median(in_band_values))
                if in_band_values.size
                else reference_db
            )

            np.savez_compressed(
                predictions_dir / f"sample_{sample_id:06d}.npz",
                freq_hz=data.freq_hz,
                psd_db=psd_db.astype(np.float32),
                true_floor_db=true_floor_db.astype(np.float32),
                pred_floor_db=pred_floor_db.astype(np.float32),
                carrier_mask=carrier_mask[batch_index].astype(np.uint8),
                in_band=in_band[batch_index].astype(np.uint8),
                reference_db=np.float64(reference_db),
                global_floor_db=np.float64(global_floor_db),
            )

            if plotted < plot_count:
                plot_noise_floor(
                    data.freq_hz,
                    psd_db,
                    true_floor_db,
                    pred_floor_db,
                    carrier_mask[batch_index],
                    plots_dir / f"sample_{sample_id:06d}.png",
                    sample_id,
                    reference_db,
                )
                plotted += 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Entraîne un réseau 1D qui estime le plancher de bruit d'une PSD "
            "de transpondeur."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("simulated_spectra"))
    parser.add_argument(
        "--extra-data-dir",
        type=Path,
        action="append",
        default=None,
        help="Dataset supplémentaire concaténé à --data-dir ; option répétable.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/noise_floor"),
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint de départ pour un affinage : poids, normalisation et "
            "tête de sortie sont rechargés, puis l'entraînement continue."
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument(
        "--carrier-weight",
        type=float,
        default=0.5,
        help="Poids relatif des bins de porteuses dans la régression.",
    )
    parser.add_argument(
        "--smooth-weight",
        type=float,
        default=0.02,
        help="Poids de la pénalité de courbure du plancher prédit.",
    )
    parser.add_argument(
        "--global-weight",
        type=float,
        default=0.5,
        help="Poids de la contrainte sur le niveau moyen dans la bande.",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mixed precision sur CUDA.",
    )
    parser.add_argument("--prediction-plots", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.epochs <= 0:
        raise SystemExit("--epochs doit être > 0.")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size doit être > 0.")
    if args.depth < 1:
        raise SystemExit("--depth doit être >= 1.")
    if not (0.0 <= args.carrier_weight <= 1.0):
        raise SystemExit("--carrier-weight doit être dans [0, 1].")

    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    data = load_noise_floor_dataset(
        args.data_dir,
        max_samples=args.max_samples,
    )
    if args.extra_data_dir:
        for extra_path in args.extra_data_dir:
            extra_data = load_noise_floor_dataset(
                extra_path,
                max_samples=args.max_samples,
            )
            data = concat_noise_floor_datasets(data, extra_data)
            print(f"Dataset       : {len(data.sample_ids)} vues (+ {extra_path})")

    n_bins = int(data.freq_hz.size)
    downsampling = 2 ** max(0, args.depth - 1)
    if n_bins % downsampling != 0:
        print(
            f"Attention : {n_bins} bins n'est pas divisible par "
            f"2^(depth-1)={downsampling} ; une interpolation finale est "
            "appliquée."
        )

    train_indices, val_indices, test_indices = split_indices(
        len(data.sample_ids),
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    init_checkpoint: dict[str, Any] | None = None
    if args.init_checkpoint is not None:
        init_path = Path(args.init_checkpoint)
        if not init_path.is_file():
            raise SystemExit(f"Checkpoint initial introuvable : {init_path}")
        init_checkpoint = torch.load(
            init_path,
            map_location=device,
            weights_only=False,
        )
        norm_mean = float(init_checkpoint["norm_mean"])
        norm_std = float(init_checkpoint["norm_std"])
        if norm_std < 1e-8:
            norm_std = 1.0
    else:
        norm_mean, norm_std = compute_input_normalization(
            data, train_indices
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(
        NoiseFloorDataset(data, train_indices, norm_mean, norm_std),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        NoiseFloorDataset(data, val_indices, norm_mean, norm_std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        NoiseFloorDataset(data, test_indices, norm_mean, norm_std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model_kwargs = {
        "in_channels": 1,
        "base_channels": args.base_channels,
        "depth": args.depth,
        "dropout": args.dropout,
    }
    model = NoiseFloorNet1D(**model_kwargs).to(device)
    if init_checkpoint is not None:
        saved_kwargs = init_checkpoint.get("model_kwargs", {})
        if saved_kwargs != model_kwargs:
            raise SystemExit(
                "Architecture incompatible avec --init-checkpoint : "
                f"{saved_kwargs} != {model_kwargs}."
            )
        model.load_state_dict(init_checkpoint["model_state"])
    n_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if init_checkpoint is None:
        # Initialise la sortie au niveau moyen observé : accélère le début de
        # l'apprentissage, surtout avec un Huber de faible largeur.
        target_mean = float(
            data.target_rel[np.asarray(train_indices, dtype=np.int64)]
            .mean()
        )
        with torch.no_grad():
            model.head.bias.fill_(target_mean)

    criterion = NoiseFloorLoss(
        carrier_weight=args.carrier_weight,
        smooth_weight=args.smooth_weight,
        global_weight=args.global_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.01,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
    print(f"Device        : {device}" + (f" ({device_name})" if device_name else ""))
    print(f"PyTorch       : {torch.__version__}")
    print(f"CUDA          : {torch.version.cuda}")
    print(f"Vues          : {len(data.sample_ids)}")
    print(
        f"Découpage     : train={len(train_indices)}, "
        f"val={len(val_indices)}, test={len(test_indices)}"
    )
    print(f"Normalisation : mean={norm_mean:.4f}, std={norm_std:.4f}")
    print(f"Référence     : percentile {REFERENCE_PERCENTILE:.1f}")
    print(f"Paramètres    : {n_parameters:,}")
    if init_checkpoint is not None:
        print(f"Affinage depuis: {args.init_checkpoint}")
    print(f"AMP           : {use_amp}")

    training_info = {
        "args": vars(args),
        "device": str(device),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "n_samples": int(len(data.sample_ids)),
        "n_train": int(len(train_indices)),
        "n_val": int(len(val_indices)),
        "n_test": int(len(test_indices)),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "reference_percentile": REFERENCE_PERCENTILE,
        "target": "N0 * gain_canal(f), exprimé relativement au percentile 5",
        "model_parameters": n_parameters,
        "model_kwargs": model_kwargs,
        "initialized_from": (
            str(args.init_checkpoint)
            if args.init_checkpoint is not None
            else None
        ),
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(training_info, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    (output_dir / "split.json").write_text(
        json.dumps(
            {
                "train": [int(data.sample_ids[index]) for index in train_indices],
                "val": [int(data.sample_ids[index]) for index in val_indices],
                "test": [int(data.sample_ids[index]) for index in test_indices],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    history_path = output_dir / "history.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "train_mae_db_in_band",
        "train_global_floor_mae_db",
        "val_loss",
        "val_mae_db_in_band",
        "val_global_floor_mae_db",
        "lr",
        "epoch_time_s",
    ]
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    best_mae = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history_rows: list[dict[str, float]] = []

    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            start_time = time.perf_counter()
            train_loss, train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                use_amp,
                args.grad_clip,
            )
            val_loss, val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device,
                use_amp,
            )
            scheduler.step()
            epoch_time = time.perf_counter() - start_time
            current_lr = float(optimizer.param_groups[0]["lr"])

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_mae_db_in_band": train_metrics["mae_db_in_band"],
                "train_global_floor_mae_db": train_metrics[
                    "global_floor_mae_db"
                ],
                "val_loss": val_loss,
                "val_mae_db_in_band": val_metrics["mae_db_in_band"],
                "val_global_floor_mae_db": val_metrics[
                    "global_floor_mae_db"
                ],
                "lr": current_lr,
                "epoch_time_s": epoch_time,
            }
            writer.writerow(row)
            history_file.flush()
            history_rows.append(row)

            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"train loss {train_loss:.4f} "
                f"MAE {train_metrics['mae_db_in_band']:.4f} dB "
                f"global {train_metrics['global_floor_mae_db']:.4f} dB | "
                f"val loss {val_loss:.4f} "
                f"MAE {val_metrics['mae_db_in_band']:.4f} dB "
                f"global {val_metrics['global_floor_mae_db']:.4f} dB | "
                f"lr {current_lr:.2e} | {epoch_time:.2f}s"
            )

            if val_metrics["mae_db_in_band"] < best_mae - 1e-5:
                best_mae = float(val_metrics["mae_db_in_band"])
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    _checkpoint_payload(
                        model,
                        model_kwargs,
                        norm_mean,
                        norm_std,
                        epoch,
                        val_metrics,
                        args,
                    ),
                    best_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(
                        f"Early stopping à l'epoch {epoch} "
                        f"(meilleure epoch : {best_epoch}, "
                        f"MAE val {best_mae:.4f} dB)."
                    )
                    break

    if not best_path.exists():
        best_epoch = int(history_rows[-1]["epoch"])
        best_mae = float(history_rows[-1]["val_mae_db_in_band"])
        torch.save(
            _checkpoint_payload(
                model,
                model_kwargs,
                norm_mean,
                norm_std,
                best_epoch,
                {
                    "mae_db_in_band": best_mae,
                    "global_floor_mae_db": float(
                        history_rows[-1]["val_global_floor_mae_db"]
                    ),
                },
                args,
            ),
            best_path,
        )

    torch.save(
        _checkpoint_payload(
            model,
            model_kwargs,
            norm_mean,
            norm_std,
            int(history_rows[-1]["epoch"]),
            {
                "mae_db_in_band": float(history_rows[-1]["val_mae_db_in_band"]),
                "global_floor_mae_db": float(
                    history_rows[-1]["val_global_floor_mae_db"]
                ),
            },
            args,
        ),
        last_path,
    )

    try:
        plot_training_history(
            history_rows,
            output_dir / "training_curves.png",
            include_val=len(val_indices) > 0,
        )
        print(f"Courbes       : {output_dir / 'training_curves.png'}")
    except ImportError:
        print("matplotlib indisponible : courbes non générées.")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    test_metrics: dict[str, Any] = {"best_epoch": best_epoch}
    if len(test_indices) > 0:
        test_loss, metrics = evaluate(
            model,
            test_loader,
            criterion,
            device,
            use_amp,
        )
        test_metrics.update(metrics)
        test_metrics["loss"] = float(test_loss)
        (output_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        save_predictions(
            model,
            test_loader,
            data,
            output_dir,
            device,
            use_amp,
            args.prediction_plots,
        )
        print(
            f"Test          : loss {test_loss:.4f} | "
            f"MAE {metrics['mae_db_in_band']:.4f} dB | "
            f"RMSE {metrics['rmse_db_in_band']:.4f} dB | "
            f"global {metrics['global_floor_mae_db']:.4f} dB"
        )
    else:
        (output_dir / "test_metrics.json").write_text(
            json.dumps({"note": "aucun jeu de test"}, indent=2),
            encoding="utf-8",
        )

    print(f"Checkpoint    : {best_path}")
    print(f"Historique    : {history_path}")
    print(f"Métriques test: {output_dir / 'test_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

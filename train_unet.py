#!/usr/bin/env python3
"""Entraînement d'un U-Net 1D sur les spectres de transpondeur simulés.

Le script :

1. charge un dataset produit par ``simulate_transponder.py`` ;
2. normalise les PSD avec les statistiques du jeu d'entraînement ;
3. entraîne un U-Net 1D à prédire le masque des porteuses ;
4. évalue le modèle sur un jeu de test ;
5. sauvegarde les intervalles prédits, les métriques et des figures de contrôle.

Exemple :
    python train_unet.py \
        --data-dir simulated_spectra \
        --output-dir runs/unet \
        --epochs 100 \
        --batch-size 8 \
        --amp
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from carriers_io import write_carriers_for_view
from unet1d import (
    BCEDiceLoss,
    UNet1D,
    binary_metrics,
    count_parameters,
    mask_to_intervals,
    match_intervals,
    merge_stats,
    metrics_from_stats,
    segmentation_stats,
)


@dataclass
class LoadedDataset:
    """Dataset chargé en mémoire."""

    x: np.ndarray
    y: np.ndarray
    freq_hz: np.ndarray
    sample_ids: np.ndarray
    intervals: list[np.ndarray]
    transponder_start_hz: float
    transponder_end_hz: float
    config: dict[str, Any]
    sample_to_index: dict[int, int]


class SpectrumDataset(Dataset):
    """Dataset PyTorch avec normalisation globale."""

    def __init__(
        self,
        data: LoadedDataset,
        indices: np.ndarray,
        mean: float,
        std: float,
    ) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = float(mean)
        self.std = float(std) if std > 1e-8 else 1.0

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        x = ((self.data.x[index] - self.mean) / self.std).astype(np.float32)
        y = self.data.y[index].astype(np.float32)
        sample_id = int(self.data.sample_ids[index])
        return (
            torch.from_numpy(x[None, :]),
            torch.from_numpy(y[None, :]),
            torch.tensor(sample_id, dtype=torch.long),
        )


def load_dataset(data_dir: Path, max_samples: int = 0) -> LoadedDataset:
    """Charge les fichiers .npz d'un dataset simulé."""

    spectra_dir = data_dir / "spectra"
    if not spectra_dir.is_dir():
        raise FileNotFoundError(f"Dossier de spectres introuvable : {spectra_dir}")

    files = sorted(spectra_dir.glob("sample_*.npz"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier sample_*.npz dans {spectra_dir}")
    if max_samples > 0:
        files = files[:max_samples]

    config_path = data_dir / "config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    sample_ids: list[int] = []
    intervals: list[np.ndarray] = []
    freq_ref: np.ndarray | None = None
    transponder_start = -0.5 * float(config.get("transponder_bw_hz", 72e6))
    transponder_end = 0.5 * float(config.get("transponder_bw_hz", 72e6))

    for path in files:
        with np.load(path) as data:
            freq = data["freq_hz"].astype(np.float32)
            if freq_ref is None:
                freq_ref = freq
                if "transponder_start_hz" in data:
                    transponder_start = float(data["transponder_start_hz"])
                    transponder_end = float(data["transponder_end_hz"])
            elif freq.shape != freq_ref.shape or not np.allclose(freq, freq_ref):
                raise ValueError(f"Axe fréquentiel incohérent dans {path}.")

            x_list.append(data["psd_db"].astype(np.float32))
            y_list.append(data["mask"].astype(np.float32))
            sample_ids.append(int(path.stem.rsplit("_", 1)[-1]))
            intervals.append(data["intervals_hz"].astype(np.float64))

    sample_ids_array = np.asarray(sample_ids, dtype=np.int64)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Identifiants de vues dupliqués dans le dataset.")

    x = np.stack(x_list, axis=0)
    y = np.stack(y_list, axis=0)
    return LoadedDataset(
        x=x,
        y=y,
        freq_hz=freq_ref if freq_ref is not None else np.empty(0, dtype=np.float32),
        sample_ids=sample_ids_array,
        intervals=intervals,
        transponder_start_hz=transponder_start,
        transponder_end_hz=transponder_end,
        config=config,
        sample_to_index={int(sample_id): index for index, sample_id in enumerate(sample_ids)},
    )


def concat_datasets(
    primary: LoadedDataset,
    extra: LoadedDataset,
) -> LoadedDataset:
    """Concatène deux datasets en réindexant les identifiants du second.

    Les deux jeux doivent partager le même axe fréquentiel et le même
    transpondeur. Les identifiants de ``extra`` sont décalés pour rester
    uniques.
    """

    if primary.freq_hz.shape != extra.freq_hz.shape or not np.allclose(
        primary.freq_hz,
        extra.freq_hz,
    ):
        raise ValueError("Axes fréquentiels incompatibles entre les datasets.")
    if not (
        np.isclose(primary.transponder_start_hz, extra.transponder_start_hz)
        and np.isclose(primary.transponder_end_hz, extra.transponder_end_hz)
    ):
        raise ValueError("Transpondeurs incompatibles entre les datasets.")

    offset = int(primary.sample_ids.max()) + 1 if primary.sample_ids.size else 0
    extra_ids = np.arange(
        offset,
        offset + int(len(extra.sample_ids)),
        dtype=np.int64,
    )
    sample_ids = np.concatenate([primary.sample_ids, extra_ids])
    intervals = list(primary.intervals) + list(extra.intervals)
    return LoadedDataset(
        x=np.concatenate([primary.x, extra.x], axis=0),
        y=np.concatenate([primary.y, extra.y], axis=0),
        freq_hz=primary.freq_hz,
        sample_ids=sample_ids,
        intervals=intervals,
        transponder_start_hz=primary.transponder_start_hz,
        transponder_end_hz=primary.transponder_end_hz,
        config=primary.config,
        sample_to_index={
            int(sample_id): index
            for index, sample_id in enumerate(sample_ids.tolist())
        },
    )


def split_indices(
    n_samples: int,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Découpe les indices en train/val/test de façon déterministe."""

    if not (0.0 <= val_fraction < 1.0):
        raise ValueError("val_fraction doit être dans [0, 1[.")
    if not (0.0 <= test_fraction < 1.0):
        raise ValueError("test_fraction doit être dans [0, 1[.")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction doit être < 1.")
    if n_samples < 3 and (val_fraction > 0 or test_fraction > 0):
        raise ValueError("Au moins 3 vues sont nécessaires avec val/test.")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples)

    n_test = int(round(n_samples * test_fraction))
    n_val = int(round(n_samples * val_fraction))
    if test_fraction > 0:
        n_test = max(1, n_test)
    if val_fraction > 0:
        n_val = max(1, n_val)

    while n_test + n_val >= n_samples:
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break

    test = permutation[:n_test]
    val = permutation[n_test : n_test + n_val]
    train = permutation[n_test + n_val :]
    if train.size == 0:
        raise ValueError("Le découpage ne laisse aucune vue d'entraînement.")
    return train, val, test


def compute_normalization(
    data: LoadedDataset,
    train_indices: np.ndarray,
) -> tuple[float, float]:
    train_x = data.x[train_indices]
    mean = float(train_x.mean())
    std = float(train_x.std())
    if std < 1e-8:
        std = 1.0
    return mean, std


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais aucun GPU n'est disponible.")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=enabled,
    )


def train_one_epoch(
    model: UNet1D,
    loader: DataLoader,
    criterion: BCEDiceLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    threshold: float,
    grad_clip: float,
) -> tuple[float, dict[str, float]]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        batch_size = int(x.size(0))

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        merge_stats(stats, segmentation_stats(logits.detach(), y, threshold))

    return total_loss / max(1, total_samples), metrics_from_stats(stats)


@torch.no_grad()
def evaluate(
    model: UNet1D,
    loader: DataLoader,
    criterion: BCEDiceLoss,
    device: torch.device,
    use_amp: bool,
    threshold: float,
) -> tuple[float, dict[str, float], dict[str, int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        batch_size = int(x.size(0))
        with _autocast(device, use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        merge_stats(stats, segmentation_stats(logits, y, threshold))

    return total_loss / max(1, total_samples), metrics_from_stats(stats), stats


@torch.no_grad()
def _collect_validation_probabilities(
    model: UNet1D,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Calcule les probabilités et masques vrais du jeu de validation."""

    model.eval()
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sample_ids: list[int] = []
    for x, y, ids in loader:
        x = x.to(device, non_blocking=True)
        with _autocast(device, use_amp):
            logits = model(x)
        probability_batch = (
            torch.sigmoid(logits).float().cpu().numpy()[:, 0]
        )
        target_batch = y.cpu().numpy()[:, 0].astype(bool)
        for batch_index, sample_id in enumerate(ids.tolist()):
            probabilities.append(probability_batch[batch_index])
            targets.append(target_batch[batch_index])
            sample_ids.append(int(sample_id))
    return probabilities, targets, sample_ids


def tune_postprocessing(
    model: UNet1D,
    loader: DataLoader,
    data: LoadedDataset,
    device: torch.device,
    use_amp: bool,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Choisit seuil et post-traitement qui maximisent la séparation.

    Le critère principal est le taux de vues où toutes les porteuses sont
    séparées correctement (aucune manquée, aucune fausse alarme). Les
    métriques porteuses servent de départage.
    """

    probabilities, targets, sample_ids = _collect_validation_probabilities(
        model, loader, device, use_amp
    )
    if not sample_ids:
        raise ValueError("Jeu de validation vide.")

    thresholds = [round(0.40 + 0.05 * index, 2) for index in range(12)]
    min_bins_options = [2, 3, 4, 5, 6]
    max_hole_options = [0, 1]

    best_key: tuple[float, float, float, int] | None = None
    best_config: dict[str, Any] | None = None

    for threshold in thresholds:
        for min_bins in min_bins_options:
            for max_hole in max_hole_options:
                strict_success = 0
                matched = 0
                missed = 0
                extra = 0
                n_true = 0
                for probability, target, sample_id in zip(
                    probabilities, targets, sample_ids, strict=True
                ):
                    predicted_intervals, predicted_mask = mask_to_intervals(
                        probability >= threshold,
                        data.freq_hz,
                        data.transponder_start_hz,
                        data.transponder_end_hz,
                        min_bins=min_bins,
                        max_hole_bins=max_hole,
                        return_clean_mask=True,
                    )
                    sample_index = data.sample_to_index[int(sample_id)]
                    match = match_intervals(
                        data.intervals[sample_index],
                        predicted_intervals,
                        iou_threshold=iou_threshold,
                    )
                    matched += match.n_matched
                    missed += match.n_missed
                    extra += match.n_extra
                    n_true += len(data.intervals[sample_index])
                    if match.n_missed == 0 and match.n_extra == 0:
                        strict_success += 1

                n_views = len(sample_ids)
                strict_rate = strict_success / n_views
                detection_rate = matched / n_true if n_true > 0 else 0.0
                denominator = 2 * matched + missed + extra
                carrier_f1 = 2 * matched / denominator if denominator > 0 else 0.0
                key = (strict_rate, carrier_f1, detection_rate, -extra)
                if best_key is None or key > best_key:
                    best_key = key
                    best_config = {
                        "threshold": threshold,
                        "min_interval_bins": min_bins,
                        "max_hole_bins": max_hole,
                        "iou_threshold": iou_threshold,
                        "val_strict_success": strict_success,
                        "val_strict_rate": strict_rate,
                        "val_carrier_f1": carrier_f1,
                        "val_detection_rate": detection_rate,
                        "val_missed": missed,
                        "val_extra": extra,
                    }

    assert best_config is not None
    return best_config


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Objet non sérialisable : {type(value)}")


def _checkpoint_payload(
    model: UNet1D,
    model_kwargs: dict[str, Any],
    norm_mean: float,
    norm_std: float,
    epoch: int,
    val_dice: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "model_kwargs": model_kwargs,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "epoch": epoch,
        "val_dice": val_dice,
        "args": vars(args),
    }


def plot_prediction(
    data: LoadedDataset,
    index: int,
    predicted_intervals: np.ndarray,
    true_intervals: np.ndarray,
    output_path: Path,
    threshold: float,
    sample_metrics: Any | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    freq_mhz = data.freq_hz.astype(np.float64) / 1e6
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.plot(freq_mhz, data.x[index], color="#1f77b4", linewidth=0.65, label="PSD")

    y_floor = float(np.percentile(data.x[index], 0.5))
    y_ceil = float(np.max(data.x[index]))
    truth_y = y_ceil + 1.4

    for start, end in predicted_intervals:
        ax.axvspan(
            start / 1e6,
            end / 1e6,
            color="#ff7f0e",
            alpha=0.18,
            linewidth=0,
        )
    for start, end in true_intervals:
        ax.hlines(
            truth_y,
            start / 1e6,
            end / 1e6,
            color="#2ca02c",
            linewidth=3.0,
        )

    ax.axvline(
        data.transponder_start_hz / 1e6,
        color="black",
        linestyle="--",
        linewidth=0.7,
    )
    ax.axvline(
        data.transponder_end_hz / 1e6,
        color="black",
        linestyle="--",
        linewidth=0.7,
    )
    ax.set_xlim(-data.config.get("sample_rate_hz", 80e6) / 2e6, data.config.get("sample_rate_hz", 80e6) / 2e6)
    ax.set_ylim(y_floor - 2.0, y_ceil + 3.5)
    ax.set_xlabel("Fréquence (MHz)")
    ax.set_ylabel("PSD (dB)")

    title = (
        f"Vue {int(data.sample_ids[index])} - "
        f"{len(true_intervals)} porteuses vraies, "
        f"{len(predicted_intervals)} prédites - "
        f"seuil {threshold:.2f}"
    )
    if sample_metrics is not None:
        title += (
            f" - Dice {sample_metrics.dice:.4f}"
            f" - IoU {sample_metrics.iou:.4f}"
        )
    ax.set_title(title)

    handles = [
        Patch(facecolor="#ff7f0e", alpha=0.30, label="Prédiction"),
        Line2D([0], [0], color="#2ca02c", linewidth=3, label="Vérité terrain"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_training_history(
    history: list[dict[str, float]],
    output_path: Path,
    include_val: bool,
) -> None:
    """Trace les courbes de loss et de Dice du run."""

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

    axes[1].plot(epochs, [row["train_dice"] for row in history], label="train")
    if include_val:
        axes[1].plot(epochs, [row["val_dice"] for row in history], label="val")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0.0, 1.01)
    axes[1].set_title("Évolution du Dice")
    axes[1].grid(True, alpha=0.2)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def save_predictions(
    model: UNet1D,
    loader: DataLoader,
    data: LoadedDataset,
    output_dir: Path,
    device: torch.device,
    use_amp: bool,
    args: argparse.Namespace,
) -> dict[str, float]:
    """Écrit les masques et intervalles prédits pour chaque vue du loader."""

    predictions_dir = output_dir / "predictions"
    carriers_dir = output_dir / "carriers"
    plots_dir = output_dir / "prediction_plots"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    carriers_dir.mkdir(parents=True, exist_ok=True)
    if args.prediction_plots > 0:
        plots_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    records_path = output_dir / "test_predictions.jsonl"
    plot_count = 0
    n_predicted = 0

    with records_path.open("w", encoding="utf-8") as records_file:
        for x, y, sample_ids in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast(device, use_amp):
                logits = model(x)
            probabilities = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
            targets = y.cpu().numpy()[:, 0].astype(bool)

            for batch_index, sample_id in enumerate(sample_ids.tolist()):
                sample_index = data.sample_to_index[int(sample_id)]
                probability = probabilities[batch_index]
                true_mask = targets[batch_index]
                predicted_intervals, predicted_mask = mask_to_intervals(
                    probability >= args.threshold,
                    data.freq_hz,
                    data.transponder_start_hz,
                    data.transponder_end_hz,
                    min_bins=args.min_interval_bins,
                    max_hole_bins=args.max_hole_bins,
                    return_clean_mask=True,
                )
                true_intervals = data.intervals[sample_index]
                sample_metrics = binary_metrics(predicted_mask, true_mask)

                np.savez_compressed(
                    predictions_dir / f"sample_{int(sample_id):06d}.npz",
                    freq_hz=data.freq_hz,
                    probability=probability.astype(np.float32),
                    pred_mask=predicted_mask.astype(np.uint8),
                    true_mask=true_mask.astype(np.uint8),
                    pred_intervals_hz=predicted_intervals,
                    true_intervals_hz=true_intervals,
                )
                write_carriers_for_view(
                    output_dir=carriers_dir,
                    sample_id=int(sample_id),
                    intervals_hz=predicted_intervals,
                    freq_hz=data.freq_hz,
                    psd_db=data.x[sample_index],
                    probability=probability,
                    transponder_start_hz=data.transponder_start_hz,
                    transponder_end_hz=data.transponder_end_hz,
                    threshold=args.threshold,
                    min_interval_bins=args.min_interval_bins,
                    max_hole_bins=args.max_hole_bins,
                    spectrum_file=(
                        f"spectra/sample_{int(sample_id):06d}.npz"
                    ),
                )

                record = {
                    "sample_id": int(sample_id),
                    "n_true": int(len(true_intervals)),
                    "n_pred": int(len(predicted_intervals)),
                    "dice": float(sample_metrics.dice),
                    "iou": float(sample_metrics.iou),
                    "precision": float(sample_metrics.precision),
                    "recall": float(sample_metrics.recall),
                    "pred_intervals_hz": predicted_intervals.tolist(),
                    "true_intervals_hz": true_intervals.tolist(),
                }
                records_file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

                if plot_count < args.prediction_plots:
                    plot_prediction(
                        data,
                        sample_index,
                        predicted_intervals,
                        true_intervals,
                        plots_dir / f"sample_{int(sample_id):06d}.png",
                        args.threshold,
                        sample_metrics,
                    )
                    plot_count += 1
                n_predicted += 1

    return {
        "n_test": float(n_predicted),
        "prediction_plots": float(plot_count),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entraîne un U-Net 1D sur des spectres de transpondeur.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("simulated_spectra"))
    parser.add_argument(
        "--extra-data-dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Dataset supplémentaire concaténé à --data-dir ; option "
            "répétable."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/unet"))
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint de départ pour un affinage : poids, normalisation et "
            "architecture sont rechargés, puis l'entraînement continue."
        ),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--loss",
        choices=("bce", "dice", "bce_dice"),
        default="bce_dice",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--min-interval-bins", type=int, default=3)
    parser.add_argument(
        "--max-hole-bins",
        type=int,
        default=0,
        help="Trous internes rebouchés ; 0 préserve les gaps étroits.",
    )
    parser.add_argument(
        "--gap-weight",
        type=float,
        default=0.0,
        help="Pondération BCE des bins de gap proches des porteuses.",
    )
    parser.add_argument("--gap-radius", type=int, default=2)
    parser.add_argument("--prediction-plots", type=int, default=3)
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
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help="Désactive la pondération de la classe positive dans la BCE.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.epochs <= 0:
        raise SystemExit("--epochs doit être > 0.")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size doit être > 0.")

    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    data = load_dataset(args.data_dir, max_samples=args.max_samples)
    if args.extra_data_dir:
        for extra_path in args.extra_data_dir:
            extra_data = load_dataset(
                extra_path,
                max_samples=args.max_samples,
            )
            data = concat_datasets(data, extra_data)
            print(
                f"Dataset       : {len(data.sample_ids)} vues "
                f"(+ {extra_path})"
            )

    n_fft = int(data.x.shape[-1])
    downsampling = 2**args.depth
    if n_fft % downsampling != 0:
        raise SystemExit(
            f"n_fft={n_fft} (longueur d'une vue) doit être divisible par "
            f"2^depth={downsampling}. Réduisez --depth."
        )
    if n_fft // downsampling < 4:
        raise SystemExit(
            f"n_fft={n_fft} est trop petit pour --depth={args.depth} : "
            f"le goulot ferait {n_fft // downsampling} bins."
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
        norm_mean, norm_std = compute_normalization(data, train_indices)
    pos_weight = None
    if not args.no_pos_weight:
        train_targets = data.y[train_indices]
        positives = float(train_targets.sum())
        negatives = float(train_targets.size - positives)
        pos_weight = negatives / max(1.0, positives)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device_name = ""
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    print(f"Device        : {device}" + (f" ({device_name})" if device_name else ""))
    print(f"PyTorch       : {torch.__version__}")
    print(f"CUDA          : {torch.version.cuda}")
    print(f"Vues          : {len(data.sample_ids)}")
    print(
        f"Découpage     : train={len(train_indices)}, "
        f"val={len(val_indices)}, test={len(test_indices)}"
    )
    print(f"Normalisation : mean={norm_mean:.4f}, std={norm_std:.4f}")
    if init_checkpoint is not None:
        print(f"Affinage depuis: {args.init_checkpoint}")
    print(f"pos_weight    : {pos_weight}")
    print(f"AMP           : {use_amp}")
    if len(data.sample_ids) < 200:
        print(
            "Attention : dataset petit (< 200 vues). Générer davantage de "
            "spectres est recommandé pour la généralisation."
        )

    train_dataset = SpectrumDataset(data, train_indices, norm_mean, norm_std)
    val_dataset = SpectrumDataset(data, val_indices, norm_mean, norm_std)
    test_dataset = SpectrumDataset(data, test_indices, norm_mean, norm_std)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model_kwargs = {
        "in_channels": 1,
        "out_channels": 1,
        "base_channels": args.base_channels,
        "depth": args.depth,
        "dropout": args.dropout,
    }
    model = UNet1D(**model_kwargs).to(device)
    if init_checkpoint is not None:
        saved_kwargs = init_checkpoint.get("model_kwargs", {})
        if saved_kwargs != model_kwargs:
            raise SystemExit(
                "Architecture incompatible avec --init-checkpoint : "
                f"{saved_kwargs} != {model_kwargs}."
            )
        model.load_state_dict(init_checkpoint["model_state"])
    print(f"Paramètres    : {count_parameters(model):,}")

    if args.loss == "bce":
        bce_weight, dice_weight = 1.0, 0.0
    elif args.loss == "dice":
        bce_weight, dice_weight = 0.0, 1.0
    else:
        bce_weight, dice_weight = 0.5, 0.5
    criterion = BCEDiceLoss(
        pos_weight=pos_weight,
        bce_weight=bce_weight,
        dice_weight=dice_weight,
        gap_weight=args.gap_weight,
        gap_radius=args.gap_radius,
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
        "pos_weight": pos_weight,
        "model_parameters": count_parameters(model),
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
        "train_dice",
        "train_iou",
        "train_precision",
        "train_recall",
        "val_loss",
        "val_dice",
        "val_iou",
        "val_precision",
        "val_recall",
        "lr",
        "epoch_time_s",
    ]

    best_val_dice = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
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
                args.threshold,
                args.grad_clip,
            )
            val_loss, val_metrics, _ = evaluate(
                model,
                val_loader,
                criterion,
                device,
                use_amp,
                args.threshold,
            )
            scheduler.step()
            epoch_time = time.perf_counter() - start_time
            current_lr = float(optimizer.param_groups[0]["lr"])

            # Sans jeu de validation, on pilote la sélection du modèle et
            # l'early stopping avec les métriques d'entraînement.
            monitored_metrics = (
                val_metrics if len(val_indices) > 0 else train_metrics
            )
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_dice": train_metrics["dice"],
                "train_iou": train_metrics["iou"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "val_loss": val_loss,
                "val_dice": val_metrics["dice"],
                "val_iou": val_metrics["iou"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "lr": current_lr,
                "epoch_time_s": epoch_time,
            }
            writer.writerow(row)
            history_file.flush()
            history_rows.append(row)

            if len(val_indices) > 0:
                print(
                    f"Epoch {epoch:03d}/{args.epochs:03d} | "
                    f"train loss {train_loss:.4f} dice {train_metrics['dice']:.4f} | "
                    f"val loss {val_loss:.4f} dice {val_metrics['dice']:.4f} "
                    f"iou {val_metrics['iou']:.4f} | "
                    f"lr {current_lr:.2e} | {epoch_time:.2f}s"
                )
            else:
                print(
                    f"Epoch {epoch:03d}/{args.epochs:03d} | "
                    f"train loss {train_loss:.4f} dice {train_metrics['dice']:.4f} "
                    f"iou {train_metrics['iou']:.4f} | "
                    f"lr {current_lr:.2e} | {epoch_time:.2f}s"
                )

            if monitored_metrics["dice"] > best_val_dice + 1e-5:
                best_val_dice = float(monitored_metrics["dice"])
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    _checkpoint_payload(
                        model,
                        model_kwargs,
                        norm_mean,
                        norm_std,
                        epoch,
                        best_val_dice,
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
                        f"dice de suivi : {best_val_dice:.4f})."
                    )
                    break

    torch.save(
        _checkpoint_payload(
            model,
            model_kwargs,
            norm_mean,
            norm_std,
            int(row["epoch"]),
            float(row["val_dice"] if len(val_indices) > 0 else row["train_dice"]),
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
    except ImportError:
        print("matplotlib indisponible : courbes d'entraînement non générées.")
    else:
        print(f"Courbes       : {output_dir / 'training_curves.png'}")

    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
    else:
        best_epoch = int(row["epoch"])
        best_val_dice = float(
            row["val_dice"] if len(val_indices) > 0 else row["train_dice"]
        )

    postprocess: dict[str, Any] | None = None
    if len(val_indices) > 0:
        print("Réglage du seuil et du post-traitement sur la validation ...")
        postprocess = tune_postprocessing(
            model,
            val_loader,
            data,
            device,
            use_amp,
        )
        args.threshold = float(postprocess["threshold"])
        args.min_interval_bins = int(postprocess["min_interval_bins"])
        args.max_hole_bins = int(postprocess["max_hole_bins"])
        print(
            f"Post-traitement: seuil {args.threshold:.2f}, "
            f"min_bins {args.min_interval_bins}, "
            f"max_hole {args.max_hole_bins} | "
            f"succès strict val {postprocess['val_strict_success']}"
            f"/{len(val_indices)} ({100.0 * postprocess['val_strict_rate']:.1f} %), "
            f"F1 porteuses {postprocess['val_carrier_f1']:.4f}"
        )

        for checkpoint_path in (best_path, last_path):
            if not checkpoint_path.exists():
                continue
            payload = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=False,
            )
            payload["postprocess"] = postprocess
            payload.setdefault("args", {})
            payload["args"]["threshold"] = args.threshold
            payload["args"]["min_interval_bins"] = args.min_interval_bins
            payload["args"]["max_hole_bins"] = args.max_hole_bins
            torch.save(payload, checkpoint_path)

        (output_dir / "postprocess.json").write_text(
            json.dumps(
                postprocess,
                indent=2,
                ensure_ascii=False,
                default=_json_default,
            ),
            encoding="utf-8",
        )
        training_config_path = output_dir / "training_config.json"
        if training_config_path.exists():
            training_config = json.loads(
                training_config_path.read_text(encoding="utf-8")
            )
            training_config["postprocess"] = postprocess
            training_config_path.write_text(
                json.dumps(
                    training_config,
                    indent=2,
                    ensure_ascii=False,
                    default=_json_default,
                ),
                encoding="utf-8",
            )

    test_metrics: dict[str, Any] | None = None
    if len(test_indices) > 0:
        test_loss, test_metrics, test_stats = evaluate(
            model,
            test_loader,
            criterion,
            device,
            use_amp,
            args.threshold,
        )
        test_metrics = {
            "loss": float(test_loss),
            **test_metrics,
            **{f"count_{key}": float(value) for key, value in test_stats.items()},
            "best_epoch": float(best_epoch),
            "best_val_dice": float(best_val_dice),
        }
        if postprocess is not None:
            test_metrics["postprocess"] = postprocess
        (output_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        prediction_summary = save_predictions(
            model,
            test_loader,
            data,
            output_dir,
            device,
            use_amp,
            args,
        )
        print(
            f"Test          : loss {test_loss:.4f} dice {test_metrics['dice']:.4f} "
            f"iou {test_metrics['iou']:.4f} "
            f"precision {test_metrics['precision']:.4f} "
            f"recall {test_metrics['recall']:.4f}"
        )
        print(
            f"Prédictions   : {prediction_summary['n_test']:.0f} vues, "
            f"{prediction_summary['prediction_plots']:.0f} figures"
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

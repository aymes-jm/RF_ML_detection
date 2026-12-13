#!/usr/bin/env python3
"""Évalue le taux de succès d'un U-Net 1D sur de nouveaux spectres.

Le script génère (ou charge) un jeu de spectres **jamais vus à
l'entraînement**, exécute l'inférence du checkpoint, puis mesure :

- le succès au niveau du masque (Dice et IoU au-dessus de seuils) ;
- le succès au niveau des porteuses (toutes les porteuses retrouvées, sans
  fausse alarme) ;
- le succès global, qui combine les deux.

Exemples :
    # Génère 100 nouveaux spectres et évalue runs/unet/best.pt
    python evaluate_unet.py \\
        --checkpoint runs/unet/best.pt \\
        --reference-data-dir simulated_spectra \\
        --output-dir runs/unet/eval_100_new \\
        --n-samples 100 \\
        --generation-seed 2026

    # Évalue un dataset de spectres déjà généré
    python evaluate_unet.py \\
        --checkpoint runs/unet/best.pt \\
        --new-data-dir /chemin/vers/spectres_nouveaux \\
        --output-dir runs/unet/eval_100_new
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from carriers_io import write_carriers_for_view
from simulate_transponder import SimConfig, generate_dataset
from train_unet import (
    LoadedDataset,
    SpectrumDataset,
    _autocast,
    _json_default,
    load_dataset,
    plot_prediction,
    resolve_device,
)
from unet1d import (
    BinaryMetrics,
    IntervalMatch,
    UNet1D,
    binary_metrics,
    interval_iou,
    mask_to_intervals,
    match_intervals,
)


# ---------------------------------------------------------------------------
# Génération / chargement du jeu de test
# ---------------------------------------------------------------------------


def load_sim_config(dataset_dir: Path) -> SimConfig:
    """Recharge la configuration de simulation d'un dataset existant."""

    config_path = dataset_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration introuvable : {config_path}")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(SimConfig)}
    values = {key: value for key, value in raw.items() if key in allowed}
    if "rolloffs" in values:
        values["rolloffs"] = tuple(values["rolloffs"])
    return SimConfig(**values)


def prepare_new_dataset(
    reference_data_dir: Path,
    generated_dir: Path,
    n_samples: int,
    seed: int,
    regenerate: bool,
) -> Path:
    """Génère un jeu de spectres neuf avec la config du dataset de référence."""

    if n_samples <= 0:
        raise ValueError("n_samples doit être > 0.")
    if regenerate and generated_dir.exists():
        shutil.rmtree(generated_dir)

    existing = sorted((generated_dir / "spectra").glob("sample_*.npz"))
    config_path = generated_dir / "config.json"
    if len(existing) == n_samples and config_path.exists():
        print(f"Réutilisation des {n_samples} spectres de {generated_dir}")
        return generated_dir

    if generated_dir.exists():
        # Dataset incomplet ou taille différente : on repart de zéro.
        shutil.rmtree(generated_dir)

    cfg = load_sim_config(reference_data_dir)
    print(
        f"Génération de {n_samples} nouveaux spectres "
        f"(graine {seed}) dans {generated_dir} ..."
    )
    generate_dataset(
        cfg,
        n_samples=n_samples,
        seed=seed,
        output_dir=generated_dir,
        plot_count=0,
    )
    return generated_dir


# ---------------------------------------------------------------------------
# Inférence et métriques
# ---------------------------------------------------------------------------


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[UNet1D, dict[str, Any]]:
    """Reconstruit le modèle à partir d'un checkpoint d'entraînement."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model = UNet1D(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _load_carrier_metadata(
    data_dir: Path,
    sample_ids: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Charge SNR, rythme symbole et moyennage de chaque vue, par identifiant."""

    metadata: dict[int, dict[str, Any]] = {}
    for sample_id in sample_ids.tolist():
        path = data_dir / "spectra" / f"sample_{int(sample_id):06d}.npz"
        with np.load(path) as sample:
            metadata[int(sample_id)] = {
                "snr_db": np.asarray(
                    sample["carrier_snr_db"], dtype=np.float64
                ),
                "symbol_rate_hz": np.asarray(
                    sample["carrier_symbol_rate_hz"], dtype=np.float64
                ),
                "n_avg": (
                    int(sample["n_avg"]) if "n_avg" in sample else None
                ),
            }
    return metadata


def subset_dataset(data: LoadedDataset, sample_ids: list[int]) -> LoadedDataset:
    """Extrait un sous-ensemble de vues d'un dataset déjà chargé."""

    missing = [
        int(sample_id)
        for sample_id in sample_ids
        if int(sample_id) not in data.sample_to_index
    ]
    if missing:
        raise ValueError(f"Identifiants absents du dataset : {missing[:10]}")
    indices = np.asarray(
        [data.sample_to_index[int(sample_id)] for sample_id in sample_ids],
        dtype=np.int64,
    )
    subset_ids = data.sample_ids[indices]
    return LoadedDataset(
        x=data.x[indices],
        y=data.y[indices],
        freq_hz=data.freq_hz,
        sample_ids=subset_ids,
        intervals=[data.intervals[int(index)] for index in indices],
        transponder_start_hz=data.transponder_start_hz,
        transponder_end_hz=data.transponder_end_hz,
        config=data.config,
        sample_to_index={
            int(sample_id): index
            for index, sample_id in enumerate(subset_ids.tolist())
        },
    )


def _bin_label(value: float, edges: list[float], labels: list[str]) -> str:
    for index in range(len(labels)):
        if index == len(labels) - 1 or value < edges[index + 1]:
            return labels[index]
    return labels[-1]


def run_inference(
    model: UNet1D,
    data: LoadedDataset,
    data_dir: Path,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    threshold: float,
    min_interval_bins: int,
    max_hole_bins: int,
    output_dir: Path,
    save_predictions: bool,
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Exécute l'inférence et retourne un enregistrement par vue."""

    predictions_dir = output_dir / "predictions"
    carriers_dir = output_dir / "carriers"
    if save_predictions:
        predictions_dir.mkdir(parents=True, exist_ok=True)
        carriers_dir.mkdir(parents=True, exist_ok=True)

    carrier_metadata = _load_carrier_metadata(data_dir, data.sample_ids)

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for x, y, sample_ids in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast(device, use_amp):
                logits = model(x)
            probabilities = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
            targets = y.cpu().numpy()[:, 0].astype(bool)

            for batch_index, sample_id in enumerate(sample_ids.tolist()):
                sample_id = int(sample_id)
                sample_index = data.sample_to_index[sample_id]
                probability = probabilities[batch_index]
                true_mask = targets[batch_index]
                predicted_intervals, predicted_mask = mask_to_intervals(
                    probability >= threshold,
                    data.freq_hz,
                    data.transponder_start_hz,
                    data.transponder_end_hz,
                    min_bins=min_interval_bins,
                    max_hole_bins=max_hole_bins,
                    return_clean_mask=True,
                )
                true_intervals = data.intervals[sample_index]
                metrics = binary_metrics(predicted_mask, true_mask)
                match = match_intervals(true_intervals, predicted_intervals)

                snr_db = carrier_metadata[sample_id]["snr_db"]
                symbol_rate_hz = carrier_metadata[sample_id]["symbol_rate_hz"]
                n_avg = carrier_metadata[sample_id]["n_avg"]
                missed_fused = 0
                if predicted_intervals.size > 0:
                    for true_index in match.missed:
                        center = 0.5 * float(
                            true_intervals[true_index, 0]
                            + true_intervals[true_index, 1]
                        )
                        if np.any(
                            (predicted_intervals[:, 0] <= center)
                            & (center <= predicted_intervals[:, 1])
                        ):
                            missed_fused += 1
                extra_fragment = 0
                for pred_index in match.extra:
                    if np.any(
                        [
                            interval_iou(
                                predicted_intervals[pred_index],
                                true_interval,
                            )
                            > 0.0
                            for true_interval in true_intervals
                        ]
                    ):
                        extra_fragment += 1

                records.append(
                    {
                        "sample_id": sample_id,
                        "index": sample_index,
                        "n_true": int(true_intervals.shape[0]),
                        "n_pred": int(predicted_intervals.shape[0]),
                        "n_matched": match.n_matched,
                        "n_missed": match.n_missed,
                        "n_extra": match.n_extra,
                        "missed_fused": missed_fused,
                        "missed_absent": match.n_missed - missed_fused,
                        "extra_fragment": extra_fragment,
                        "extra_false": match.n_extra - extra_fragment,
                        "dice": float(metrics.dice),
                        "iou": float(metrics.iou),
                        "precision": float(metrics.precision),
                        "recall": float(metrics.recall),
                        "predicted_intervals": predicted_intervals,
                        "true_intervals": true_intervals,
                        "match": match,
                        "snr_db": snr_db,
                        "symbol_rate_hz": symbol_rate_hz,
                    }
                )

                if save_predictions:
                    np.savez_compressed(
                        predictions_dir / f"sample_{sample_id:06d}.npz",
                        freq_hz=data.freq_hz,
                        probability=probability.astype(np.float32),
                        pred_mask=predicted_mask.astype(np.uint8),
                        true_mask=true_mask.astype(np.uint8),
                        pred_intervals_hz=predicted_intervals,
                        true_intervals_hz=true_intervals,
                    )
                    write_carriers_for_view(
                        output_dir=carriers_dir,
                        sample_id=sample_id,
                        intervals_hz=predicted_intervals,
                        freq_hz=data.freq_hz,
                        psd_db=data.x[sample_index],
                        probability=probability,
                        transponder_start_hz=data.transponder_start_hz,
                        transponder_end_hz=data.transponder_end_hz,
                        threshold=threshold,
                        min_interval_bins=min_interval_bins,
                        max_hole_bins=max_hole_bins,
                        spectrum_file=(
                            f"spectra/sample_{sample_id:06d}.npz"
                        ),
                        n_avg=n_avg,
                        checkpoint=(
                            None
                            if checkpoint_path is None
                            else str(checkpoint_path)
                        ),
                    )

    if save_predictions and len(records) == 1:
        single_path = (
            carriers_dir
            / f"sample_{records[0]['sample_id']:06d}"
            / "carriers.json"
        )
        if single_path.is_file():
            shutil.copyfile(single_path, output_dir / "carriers.json")

    return records


# ---------------------------------------------------------------------------
# Agrégation et sorties
# ---------------------------------------------------------------------------


def _detection_breakdown(
    records: list[dict[str, Any]],
    edges: list[float],
    labels: list[str],
    key: str,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Taux de détection des porteuses par tranche de SNR ou de débit."""

    totals = {label: 0 for label in labels}
    matched = {label: 0 for label in labels}
    for record in records:
        values = np.asarray(record[key], dtype=np.float64) / scale
        match: IntervalMatch = record["match"]
        used = {true_index for true_index, _, _ in match.pairs}
        for true_index, value in enumerate(values.tolist()):
            label = _bin_label(float(value), edges, labels)
            totals[label] += 1
            if true_index in used:
                matched[label] += 1

    breakdown = []
    for label in labels:
        total = totals[label]
        found = matched[label]
        breakdown.append(
            {
                "range": label,
                "n_carriers": total,
                "n_matched": found,
                "detection_rate": found / total if total > 0 else 0.0,
            }
        )
    return breakdown


def summarize(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    """Construit le résumé JSON de l'évaluation."""

    n_samples = len(records)
    if n_samples == 0:
        raise ValueError("Aucune vue évaluée.")

    dice = np.asarray([record["dice"] for record in records], dtype=np.float64)
    iou = np.asarray([record["iou"] for record in records], dtype=np.float64)
    n_true = np.asarray([record["n_true"] for record in records], dtype=np.int64)
    n_pred = np.asarray([record["n_pred"] for record in records], dtype=np.int64)
    n_matched = np.asarray(
        [record["n_matched"] for record in records], dtype=np.int64
    )
    n_missed = np.asarray([record["n_missed"] for record in records], dtype=np.int64)
    n_extra = np.asarray([record["n_extra"] for record in records], dtype=np.int64)

    mask_success = (dice >= args.dice_threshold) & (iou >= args.iou_threshold)
    carrier_success = (n_missed <= args.max_missed_carriers) & (
        n_extra <= args.max_extra_intervals
    )
    if args.criterion == "mask":
        overall_success = mask_success
    elif args.criterion == "carriers":
        overall_success = carrier_success
    else:
        overall_success = mask_success & carrier_success

    total_true = int(n_true.sum())
    total_pred = int(n_pred.sum())
    total_matched = int(n_matched.sum())
    total_missed = int(n_missed.sum())
    total_extra = int(n_extra.sum())

    snr_edges = [1.0, 5.0, 10.0, 15.0, 20.0001]
    snr_labels = ["1-5 dB", "5-10 dB", "10-15 dB", "15-20 dB"]
    rate_edges_kbaud = [100.0, 500.0, 2000.0, 10000.0, 40000.0001]
    rate_labels = ["0,1-0,5 Mbaud", "0,5-2 Mbaud", "2-10 Mbaud", "10-40 Mbaud"]

    summary = {
        "n_samples": n_samples,
        "data_dir": str(data_dir),
        "checkpoint": {
            "path": str(args.checkpoint),
            "epoch": checkpoint.get("epoch"),
            "val_dice": checkpoint.get("val_dice"),
            "model_kwargs": checkpoint.get("model_kwargs"),
        },
        "inference": {
            "threshold": args.threshold,
            "min_interval_bins": args.min_interval_bins,
            "max_hole_bins": args.max_hole_bins,
            "interval_iou_threshold": args.interval_iou_threshold,
        },
        "success_criteria": {
            "criterion": args.criterion,
            "dice_threshold": args.dice_threshold,
            "iou_threshold": args.iou_threshold,
            "max_missed_carriers": args.max_missed_carriers,
            "max_extra_intervals": args.max_extra_intervals,
        },
        "success": {
            "mask": int(mask_success.sum()),
            "carriers": int(carrier_success.sum()),
            "overall": int(overall_success.sum()),
            "mask_rate": float(mask_success.mean()),
            "carriers_rate": float(carrier_success.mean()),
            "overall_rate": float(overall_success.mean()),
        },
        "mask_metrics": {
            "dice_mean": float(dice.mean()),
            "dice_median": float(np.median(dice)),
            "dice_p10": float(np.percentile(dice, 10)),
            "dice_min": float(dice.min()),
            "iou_mean": float(iou.mean()),
            "iou_median": float(np.median(iou)),
            "iou_p10": float(np.percentile(iou, 10)),
            "iou_min": float(iou.min()),
        },
        "carrier_metrics": {
            "n_true": total_true,
            "n_pred": total_pred,
            "n_matched": total_matched,
            "n_missed": total_missed,
            "n_extra": total_extra,
            "detection_rate": (
                total_matched / total_true if total_true > 0 else 0.0
            ),
            "miss_rate": total_missed / total_true if total_true > 0 else 0.0,
            "false_alarm_per_view": (
                total_extra / n_samples if n_samples > 0 else 0.0
            ),
            "mean_true_per_view": float(n_true.mean()),
            "mean_pred_per_view": float(n_pred.mean()),
        },
        "failure_modes": {
            "missed_fused": int(
                sum(record["missed_fused"] for record in records)
            ),
            "missed_absent": int(
                sum(record["missed_absent"] for record in records)
            ),
            "extra_fragment": int(
                sum(record["extra_fragment"] for record in records)
            ),
            "extra_false": int(
                sum(record["extra_false"] for record in records)
            ),
            "missed_fused_share": (
                sum(record["missed_fused"] for record in records) / total_missed
                if total_missed > 0
                else 0.0
            ),
        },
        "detection_by_snr_db": _detection_breakdown(
            records, snr_edges, snr_labels, "snr_db"
        ),
        "detection_by_symbol_rate": _detection_breakdown(
            records,
            rate_edges_kbaud,
            rate_labels,
            "symbol_rate_hz",
            scale=1e3,
        ),
    }
    return summary


def write_per_sample_csv(records: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "sample_id",
        "n_true",
        "n_pred",
        "n_matched",
        "n_missed",
        "n_extra",
        "missed_fused",
        "missed_absent",
        "extra_fragment",
        "extra_false",
        "dice",
        "iou",
        "precision",
        "recall",
        "mean_matched_iou",
        "mask_success",
        "carrier_success",
        "success",
    ]
    with path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            match: IntervalMatch = record["match"]
            mean_iou = (
                float(np.mean([pair[2] for pair in match.pairs]))
                if match.pairs
                else 0.0
            )
            writer.writerow(
                {
                    "sample_id": record["sample_id"],
                    "n_true": record["n_true"],
                    "n_pred": record["n_pred"],
                    "n_matched": record["n_matched"],
                    "n_missed": record["n_missed"],
                    "n_extra": record["n_extra"],
                    "missed_fused": record["missed_fused"],
                    "missed_absent": record["missed_absent"],
                    "extra_fragment": record["extra_fragment"],
                    "extra_false": record["extra_false"],
                    "dice": record["dice"],
                    "iou": record["iou"],
                    "precision": record["precision"],
                    "recall": record["recall"],
                    "mean_matched_iou": mean_iou,
                    "mask_success": int(record["mask_success"]),
                    "carrier_success": int(record["carrier_success"]),
                    "success": int(record["success"]),
                }
            )


def write_report_markdown(
    summary: dict[str, Any],
    path: Path,
    failures: list[dict[str, Any]],
) -> None:
    success = summary["success"]
    masks = summary["mask_metrics"]
    carriers = summary["carrier_metrics"]
    criteria = summary["success_criteria"]
    lines = [
        "# Évaluation du U-Net sur de nouveaux spectres",
        "",
        f"- Vues évaluées : **{summary['n_samples']}**",
        f"- Checkpoint : `{summary['checkpoint']['path']}`",
        f"- Seuil de probabilité : {summary['inference']['threshold']}",
        "",
        "## Taux de succès",
        "",
        f"- **Succès global : {success['overall']}/{summary['n_samples']} "
        f"({100.0 * success['overall_rate']:.1f} %)**",
        f"- Succès masque : {success['mask']}/{summary['n_samples']} "
        f"({100.0 * success['mask_rate']:.1f} %)",
        f"- Succès porteuses : {success['carriers']}/{summary['n_samples']} "
        f"({100.0 * success['carriers_rate']:.1f} %)",
        "",
        "Critères : "
        f"Dice >= {criteria['dice_threshold']}, "
        f"IoU >= {criteria['iou_threshold']}, "
        f"manquées <= {criteria['max_missed_carriers']}, "
        f"fausses alarmes <= {criteria['max_extra_intervals']}, "
        f"IoU d'appariement >= "
        f"{summary['inference']['interval_iou_threshold']}.",
        "",
        "## Métriques masque",
        "",
        f"- Dice moyen : {masks['dice_mean']:.4f} "
        f"(médiane {masks['dice_median']:.4f}, min {masks['dice_min']:.4f})",
        f"- IoU moyen : {masks['iou_mean']:.4f} "
        f"(médiane {masks['iou_median']:.4f}, min {masks['iou_min']:.4f})",
        "",
        "## Métriques porteuses",
        "",
        f"- Porteuses vraies : {carriers['n_true']}",
        f"- Porteuses détectées : {carriers['n_matched']} "
        f"({100.0 * carriers['detection_rate']:.2f} %)",
        f"- Porteuses manquées : {carriers['n_missed']} "
        f"({100.0 * carriers['miss_rate']:.2f} %)",
        f"- Fausses alarmes : {carriers['n_extra']} "
        f"({carriers['false_alarm_per_view']:.2f} par vue)",
        "",
        "## Analyse des échecs",
        "",
        f"- Porteuses manquées fusionnées dans un intervalle plus large : "
        f"{summary['failure_modes']['missed_fused']}",
        f"- Porteuses réellement absentes de la prédiction : "
        f"{summary['failure_modes']['missed_absent']}",
        f"- Fausses alarmes correspondant à un fragment/extension : "
        f"{summary['failure_modes']['extra_fragment']}",
        f"- Fausses alarmes sans recouvrement avec une porteuse : "
        f"{summary['failure_modes']['extra_false']}",
        "",
        "## Détection par SNR",
        "",
        "| SNR | Porteuses | Détectées | Taux |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["detection_by_snr_db"]:
        lines.append(
            f"| {row['range']} | {row['n_carriers']} | {row['n_matched']} | "
            f"{100.0 * row['detection_rate']:.1f} % |"
        )
    lines += [
        "",
        "## Détection par débit symbole",
        "",
        "| Débit | Porteuses | Détectées | Taux |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["detection_by_symbol_rate"]:
        lines.append(
            f"| {row['range']} | {row['n_carriers']} | {row['n_matched']} | "
            f"{100.0 * row['detection_rate']:.1f} % |"
        )
    if failures:
        lines += ["", "## Principaux échecs", ""]
        for record in failures:
            lines.append(
                f"- Vue {record['sample_id']} : Dice {record['dice']:.4f}, "
                f"IoU {record['iou']:.4f}, "
                f"{record['n_missed']} manquée(s), "
                f"{record['n_extra']} fausse(s) alarme(s)"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Évalue le taux de succès d'un U-Net 1D sur 100 nouveaux spectres "
            "de transpondeur."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/unet/best.pt"),
    )
    parser.add_argument(
        "--reference-data-dir",
        type=Path,
        default=Path("simulated_spectra"),
        help="Dataset de référence d'où est relue la configuration de simulation.",
    )
    parser.add_argument(
        "--new-data-dir",
        type=Path,
        default=None,
        help="Dataset de nouveaux spectres déjà généré (sinon génération).",
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=None,
        help="Fichier split.json d'un run pour n'évaluer qu'un sous-ensemble.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Sous-ensemble à évaluer quand --split-json est fourni.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/unet/eval_new"),
    )
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument(
        "--generation-seed",
        type=int,
        default=2026,
        help="Graine des nouveaux spectres, distincte de celle de l'entraînement.",
    )
    parser.add_argument(
        "--regenerate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Regénère les spectres même si le dossier existe déjà.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mixed precision sur CUDA.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Seuil de probabilité (défaut : valeur du checkpoint).",
    )
    parser.add_argument(
        "--min-interval-bins",
        type=int,
        default=None,
        help="Taille minimale d'un intervalle (défaut : valeur du checkpoint).",
    )
    parser.add_argument(
        "--max-hole-bins",
        type=int,
        default=None,
        help="Trou interne maximal rebouché (défaut : valeur du checkpoint).",
    )
    parser.add_argument(
        "--interval-iou-threshold",
        type=float,
        default=0.5,
        help="IoU minimal pour apparier un intervalle prédit à une porteuse.",
    )
    parser.add_argument(
        "--criterion",
        choices=("both", "mask", "carriers"),
        default="both",
        help="Critère utilisé pour le succès global.",
    )
    parser.add_argument("--dice-threshold", type=float, default=0.95)
    parser.add_argument("--iou-threshold", type=float, default=0.90)
    parser.add_argument("--max-missed-carriers", type=int, default=0)
    parser.add_argument("--max-extra-intervals", type=int, default=0)
    parser.add_argument(
        "--failure-plots",
        type=int,
        default=10,
        help="Nombre de figures PNG pour les vues en échec (0 pour désactiver).",
    )
    parser.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sauvegarde les probabilités et masques par vue.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _check_thresholds(args: argparse.Namespace) -> None:
    for name in (
        "dice_threshold",
        "iou_threshold",
        "interval_iou_threshold",
    ):
        value = float(getattr(args, name))
        if not (0.0 <= value <= 1.0):
            raise SystemExit(f"--{name.replace('_', '-')} doit être dans [0, 1].")
    if args.max_missed_carriers < 0:
        raise SystemExit("--max-missed-carriers doit être >= 0.")
    if args.max_extra_intervals < 0:
        raise SystemExit("--max-extra-intervals doit être >= 0.")
    if args.n_samples <= 0:
        raise SystemExit("--n-samples doit être > 0.")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _check_thresholds(args)

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint = load_model(args.checkpoint, device)
    checkpoint_args = checkpoint.get("args", {})
    postprocess = checkpoint.get("postprocess") or {}
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(
            postprocess.get(
                "threshold",
                checkpoint_args.get("threshold", 0.5),
            )
        )
    )
    min_interval_bins = (
        args.min_interval_bins
        if args.min_interval_bins is not None
        else int(
            postprocess.get(
                "min_interval_bins",
                checkpoint_args.get("min_interval_bins", 3),
            )
        )
    )
    max_hole_bins = (
        args.max_hole_bins
        if args.max_hole_bins is not None
        else int(
            postprocess.get(
                "max_hole_bins",
                checkpoint_args.get("max_hole_bins", 0),
            )
        )
    )
    args.threshold = threshold
    args.min_interval_bins = min_interval_bins
    args.max_hole_bins = max_hole_bins

    if args.new_data_dir is not None:
        new_data_dir = args.new_data_dir
        if not (new_data_dir / "spectra").is_dir():
            raise SystemExit(
                f"Aucun dossier spectra/ dans --new-data-dir : {new_data_dir}"
            )
        if (
            args.split_json is None
            and new_data_dir.resolve() == args.reference_data_dir.resolve()
        ):
            print(
                "Attention : le jeu évalué est aussi le dataset de référence. "
                "Les scores seront optimistes si le modèle l'a déjà vu."
            )
    else:
        new_data_dir = prepare_new_dataset(
            reference_data_dir=args.reference_data_dir,
            generated_dir=output_dir / "generated_spectra",
            n_samples=args.n_samples,
            seed=args.generation_seed,
            regenerate=args.regenerate,
        )

    data = load_dataset(new_data_dir)
    if args.split_json is not None:
        split_data = json.loads(
            args.split_json.read_text(encoding="utf-8")
        )
        if args.split not in split_data:
            raise SystemExit(
                f"Clé '{args.split}' absente de {args.split_json}"
            )
        data = subset_dataset(data, split_data[args.split])
        print(f"Découpage     : {args.split} ({len(data.sample_ids)} vues)")
    mean = float(checkpoint["norm_mean"])
    std = float(checkpoint["norm_std"])

    dataset = SpectrumDataset(
        data,
        np.arange(len(data.sample_ids), dtype=np.int64),
        mean,
        std,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    print(f"Device        : {device}")
    print(f"Checkpoint    : {args.checkpoint}")
    print(f"Nouvelles vues: {len(data.sample_ids)} ({new_data_dir})")
    print(f"Seuil         : {threshold:.2f}")
    print(f"AMP           : {use_amp}")
    print("Inférence ...")

    records = run_inference(
        model=model,
        data=data,
        data_dir=new_data_dir,
        loader=loader,
        device=device,
        use_amp=use_amp,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        output_dir=output_dir,
        save_predictions=args.save_predictions,
        checkpoint_path=args.checkpoint,
    )

    summary = summarize(records, args, checkpoint, new_data_dir)

    dice = np.asarray([record["dice"] for record in records])
    iou = np.asarray([record["iou"] for record in records])
    n_missed = np.asarray([record["n_missed"] for record in records])
    n_extra = np.asarray([record["n_extra"] for record in records])
    mask_success = (dice >= args.dice_threshold) & (iou >= args.iou_threshold)
    carrier_success = (n_missed <= args.max_missed_carriers) & (
        n_extra <= args.max_extra_intervals
    )
    for record, mask_ok, carrier_ok in zip(
        records, mask_success.tolist(), carrier_success.tolist(), strict=True
    ):
        record["mask_success"] = mask_ok
        record["carrier_success"] = carrier_ok
        if args.criterion == "mask":
            record["success"] = mask_ok
        elif args.criterion == "carriers":
            record["success"] = carrier_ok
        else:
            record["success"] = mask_ok and carrier_ok

    failures = sorted(
        (record for record in records if not record["success"]),
        key=lambda record: (record["dice"], record["recall"]),
    )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    write_per_sample_csv(records, output_dir / "per_sample.csv")
    write_report_markdown(summary, output_dir / "report.md", failures[:10])

    if args.failure_plots > 0 and failures:
        plots_dir = output_dir / "failures"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for record in failures[: args.failure_plots]:
            plot_prediction(
                data,
                record["index"],
                record["predicted_intervals"],
                record["true_intervals"],
                plots_dir / f"sample_{record['sample_id']:06d}.png",
                threshold,
                sample_metrics=BinaryMetrics(
                    dice=record["dice"],
                    iou=record["iou"],
                    precision=record["precision"],
                    recall=record["recall"],
                ),
            )
        summary["failure_plots"] = int(min(len(failures), args.failure_plots))
        summary_path.write_text(
            json.dumps(
                summary, indent=2, ensure_ascii=False, default=_json_default
            ),
            encoding="utf-8",
        )

    success = summary["success"]
    masks = summary["mask_metrics"]
    carriers = summary["carrier_metrics"]
    print()
    print(
        f"Taux de succès global : {success['overall']}/{summary['n_samples']} "
        f"({100.0 * success['overall_rate']:.1f} %)"
    )
    print(
        f"  - masque    : {success['mask']}/{summary['n_samples']} "
        f"({100.0 * success['mask_rate']:.1f} %)"
    )
    print(
        f"  - porteuses : {success['carriers']}/{summary['n_samples']} "
        f"({100.0 * success['carriers_rate']:.1f} %)"
    )
    print(
        f"Dice moyen {masks['dice_mean']:.4f} | "
        f"IoU moyen {masks['iou_mean']:.4f} | "
        f"min Dice {masks['dice_min']:.4f}"
    )
    print(
        f"Porteuses   : {carriers['n_matched']}/{carriers['n_true']} détectées "
        f"({100.0 * carriers['detection_rate']:.2f} %), "
        f"{carriers['n_missed']} manquées, "
        f"{carriers['n_extra']} fausses alarmes"
    )
    failure_modes = summary["failure_modes"]
    print(
        f"Échecs      : {failure_modes['missed_fused']} fusion(s), "
        f"{failure_modes['missed_absent']} porteuse(s) absente(s), "
        f"{failure_modes['extra_fragment']} fragment(s), "
        f"{failure_modes['extra_false']} fausse(s) alarme(s) isolée(s)"
    )
    if failures:
        print(
            f"Vues en échec: {len(failures)}, figures dans "
            f"{output_dir / 'failures'}"
        )
    print(f"Résumé      : {summary_path}")
    print(f"Détail      : {output_dir / 'per_sample.csv'}")
    print(f"Rapport     : {output_dir / 'report.md'}")
    if args.save_predictions:
        print(
            "Carriers    : "
            f"{output_dir / 'carriers'}/sample_XXXXXX/carriers.json"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

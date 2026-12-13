#!/usr/bin/env python3
"""Détecte les porteuses d'un spectre unique et écrit ``carriers.json``.

Le fichier produit reprend le schéma de
``RF_transpondeur_characterization_with_DVB_analysis/detect.py``, afin d'être
lisible par les outils de caractérisation du projet voisin.

Exemple :
    python detect_carriers.py \\
        --checkpoint runs/unet_2500/best.pt \\
        --spectrum runs/unet_2500/eval_100_low/generated_spectra/spectra/sample_000000.npz \\
        --output carriers.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from carriers_io import carriers_payload, write_carriers_json
from evaluate_unet import load_model
from train_unet import _autocast, resolve_device
from unet1d import mask_to_intervals


def _checkpoint_setting(
    checkpoint: dict,
    key: str,
    default: float | int,
) -> float | int:
    """Lit un réglage dans le bloc postprocess puis dans les args du run."""

    postprocess = checkpoint.get("postprocess") or {}
    if key in postprocess:
        return postprocess[key]
    args = checkpoint.get("args") or {}
    return args.get(key, default)


def detect_spectrum(
    checkpoint_path: Path,
    spectrum_path: Path,
    output_path: Path,
    threshold: float | None = None,
    min_interval_bins: int | None = None,
    max_hole_bins: int | None = None,
    device_name: str = "auto",
    f0_hz: float = 0.0,
) -> dict:
    """Charge un spectre, exécute le U-Net et écrit ``carriers.json``."""

    device = resolve_device(device_name)
    model, checkpoint = load_model(checkpoint_path, device)

    with np.load(spectrum_path) as sample:
        freq_hz = np.asarray(sample["freq_hz"], dtype=np.float64)
        psd_db = np.asarray(sample["psd_db"], dtype=np.float64)
        transponder_start_hz = (
            float(sample["transponder_start_hz"])
            if "transponder_start_hz" in sample
            else -36e6
        )
        transponder_end_hz = (
            float(sample["transponder_end_hz"])
            if "transponder_end_hz" in sample
            else 36e6
        )
        n_avg = int(sample["n_avg"]) if "n_avg" in sample else None

    threshold = float(
        threshold
        if threshold is not None
        else _checkpoint_setting(checkpoint, "threshold", 0.5)
    )
    min_interval_bins = int(
        min_interval_bins
        if min_interval_bins is not None
        else _checkpoint_setting(checkpoint, "min_interval_bins", 3)
    )
    max_hole_bins = int(
        max_hole_bins
        if max_hole_bins is not None
        else _checkpoint_setting(checkpoint, "max_hole_bins", 0)
    )

    mean = float(checkpoint["norm_mean"])
    std = float(checkpoint["norm_std"])
    x = torch.from_numpy(((psd_db - mean) / std).astype(np.float32))
    x = x.unsqueeze(0).unsqueeze(0).to(device)

    use_amp = device.type == "cuda"
    with torch.no_grad():
        with _autocast(device, use_amp):
            logits = model(x)
        probability = torch.sigmoid(logits).float().cpu().numpy()[0, 0]

    intervals, _ = mask_to_intervals(
        probability >= threshold,
        freq_hz,
        transponder_start_hz,
        transponder_end_hz,
        min_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        return_clean_mask=True,
    )

    payload = carriers_payload(
        intervals_hz=intervals,
        freq_hz=freq_hz,
        psd_db=psd_db,
        probability=probability,
        transponder_start_hz=transponder_start_hz,
        transponder_end_hz=transponder_end_hz,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        sample_id=None,
        spectrum_file=str(spectrum_path),
        n_avg=n_avg,
        checkpoint=str(checkpoint_path),
        f0_hz=f0_hz,
    )
    write_carriers_json(payload, output_path)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Détecte les porteuses d'un spectre .npz et écrit carriers.json "
            "au format du projet de caractérisation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/unet_2500/best.pt"),
    )
    parser.add_argument(
        "--spectrum",
        type=Path,
        required=True,
        help="Fichier .npz contenant freq_hz et psd_db.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("carriers.json"),
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-interval-bins", type=int, default=None)
    parser.add_argument("--max-hole-bins", type=int, default=None)
    parser.add_argument("--f0-hz", type=float, default=0.0)
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.spectrum.is_file():
        raise SystemExit(f"Spectre introuvable : {args.spectrum}")
    payload = detect_spectrum(
        checkpoint_path=args.checkpoint,
        spectrum_path=args.spectrum,
        output_path=args.output,
        threshold=args.threshold,
        min_interval_bins=args.min_interval_bins,
        max_hole_bins=args.max_hole_bins,
        device_name=args.device,
        f0_hz=args.f0_hz,
    )
    print(
        f"{payload['n_carriers']} porteuse(s) détectée(s) ; "
        f"fichier écrit : {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

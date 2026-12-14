#!/usr/bin/env python3
"""Détecte les porteuses d'un spectre ou d'une acquisition IQ.

Deux entrées sont acceptées :

- un spectre simulé ``.npz`` (``freq_hz``, ``psd_db``) ;
- un descripteur ``acquisition.json`` décrivant un fichier IQ entrelacé,
  comme ceux du projet ``RF_transpondeur_characterization_with_DVB_analysis``.

Le fichier produit reprend le schéma de
``RF_transpondeur_characterization_with_DVB_analysis/detect.py``.

Exemples :
    python detect_carriers.py \\
        --checkpoint runs/unet_2500/best.pt \\
        --spectrum runs/unet_2500/eval_100_low/generated_spectra/spectra/sample_000000.npz \\
        --output carriers.json

    python detect_carriers.py \\
        --checkpoint runs/unet_2500/best.pt \\
        --acquisition /chemin/vers/acquisition.json \\
        --output carriers.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from acquisition_io import (
    Acquisition,
    compute_averaged_psd,
    load_acquisition,
    read_iq_file,
    resample_psd_to_band,
)
from carriers_io import carriers_payload, write_carriers_json
from evaluate_unet import load_model
from noise_floor import load_noise_floor_model, predict_noise_floor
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


def predict_psd(
    model: torch.nn.Module,
    checkpoint: dict,
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    *,
    threshold: float,
    min_interval_bins: int,
    max_hole_bins: int,
    transponder_start_hz: float,
    transponder_end_hz: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Exécute le U-Net et retourne probabilité et intervalles prédits."""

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
    return probability, intervals


def resolve_settings(
    checkpoint: dict,
    threshold: float | None,
    min_interval_bins: int | None,
    max_hole_bins: int | None,
) -> tuple[float, int, int]:
    """Résout les réglages CLI ou, à défaut, ceux du checkpoint."""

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
    return threshold, min_interval_bins, max_hole_bins


def detect_psd(
    checkpoint_path: Path,
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    *,
    transponder_start_hz: float,
    transponder_end_hz: float,
    threshold: float | None = None,
    min_interval_bins: int | None = None,
    max_hole_bins: int | None = None,
    device_name: str = "auto",
    spectrum_file: str | None = None,
    params_file: str | None = None,
    signal_format: str | None = None,
    scale: float = 1.0,
    full_scale: float = 1.0,
    n_samples: int | None = None,
    duration_s: float | None = None,
    n_avg: int | None = None,
    f0_hz: float = 0.0,
    noise_floor_checkpoint: Path | None = None,
) -> dict:
    """Détecte les porteuses sur une PSD déjà calculée."""

    device = resolve_device(device_name)
    model, checkpoint = load_model(checkpoint_path, device)
    threshold, min_interval_bins, max_hole_bins = resolve_settings(
        checkpoint,
        threshold,
        min_interval_bins,
        max_hole_bins,
    )
    probability, intervals = predict_psd(
        model,
        checkpoint,
        freq_hz,
        psd_db,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        transponder_start_hz=transponder_start_hz,
        transponder_end_hz=transponder_end_hz,
        device=device,
    )
    noise_floor_db = None
    if noise_floor_checkpoint is not None:
        floor_model, floor_checkpoint = load_noise_floor_model(
            noise_floor_checkpoint, device
        )
        noise_floor_db = predict_noise_floor(
            floor_model,
            floor_checkpoint,
            freq_hz,
            psd_db,
            transponder_start_hz=transponder_start_hz,
            transponder_end_hz=transponder_end_hz,
            device=device,
            use_amp=device.type == "cuda",
        )["floor_db"]
    return carriers_payload(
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
        spectrum_file=spectrum_file,
        params_file=params_file,
        signal_format=signal_format,
        scale=scale,
        full_scale=full_scale,
        n_samples=n_samples,
        duration_s=duration_s,
        n_avg=n_avg,
        checkpoint=str(checkpoint_path),
        f0_hz=f0_hz,
        noise_floor_db=noise_floor_db,
    )


def detect_spectrum(
    checkpoint_path: Path,
    spectrum_path: Path,
    *,
    threshold: float | None = None,
    min_interval_bins: int | None = None,
    max_hole_bins: int | None = None,
    device_name: str = "auto",
    f0_hz: float = 0.0,
    noise_floor_checkpoint: Path | None = None,
) -> dict:
    """Détecte les porteuses d'un fichier ``.npz`` de spectre."""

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

    return detect_psd(
        checkpoint_path,
        freq_hz,
        psd_db,
        transponder_start_hz=transponder_start_hz,
        transponder_end_hz=transponder_end_hz,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        device_name=device_name,
        spectrum_file=str(spectrum_path),
        n_avg=n_avg,
        f0_hz=f0_hz,
        noise_floor_checkpoint=noise_floor_checkpoint,
    )


def detect_acquisition(
    checkpoint_path: Path,
    acquisition: Acquisition,
    *,
    threshold: float | None = None,
    min_interval_bins: int | None = None,
    max_hole_bins: int | None = None,
    device_name: str = "auto",
    nperseg: int = 8192,
    max_segments: int = 256,
    noise_floor_checkpoint: Path | None = None,
) -> dict:
    """Détecte les porteuses d'une acquisition IQ décrite par JSON."""

    iq = read_iq_file(acquisition)
    freq_hz, psd_db, n_avg = compute_averaged_psd(
        iq,
        acquisition.sample_rate_hz,
        bandwidth_hz=acquisition.bandwidth_hz,
        nperseg=nperseg,
        max_segments=max_segments,
    )
    # Recadre sur la bande déclarée : élimine les flancs raides du filtre
    # passe-bande et retrouve la résolution fréquentielle d'entraînement.
    freq_hz, psd_db = resample_psd_to_band(
        freq_hz,
        psd_db,
        bandwidth_hz=acquisition.bandwidth_hz,
    )
    duration_s = iq.size / acquisition.sample_rate_hz
    return detect_psd(
        checkpoint_path,
        freq_hz,
        psd_db,
        transponder_start_hz=-0.5 * acquisition.bandwidth_hz,
        transponder_end_hz=0.5 * acquisition.bandwidth_hz,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        device_name=device_name,
        spectrum_file=acquisition.signal_reference,
        params_file=acquisition.descriptor_name,
        signal_format=acquisition.format,
        scale=acquisition.scale,
        full_scale=acquisition.full_scale,
        n_samples=acquisition.n_samples,
        duration_s=duration_s,
        n_avg=n_avg,
        f0_hz=acquisition.f0_hz,
        noise_floor_checkpoint=noise_floor_checkpoint,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Détecte les porteuses d'un spectre .npz ou d'une acquisition IQ "
            "et écrit carriers.json au format du projet de caractérisation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/unet_2500/best.pt"),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--spectrum",
        type=Path,
        help="Fichier .npz contenant freq_hz et psd_db.",
    )
    source.add_argument(
        "--acquisition",
        type=Path,
        help="Descripteur acquisition.json décrivant un fichier IQ.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("carriers.json"),
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-interval-bins", type=int, default=None)
    parser.add_argument("--max-hole-bins", type=int, default=None)
    parser.add_argument(
        "--nperseg",
        type=int,
        default=8192,
        help="Longueur FFT de la PSD Welch pour une acquisition IQ.",
    )
    parser.add_argument(
        "--max-segments",
        type=int,
        default=256,
        help="Nombre maximal de segments moyennés.",
    )
    parser.add_argument("--f0-hz", type=float, default=0.0)
    parser.add_argument(
        "--noise-floor-checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint de l'estimateur de plancher de bruit ; s'il est "
            "fourni, carriers.json utilise son plancher par bin."
        ),
    )
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.spectrum is not None:
        if not args.spectrum.is_file():
            raise SystemExit(f"Spectre introuvable : {args.spectrum}")
        payload = detect_spectrum(
            checkpoint_path=args.checkpoint,
            spectrum_path=args.spectrum,
            threshold=args.threshold,
            min_interval_bins=args.min_interval_bins,
            max_hole_bins=args.max_hole_bins,
            device_name=args.device,
            f0_hz=args.f0_hz,
            noise_floor_checkpoint=args.noise_floor_checkpoint,
        )
    else:
        acquisition = load_acquisition(args.acquisition)
        payload = detect_acquisition(
            checkpoint_path=args.checkpoint,
            acquisition=acquisition,
            threshold=args.threshold,
            min_interval_bins=args.min_interval_bins,
            max_hole_bins=args.max_hole_bins,
            device_name=args.device,
            nperseg=args.nperseg,
            max_segments=args.max_segments,
            noise_floor_checkpoint=args.noise_floor_checkpoint,
        )

    write_carriers_json(payload, args.output)
    print(
        f"{payload['n_carriers']} porteuse(s) détectée(s) ; "
        f"fichier écrit : {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Estime le plancher de bruit d'un spectre ou d'une acquisition IQ.

L'estimateur est le réseau annexe entraîné par ``train_noise_floor.py``. Il
prédit un plancher de bruit par bin, dans l'échelle dB de la PSD d'entrée.

Exemples :
    python estimate_noise_floor.py \
        --checkpoint runs/noise_floor_4500/best.pt \
        --spectrum data/simulated_wide_smooth_1000/spectra/sample_000000.npz \
        --output noise_floor.json --plot noise_floor.png

    python estimate_noise_floor.py \
        --checkpoint runs/noise_floor_4500/best.pt \
        --acquisition /chemin/vers/acquisition.json \
        --output noise_floor.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acquisition_io import (
    load_acquisition,
    compute_averaged_psd,
    read_iq_file,
    resample_psd_to_band,
)
from noise_floor import (
    REFERENCE_PERCENTILE,
    discover_noise_floor_checkpoint,
    load_noise_floor_model,
    predict_noise_floor,
)
from train_unet import resolve_device


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Objet non sérialisable : {type(value)}")


def estimate_spectrum(
    checkpoint_path: Path,
    spectrum_path: Path,
    *,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Estime le plancher de bruit d'un fichier ``.npz`` de spectre."""

    with np.load(spectrum_path) as sample:
        freq_hz = np.asarray(sample["freq_hz"], dtype=np.float64)
        psd_db = np.asarray(sample["psd_db"], dtype=np.float64)
        transponder_start_hz = (
            float(sample["transponder_start_hz"])
            if "transponder_start_hz" in sample
            else float(freq_hz[0])
        )
        transponder_end_hz = (
            float(sample["transponder_end_hz"])
            if "transponder_end_hz" in sample
            else float(freq_hz[-1])
        )
        n_avg = int(sample["n_avg"]) if "n_avg" in sample else None

    device = resolve_device(device_name)
    model, checkpoint = load_noise_floor_model(checkpoint_path, device)
    result = predict_noise_floor(
        model,
        checkpoint,
        freq_hz,
        psd_db,
        transponder_start_hz=transponder_start_hz,
        transponder_end_hz=transponder_end_hz,
        device=device,
        use_amp=device.type == "cuda",
    )
    if freq_hz.size > 1:
        bin_hz = float(np.median(np.abs(np.diff(freq_hz))))
    else:
        bin_hz = 0.0
    return {
        "estimator": "noise_floor_unet1d",
        "version": "1.0",
        "checkpoint": str(checkpoint_path),
        "source": {
            "type": "spectrum",
            "file": str(spectrum_path),
            "n_avg": n_avg,
            "transponder_start_hz": transponder_start_hz,
            "transponder_end_hz": transponder_end_hz,
            "frequency_resolution_hz": bin_hz,
        },
        "noise_floor": {
            "method": "réseau de neurones 1D (régression par bin)",
            "reference_percentile": float(
                checkpoint.get("reference_percentile", REFERENCE_PERCENTILE)
            ),
            "reference_db": float(result["reference_db"]),
            "global_floor_db": float(result["global_floor_db"]),
            "mean_floor_db": float(result["mean_floor_db"]),
            "min_floor_db": float(result["min_floor_db"]),
            "max_floor_db": float(result["max_floor_db"]),
            "frequency_resolution_hz": bin_hz,
            "n_bins": int(freq_hz.size),
            "frequency_hz": [float(value) for value in freq_hz],
            "level_db": [float(value) for value in result["floor_db"]],
        },
    }


def compute_acquisition_spectrum(
    acquisition_path: Path,
    *,
    nperseg: int = 8192,
    max_segments: int = 256,
    normalize_noise: bool = True,
) -> tuple[Any, np.ndarray, np.ndarray, int]:
    """Charge une acquisition IQ et calcule sa PSD une seule fois."""

    acquisition = load_acquisition(acquisition_path)
    iq = read_iq_file(acquisition)
    freq_hz, psd_db, n_avg = compute_averaged_psd(
        iq,
        acquisition.sample_rate_hz,
        bandwidth_hz=acquisition.bandwidth_hz,
        nperseg=nperseg,
        max_segments=max_segments,
        normalize_noise=normalize_noise,
    )
    freq_hz, psd_db = resample_psd_to_band(
        freq_hz,
        psd_db,
        bandwidth_hz=acquisition.bandwidth_hz,
        normalize_noise=normalize_noise,
    )
    return acquisition, freq_hz, psd_db, n_avg


def estimate_acquisition(
    checkpoint_path: Path,
    acquisition_path: Path,
    *,
    device_name: str = "auto",
    nperseg: int = 8192,
    max_segments: int = 256,
    normalize_noise: bool = True,
    precomputed: tuple[Any, np.ndarray, np.ndarray, int] | None = None,
) -> dict[str, Any]:
    """Estime le plancher de bruit d'une acquisition IQ décrite par JSON."""

    if precomputed is None:
        precomputed = compute_acquisition_spectrum(
            acquisition_path,
            nperseg=nperseg,
            max_segments=max_segments,
            normalize_noise=normalize_noise,
        )
    acquisition, freq_hz, psd_db, n_avg = precomputed
    transponder_start_hz = -0.5 * acquisition.bandwidth_hz
    transponder_end_hz = 0.5 * acquisition.bandwidth_hz

    device = resolve_device(device_name)
    model, checkpoint = load_noise_floor_model(checkpoint_path, device)
    result = predict_noise_floor(
        model,
        checkpoint,
        freq_hz,
        psd_db,
        transponder_start_hz=transponder_start_hz,
        transponder_end_hz=transponder_end_hz,
        device=device,
        use_amp=device.type == "cuda",
    )
    if freq_hz.size > 1:
        bin_hz = float(np.median(np.abs(np.diff(freq_hz))))
    else:
        bin_hz = 0.0
    return {
        "estimator": "noise_floor_unet1d",
        "version": "1.0",
        "checkpoint": str(checkpoint_path),
        "source": {
            "type": "acquisition",
            "descriptor": str(acquisition.descriptor_path),
            "signal_file": acquisition.signal_reference,
            "format": acquisition.format,
            "f0_hz": acquisition.f0_hz,
            "sample_rate_hz": acquisition.sample_rate_hz,
            "bandwidth_hz": acquisition.bandwidth_hz,
            "n_avg": int(n_avg),
            "normalized_noise": bool(normalize_noise),
            "transponder_start_hz": transponder_start_hz,
            "transponder_end_hz": transponder_end_hz,
            "frequency_resolution_hz": bin_hz,
        },
        "noise_floor": {
            "method": "réseau de neurones 1D (régression par bin)",
            "reference_percentile": float(
                checkpoint.get("reference_percentile", REFERENCE_PERCENTILE)
            ),
            "reference_db": float(result["reference_db"]),
            "global_floor_db": float(result["global_floor_db"]),
            "mean_floor_db": float(result["mean_floor_db"]),
            "min_floor_db": float(result["min_floor_db"]),
            "max_floor_db": float(result["max_floor_db"]),
            "frequency_resolution_hz": bin_hz,
            "n_bins": int(freq_hz.size),
            "frequency_hz": [float(value) for value in freq_hz],
            "level_db": [float(value) for value in result["floor_db"]],
        },
    }


def plot_noise_floor_result(
    payload: dict[str, Any],
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noise = payload["noise_floor"]
    floor_db = np.asarray(noise["level_db"], dtype=np.float64)
    f0_hz = float(payload.get("source", {}).get("f0_hz", 0.0))
    freq_mhz = (np.asarray(freq_hz, dtype=np.float64) + f0_hz) / 1e6

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(freq_mhz, psd_db, color="#1f77b4", linewidth=0.7, label="PSD")
    ax.plot(
        freq_mhz,
        floor_db,
        color="#d62728",
        linewidth=1.7,
        label="Plancher estimé (réseau)",
    )
    ax.axhline(
        noise["reference_db"],
        color="#777777",
        linewidth=0.8,
        linestyle=":",
        label=f"Référence P{noise['reference_percentile']:.0f}",
    )
    y_floor = float(np.percentile(psd_db, 0.5))
    y_ceil = float(np.max(psd_db))
    ax.set_ylim(y_floor - 2.0, y_ceil + 2.0)
    ax.set_xlabel("Fréquence (MHz)")
    ax.set_ylabel("PSD (dB)")
    ax.set_title(
        f"Plancher de bruit estimé — médiane dans la bande "
        f"{noise['global_floor_db']:+.2f} dB"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estime le plancher de bruit d'un spectre .npz ou d'une "
            "acquisition IQ avec le réseau annexe."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint de l'estimateur ; par défaut runs/noise_floor_4500/"
            "best.pt, puis le run noise_floor* le plus récent."
        ),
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
        default=Path("noise_floor.json"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Figure PNG optionnelle de la PSD et du plancher estimé.",
    )
    parser.add_argument(
        "--nperseg",
        type=int,
        default=8192,
        help="Longueur FFT de la PSD Welch pour une acquisition IQ.",
    )
    parser.add_argument("--max-segments", type=int, default=256)
    parser.add_argument(
        "--normalize-noise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Pour une acquisition IQ, ramène le plancher Welch à 0 dB avant "
            "estimation (comme detect_carriers.py)."
        ),
    )
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.checkpoint is None:
        args.checkpoint = discover_noise_floor_checkpoint()
    if args.checkpoint is None:
        raise SystemExit(
            "Aucun checkpoint d'estimateur trouvé ; utiliser --checkpoint."
        )
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint introuvable : {args.checkpoint}")

    if args.spectrum is not None:
        if not args.spectrum.is_file():
            raise SystemExit(f"Spectre introuvable : {args.spectrum}")
        payload = estimate_spectrum(
            args.checkpoint,
            args.spectrum,
            device_name=args.device,
        )
        with np.load(args.spectrum) as sample:
            freq_hz = np.asarray(sample["freq_hz"], dtype=np.float64)
            psd_db = np.asarray(sample["psd_db"], dtype=np.float64)
    else:
        if not args.acquisition.is_file():
            raise SystemExit(f"Descripteur introuvable : {args.acquisition}")
        precomputed = compute_acquisition_spectrum(
            args.acquisition,
            nperseg=args.nperseg,
            max_segments=args.max_segments,
            normalize_noise=args.normalize_noise,
        )
        payload = estimate_acquisition(
            args.checkpoint,
            args.acquisition,
            device_name=args.device,
            nperseg=args.nperseg,
            max_segments=args.max_segments,
            normalize_noise=args.normalize_noise,
            precomputed=precomputed,
        )
        _, freq_hz, psd_db, _ = precomputed

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    if args.plot is not None:
        plot_noise_floor_result(payload, freq_hz, psd_db, args.plot)
        print(f"Figure        : {args.plot}")
    print(
        f"Plancher global estimé : "
        f"{payload['noise_floor']['global_floor_db']:+.3f} dB ; "
        f"fichier écrit : {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

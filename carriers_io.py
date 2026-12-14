"""Écriture de ``carriers.json`` au format du détecteur CFAR du projet voisin.

Le schéma reprend les champs produits par
``RF_transpondeur_characterization_with_DVB_analysis/detect.py`` afin que les
outils de ce projet (``summarize.py``, ``analyze.py``, etc.) puissent lire les
détections du U-Net sans adaptation.

Les fréquences sont exprimées en bande de base (offsets par rapport à F0) et
les champs ``*_rf_hz`` ajoutent F0, comme dans le détecteur d'origine. Pour
les spectres simulés de ce projet, ``F0 = 0``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DETECTOR_NAME = "unet1d"
DETECTOR_VERSION = "1.0"


def _as_float(value: Any, default: float | None = None) -> float | None:
    """Convertit une valeur en float natif Python, ou ``default``."""

    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _noise_floor_linear(
    psd_db: np.ndarray,
    freq_hz: np.ndarray,
    transponder_start_hz: float,
    transponder_end_hz: float,
    predicted_mask: np.ndarray | None,
) -> float:
    """Estime la PSD de bruit linéaire à partir des bins non porteuses."""

    linear = np.power(10.0, np.asarray(psd_db, dtype=np.float64) / 10.0)
    in_band = (freq_hz >= transponder_start_hz) & (
        freq_hz <= transponder_end_hz
    )
    if predicted_mask is None:
        noise_bins = in_band
    else:
        noise_bins = in_band & ~np.asarray(predicted_mask, dtype=bool)

    minimum_bins = max(8, int(0.01 * max(1, int(in_band.sum()))))
    if int(noise_bins.sum()) >= minimum_bins:
        return float(np.median(linear[noise_bins]))
    if np.any(in_band):
        return float(np.percentile(linear[in_band], 25.0))
    return float(np.median(linear)) if linear.size else 1.0


def carriers_payload(
    *,
    intervals_hz: np.ndarray,
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    probability: np.ndarray | None = None,
    transponder_start_hz: float,
    transponder_end_hz: float,
    threshold: float,
    min_interval_bins: int,
    max_hole_bins: int,
    sample_id: int | None = None,
    spectrum_file: str | None = None,
    params_file: str | None = None,
    signal_format: str | None = None,
    scale: float = 1.0,
    full_scale: float = 1.0,
    n_samples: int | None = None,
    duration_s: float | None = None,
    n_avg: int | None = None,
    sample_rate_hz: float | None = None,
    checkpoint: str | None = None,
    f0_hz: float = 0.0,
    noise_floor_db: np.ndarray | None = None,
) -> dict[str, Any]:
    """Construit le contenu sérialisable de ``carriers.json``.

    ``intervals_hz`` sont les intervalles détectés par le U-Net. Les
    statistiques par porteuse sont recalculées sur la PSD fournie, comme le
    fait ``detect.py`` après sa détection CFAR.

    Si ``noise_floor_db`` (plancher par bin, par exemple issu de l'estimateur
    neuronal) est fourni, il remplace l'estimation par médiane des bins non
    porteuses et les SNR par porteuse sont calculés avec le plancher local.
    """

    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    psd_db = np.asarray(psd_db, dtype=np.float64)
    intervals = np.asarray(intervals_hz, dtype=np.float64).reshape(-1, 2)
    if freq_hz.shape != psd_db.shape:
        raise ValueError("freq_hz et psd_db doivent avoir la même longueur.")
    if freq_hz.size > 1:
        bin_hz = float(
            (freq_hz[-1] - freq_hz[0]) / (freq_hz.size - 1)
        )
    else:
        bin_hz = 0.0
    if sample_rate_hz is None:
        sample_rate_hz = float(freq_hz.size * bin_hz) if bin_hz > 0 else 0.0

    predicted_mask: np.ndarray | None = None
    if intervals.size:
        predicted_mask = np.zeros(freq_hz.size, dtype=bool)
        for start_hz, end_hz in intervals:
            predicted_mask |= (freq_hz >= start_hz) & (freq_hz < end_hz)

    in_band = (freq_hz >= transponder_start_hz) & (
        freq_hz <= transponder_end_hz
    )
    linear = np.power(10.0, psd_db / 10.0)
    floor_curve_db: np.ndarray | None = None
    floor_curve_linear: np.ndarray | None = None
    if noise_floor_db is not None:
        floor_curve_db = np.asarray(noise_floor_db, dtype=np.float64)
        if floor_curve_db.shape != freq_hz.shape:
            raise ValueError(
                "noise_floor_db doit avoir la même longueur que freq_hz."
            )
        floor_curve_db = np.clip(floor_curve_db, -300.0, 300.0)
        floor_curve_linear = np.power(10.0, floor_curve_db / 10.0)
        in_band_floor = (
            floor_curve_db[in_band] if np.any(in_band) else floor_curve_db
        )
        noise_psd_db = (
            float(np.median(in_band_floor)) if in_band_floor.size else 0.0
        )
        noise_linear = max(10.0 ** (noise_psd_db / 10.0), 1e-30)
    else:
        noise_linear = _noise_floor_linear(
            psd_db,
            freq_hz,
            transponder_start_hz,
            transponder_end_hz,
            predicted_mask,
        )
        noise_linear = max(noise_linear, 1e-30)
        noise_psd_db = float(10.0 * math.log10(noise_linear))

    carriers: list[dict[str, Any]] = []
    for start_hz, end_hz in intervals:
        bins = (freq_hz >= start_hz) & (freq_hz < end_hz)
        if not np.any(bins):
            continue
        n_bins = int(bins.sum())
        signal_power = float(np.sum(linear[bins]))
        if floor_curve_linear is not None:
            noise_power = max(float(np.sum(floor_curve_linear[bins])), 1e-30)
            carrier_noise_db = float(
                10.0 * math.log10(max(noise_power / n_bins, 1e-30))
            )
        else:
            noise_power = max(float(noise_linear * n_bins), 1e-30)
            carrier_noise_db = noise_psd_db
        excess = max(signal_power - noise_power, 1e-30)
        snr_db = float(10.0 * math.log10(excess / noise_power))
        peak_psd_db = float(np.max(psd_db[bins]))
        bandwidth_hz = float(end_hz - start_hz)
        center_hz = 0.5 * float(start_hz + end_hz)

        carrier: dict[str, Any] = {
            "center_freq_hz": center_hz,
            "bandwidth_hz": bandwidth_hz,
            "occupied_band_hz": [float(start_hz), float(end_hz)],
            "snr_db": snr_db,
            "peak_psd_db": peak_psd_db,
            "noise_psd_db": carrier_noise_db,
            "cfar_margin_db": float(peak_psd_db - carrier_noise_db),
            "support_bins": n_bins,
            "frequency_resolution_hz": bin_hz,
            "bandwidth_resolution_limited": bool(
                bandwidth_hz <= 2.0 * bin_hz
            ),
        }
        if probability is not None:
            prob = np.asarray(probability, dtype=np.float64)
            carrier["detection_confidence"] = float(np.mean(prob[bins]))
            carrier["max_probability"] = float(np.max(prob[bins]))
        carriers.append(carrier)

    carriers.sort(key=lambda carrier: carrier["center_freq_hz"])
    for index, carrier in enumerate(carriers):
        carrier["id"] = index
        carrier["center_freq_rf_hz"] = float(
            carrier["center_freq_hz"] + f0_hz
        )
        carrier["occupied_band_rf_hz"] = [
            float(carrier["occupied_band_hz"][0] + f0_hz),
            float(carrier["occupied_band_hz"][1] + f0_hz),
        ]
        carrier["measured_symbol_rate_hz"] = None
        carrier["measured_rolloff"] = None
        carrier["measured_modulation"] = None
        carrier["is_dvb"] = False

    n_bins_in_band = int(in_band.sum())
    noise_freq = freq_hz[in_band]
    step = max(1, int(np.ceil(noise_freq.size / 2048.0))) if noise_freq.size else 1
    noise_frequency = [float(value) for value in noise_freq[::step]]
    if floor_curve_db is not None:
        noise_levels = [
            float(value) for value in floor_curve_db[in_band][::step]
        ]
        noise_floor_method = "réseau de neurones 1D (plancher par bin)"
    else:
        noise_levels = [noise_psd_db for _ in noise_frequency]
        noise_floor_method = "médiane des bins non porteuses dans le transpondeur"
    return {
        "detector": DETECTOR_NAME,
        "version": DETECTOR_VERSION,
        "source": {
            "signal_file": spectrum_file,
            "params_file": params_file,
            "format": signal_format or "psd_db_npz",
            "f0_hz": float(f0_hz),
            "sample_rate_hz": float(sample_rate_hz),
            "transponder_bandwidth_hz": float(
                transponder_end_hz - transponder_start_hz
            ),
            "duration_s": None if duration_s is None else float(duration_s),
            "n_samples": None if n_samples is None else int(n_samples),
            "n_samples_analyzed": (
                None if n_samples is None else int(n_samples)
            ),
            "n_bins": int(freq_hz.size),
            "scale": float(scale),
            "full_scale": float(full_scale),
        },
        "spectrum": {
            "method": "périodogrammes moyennés (spectre simulé)",
            "window": None,
            "nperseg": int(freq_hz.size),
            "noverlap": None,
            "n_segments": None if n_avg is None else int(n_avg),
            "frequency_resolution_hz": bin_hz,
            "target_df_hz": None,
            "min_averages": None if n_avg is None else int(n_avg),
            "n_bins_in_band": n_bins_in_band,
        },
        "detection": {
            "method": "U-Net 1D (segmentation binaire) + post-traitement",
            "model": checkpoint,
            "threshold": float(threshold),
            "min_interval_bins": int(min_interval_bins),
            "max_hole_bins": int(max_hole_bins),
            "min_bandwidth_hz": float(min_interval_bins * bin_hz),
            "effective_min_bandwidth_hz": float(
                min_interval_bins * bin_hz
            ),
            "n_bins_in_band": n_bins_in_band,
            "margin_method": "peak_psd_db - noise_psd_db",
        },
        "noise_floor": {
            "method": noise_floor_method,
            "level_db": noise_levels,
            "frequency_hz": noise_frequency,
            "n_points": len(noise_frequency),
        },
        "n_carriers": len(carriers),
        "carriers": carriers,
    }


def write_carriers_json(payload: dict[str, Any], path: Path) -> Path:
    """Écrit un ``carriers.json`` lisible par le projet de caractérisation."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        handle.write("\n")
    temporary.replace(path)
    return path


def write_carriers_for_view(
    *,
    output_dir: Path,
    sample_id: int,
    intervals_hz: np.ndarray,
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    probability: np.ndarray | None = None,
    transponder_start_hz: float,
    transponder_end_hz: float,
    threshold: float,
    min_interval_bins: int,
    max_hole_bins: int,
    spectrum_file: str | None = None,
    n_avg: int | None = None,
    sample_rate_hz: float | None = None,
    checkpoint: str | None = None,
    f0_hz: float = 0.0,
    noise_floor_db: np.ndarray | None = None,
) -> Path:
    """Écrit ``<output_dir>/sample_XXXXXX/carriers.json`` pour une vue."""

    payload = carriers_payload(
        intervals_hz=intervals_hz,
        freq_hz=freq_hz,
        psd_db=psd_db,
        probability=probability,
        transponder_start_hz=transponder_start_hz,
        transponder_end_hz=transponder_end_hz,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        sample_id=sample_id,
        spectrum_file=spectrum_file,
        n_avg=n_avg,
        sample_rate_hz=sample_rate_hz,
        checkpoint=checkpoint,
        f0_hz=f0_hz,
        noise_floor_db=noise_floor_db,
    )
    path = Path(output_dir) / f"sample_{sample_id:06d}" / "carriers.json"
    return write_carriers_json(payload, path)

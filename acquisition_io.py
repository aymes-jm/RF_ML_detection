"""Lecture des descripteurs d'acquisition IQ et calcul de spectres moyens.

Le descripteur ``acquisition.json`` reprend le format du projet
``RF_transpondeur_characterization_with_DVB_analysis`` :

```json
{
  "descriptor": "acquisition",
  "version": "1.0",
  "f0_hz": 0.0,
  "sample_rate_hz": 40000000.0,
  "format": "int16_le",
  "signal_file": "signal.bin",
  "bandwidth_hz": 40000000.0,
  "scale": 0.2589,
  "full_scale": 32767.0,
  "n_samples": 4000000
}
```

Les formats ``int16_le`` et ``float32_le`` sont lus en IQ entrelacé
``I0, Q0, I1, Q1, ...``. Le signal renvoyé est complexe et divisé par
``scale`` pour retrouver les unités flottantes d'origine.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_INT16 = "int16_le"
FORMAT_FLOAT32 = "float32_le"
DEFAULT_FORMAT = FORMAT_INT16
DEFAULT_FULL_SCALE = 32767.0
FLOAT_FULL_SCALE = 1.0

_FORMAT_ALIASES = {
    "int16": FORMAT_INT16,
    "int16_le": FORMAT_INT16,
    "int16le": FORMAT_INT16,
    "int16_le_interleaved_iq": FORMAT_INT16,
    "i16": FORMAT_INT16,
    "s16": FORMAT_INT16,
    "ci16": FORMAT_INT16,
    "short": FORMAT_INT16,
    "float32": FORMAT_FLOAT32,
    "float32_le": FORMAT_FLOAT32,
    "float32le": FORMAT_FLOAT32,
    "float32_le_interleaved_iq": FORMAT_FLOAT32,
    "float": FORMAT_FLOAT32,
    "f32": FORMAT_FLOAT32,
    "complex64": FORMAT_FLOAT32,
    "complex64_le": FORMAT_FLOAT32,
    "c8": FORMAT_FLOAT32,
    "cf32": FORMAT_FLOAT32,
}


def normalize_format(value: str | None) -> str:
    """Retourne ``int16_le`` ou ``float32_le`` à partir d'un alias."""

    if value is None or str(value).strip() == "":
        return DEFAULT_FORMAT
    key = str(value).strip().lower().replace("-", "_")
    if key in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[key]
    if key.startswith(("int16", "i16", "s16")):
        return FORMAT_INT16
    if key.startswith(("float32", "complex64", "f32", "cf32")):
        return FORMAT_FLOAT32
    raise ValueError(
        f"Format I/Q non pris en charge : {value!r} "
        f"(attendu : {FORMAT_INT16} ou {FORMAT_FLOAT32})."
    )


def iq_dtype(fmt: str) -> np.dtype:
    return np.dtype("<f4") if normalize_format(fmt) == FORMAT_FLOAT32 else np.dtype("<i2")


@dataclass(frozen=True)
class Acquisition:
    """Contenu normalisé d'un ``acquisition.json``."""

    descriptor_path: Path
    signal_path: Path
    f0_hz: float
    sample_rate_hz: float
    bandwidth_hz: float
    format: str
    scale: float
    full_scale: float
    n_samples: int | None
    source: str
    raw: dict[str, Any]

    @property
    def signal_reference(self) -> str:
        """Chemin du fichier IQ relatif au descripteur, si possible."""

        try:
            return str(self.signal_path.relative_to(self.descriptor_path.parent))
        except ValueError:
            return str(self.signal_path)

    @property
    def descriptor_name(self) -> str:
        return self.descriptor_path.name


def _first_float(
    data: dict[str, Any],
    keys: tuple[str, ...],
    default: float | None,
) -> float | None:
    for key in keys:
        if key in data and data[key] is not None:
            try:
                value = float(data[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
    return default


def load_acquisition(path: Path) -> Acquisition:
    """Charge et normalise un descripteur d'acquisition."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Descripteur introuvable : {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Le descripteur d'acquisition doit être un objet JSON.")

    f0_hz = _first_float(
        raw,
        ("f0_hz", "center_frequency_hz", "center_freq_hz", "f0"),
        0.0,
    )
    sample_rate_hz = _first_float(
        raw,
        ("sample_rate_hz", "fs_hz", "sample_rate", "fs"),
        None,
    )
    if sample_rate_hz is None or sample_rate_hz <= 0.0:
        raise ValueError(
            "sample_rate_hz (ou fs_hz) absent ou invalide dans le descripteur."
        )

    bandwidth_hz = _first_float(
        raw,
        ("bandwidth_hz", "analysis_bandwidth_hz", "transponder_bandwidth_hz"),
        None,
    )
    if bandwidth_hz is None:
        bandwidth_hz = sample_rate_hz
    if bandwidth_hz <= 0.0 or bandwidth_hz > sample_rate_hz + 1.0:
        raise ValueError(
            f"Bande d'analyse invalide ({bandwidth_hz}) pour Fs={sample_rate_hz}."
        )

    fmt = normalize_format(
        raw.get("format") or raw.get("iq_format") or raw.get("sample_format")
    )
    full_scale = _first_float(
        raw,
        ("full_scale", "int16_full_scale", "peak_full_scale"),
        FLOAT_FULL_SCALE if fmt == FORMAT_FLOAT32 else DEFAULT_FULL_SCALE,
    )
    if full_scale is None or full_scale <= 0.0:
        full_scale = (
            FLOAT_FULL_SCALE if fmt == FORMAT_FLOAT32 else DEFAULT_FULL_SCALE
        )
    scale = _first_float(raw, ("scale", "int16_scale", "iq_scale"), None)
    if scale is None or scale <= 0.0:
        scale = FLOAT_FULL_SCALE if fmt == FORMAT_FLOAT32 else full_scale

    signal_name = (
        raw.get("signal_file")
        or raw.get("iq_file")
        or raw.get("file")
        or "signal.bin"
    )
    signal_path = Path(str(signal_name))
    if not signal_path.is_absolute():
        signal_path = path.parent / signal_path

    n_samples = raw.get("n_samples")
    if n_samples is not None:
        try:
            n_samples = int(n_samples)
        except (TypeError, ValueError):
            n_samples = None
        if n_samples is not None and n_samples <= 0:
            n_samples = None

    return Acquisition(
        descriptor_path=path,
        signal_path=signal_path,
        f0_hz=float(f0_hz or 0.0),
        sample_rate_hz=float(sample_rate_hz),
        bandwidth_hz=float(bandwidth_hz),
        format=fmt,
        scale=float(scale),
        full_scale=float(full_scale),
        n_samples=n_samples,
        source=str(raw.get("source", "acquisition")),
        raw=raw,
    )


def read_iq_file(acquisition: Acquisition) -> np.ndarray:
    """Lit le fichier IQ décrit et retourne un signal complex128 normalisé."""

    path = acquisition.signal_path
    if not path.is_file():
        raise FileNotFoundError(f"Fichier I/Q introuvable : {path}")
    raw = np.fromfile(path, dtype=iq_dtype(acquisition.format))
    if raw.size == 0:
        raise ValueError(f"Fichier I/Q vide : {path}")
    if raw.size % 2 != 0:
        raise ValueError(
            f"Nombre impair de valeurs dans {path} ; les échantillons I/Q "
            "doivent être entrelacés par paires."
        )

    if acquisition.format == FORMAT_FLOAT32:
        factor = acquisition.scale if acquisition.scale > 0 else 1.0
    else:
        factor = acquisition.scale
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("Facteur d'échelle I/Q invalide.")

    x = (
        raw[0::2].astype(np.float64)
        + 1j * raw[1::2].astype(np.float64)
    ) / factor
    if acquisition.n_samples is not None and x.size > acquisition.n_samples:
        x = x[: acquisition.n_samples]
    return x.astype(np.complex128, copy=False)


TRAINING_BIN_HZ = 80.0e6 / 8192.0
TRAINING_LENGTH_MULTIPLE = 32


def target_psd_length(
    bandwidth_hz: float,
    *,
    bin_hz: float = TRAINING_BIN_HZ,
    multiple: int = TRAINING_LENGTH_MULTIPLE,
    min_bins: int = 256,
) -> int:
    """Retourne une longueur de PSD proche de la résolution d'entraînement."""

    if bandwidth_hz <= 0 or bin_hz <= 0:
        raise ValueError("Bande passante et résolution doivent être > 0.")
    n_bins = int(round(bandwidth_hz / bin_hz))
    n_bins = max(min_bins, (n_bins // multiple) * multiple)
    if n_bins < multiple:
        n_bins = multiple
    return n_bins


def resample_psd_to_band(
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    *,
    bandwidth_hz: float,
    n_bins: int | None = None,
    normalize_noise: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Recadre une PSD sur la bande utile et la remet à la résolution modèle.

    Les flancs raides d'un filtre passe-bande, situés hors de la bande
    déclarée, sont ainsi exclus de l'entrée du U-Net. La PSD est interpolée
    en puissance linéaire, puis le plancher de bruit est ramené à 0 dB.
    """

    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    psd_db = np.asarray(psd_db, dtype=np.float64)
    if freq_hz.shape != psd_db.shape or freq_hz.size < 2:
        raise ValueError("freq_hz et psd_db doivent être alignés.")
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz doit être > 0.")
    if n_bins is None:
        n_bins = target_psd_length(bandwidth_hz)
    target_freq = np.linspace(
        -0.5 * bandwidth_hz,
        0.5 * bandwidth_hz,
        int(n_bins),
        endpoint=False,
        dtype=np.float64,
    )
    linear = np.power(10.0, psd_db / 10.0)
    in_band = np.abs(freq_hz) <= 0.5 * bandwidth_hz
    if int(in_band.sum()) < 2:
        raise ValueError("Pas assez de bins dans la bande déclarée.")
    target_linear = np.interp(
        target_freq,
        freq_hz[in_band],
        linear[in_band],
    )
    target_db = 10.0 * np.log10(np.maximum(target_linear, 1e-30))
    if normalize_noise:
        target_db = target_db - estimate_noise_floor_db(target_db)
    return target_freq, target_db


def estimate_noise_floor_db(psd_db: np.ndarray) -> float:
    """Estime le mode du plancher de bruit par histogramme.

    Le mode reste robuste même lorsque les porteuses occupent une grande
    partie de la bande : le bruit forme le pic le plus étroit de la
    distribution des niveaux.
    """

    values = np.asarray(psd_db, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    low, high = np.percentile(values, [1.0, 99.0])
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        return float(np.median(values))
    hist, edges = np.histogram(values, bins=256, range=(low, high))
    # Lissage léger pour éviter de choisir un bin isolé.
    kernel = np.asarray([1.0, 2.0, 3.0, 2.0, 1.0])
    kernel /= kernel.sum()
    hist = np.convolve(hist.astype(np.float64), kernel, mode="same")
    index = int(np.argmax(hist))
    center = 0.5 * (edges[index] + edges[index + 1])
    bin_width = float(edges[1] - edges[0])
    near = values[
        (values >= center - 2.0 * bin_width)
        & (values <= center + 2.0 * bin_width)
    ]
    if near.size == 0:
        return float(center)
    return float(np.median(near))


def compute_averaged_psd(
    x: np.ndarray,
    sample_rate_hz: float,
    *,
    bandwidth_hz: float | None = None,
    nperseg: int = 8192,
    max_segments: int = 256,
    normalize_noise: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Calcule une PSD moyennée compatible avec l'entraînement du U-Net.

    Retourne ``(freq_hz, psd_db, n_averages)``. La PSD est une densité
    (unités par Hz) calculée avec une fenêtre de Hann et 50 % de
    recouvrement. Le plancher de bruit est ramené à 0 dB par défaut, ce qui
    reproduit la convention des spectres simulés.
    """

    x = np.asarray(x, dtype=np.complex128)
    if x.size == 0:
        raise ValueError("Signal I/Q vide.")
    nperseg = int(nperseg)
    if nperseg < 256:
        nperseg = 256
    if x.size < nperseg:
        nperseg = int(2 ** max(8, int(math.floor(math.log2(x.size)))))
    if nperseg > x.size:
        nperseg = int(x.size)

    window = 0.5 - 0.5 * np.cos(
        2.0 * math.pi * np.arange(nperseg) / nperseg
    )
    window_power = float(np.sum(window**2))
    step = max(1, nperseg // 2)
    available = 1 + max(0, (x.size - nperseg) // step)
    if available <= 0:
        starts = [0]
    elif available <= max_segments:
        starts = list(range(0, available * step, step))
    else:
        starts = [
            int(round(value))
            for value in np.linspace(0, x.size - nperseg, max_segments)
        ]

    accumulator = np.zeros(nperseg, dtype=np.float64)
    for start in starts:
        segment = x[start : start + nperseg] * window
        spectrum = np.fft.fft(segment)
        accumulator += np.abs(spectrum) ** 2

    n_averages = len(starts)
    psd = accumulator / (n_averages * sample_rate_hz * window_power)
    freq_hz = np.fft.fftshift(
        np.fft.fftfreq(nperseg, d=1.0 / sample_rate_hz)
    )
    psd = np.fft.fftshift(psd)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-30))

    if normalize_noise:
        if bandwidth_hz is None:
            in_band = np.ones(psd_db.size, dtype=bool)
        else:
            in_band = np.abs(freq_hz) <= 0.5 * bandwidth_hz
        if np.any(in_band):
            floor_db = estimate_noise_floor_db(psd_db[in_band])
            psd_db = psd_db - floor_db

    return freq_hz, psd_db, n_averages

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from acquisition_io import (
    FORMAT_FLOAT32,
    FORMAT_INT16,
    compute_averaged_psd,
    load_acquisition,
    read_iq_file,
    resample_psd_to_band,
    target_psd_length,
)


def _write_descriptor(
    tmp_path: Path,
    *,
    signal_file: str,
    sample_rate_hz: float,
    fmt: str,
    scale: float,
    full_scale: float,
    n_samples: int,
    f0_hz: float = 0.0,
    bandwidth_hz: float | None = None,
) -> Path:
    descriptor = {
        "descriptor": "acquisition",
        "version": "1.0",
        "f0_hz": f0_hz,
        "sample_rate_hz": sample_rate_hz,
        "format": fmt,
        "signal_file": signal_file,
        "bandwidth_hz": bandwidth_hz or sample_rate_hz,
        "scale": scale,
        "full_scale": full_scale,
        "n_samples": n_samples,
        "source": "test",
    }
    path = tmp_path / "acquisition.json"
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    return path


def _write_int16_iq(path: Path, x: np.ndarray, scale: float) -> None:
    raw = np.empty(2 * x.size, dtype="<i2")
    raw[0::2] = np.clip(np.rint(x.real * scale), -32768, 32767).astype("<i2")
    raw[1::2] = np.clip(np.rint(x.imag * scale), -32768, 32767).astype("<i2")
    raw.tofile(path)


def _write_float32_iq(path: Path, x: np.ndarray) -> None:
    raw = np.empty(2 * x.size, dtype="<f4")
    raw[0::2] = x.real
    raw[1::2] = x.imag
    raw.tofile(path)


def test_load_int16_acquisition_and_read_iq(tmp_path: Path) -> None:
    fs = 1.0e6
    n = 4096
    scale = 1000.0
    rng = np.random.default_rng(0)
    x = (
        rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ) * 0.01
    signal = tmp_path / "signal.bin"
    _write_int16_iq(signal, x, scale)
    descriptor = _write_descriptor(
        tmp_path,
        signal_file="signal.bin",
        sample_rate_hz=fs,
        fmt=FORMAT_INT16,
        scale=scale,
        full_scale=32767.0,
        n_samples=n,
        f0_hz=12.5e6,
    )

    acquisition = load_acquisition(descriptor)
    assert acquisition.signal_path == signal
    assert acquisition.sample_rate_hz == fs
    assert acquisition.f0_hz == 12.5e6
    assert acquisition.format == FORMAT_INT16
    assert acquisition.n_samples == n

    loaded = read_iq_file(acquisition)
    assert loaded.shape == (n,)
    assert loaded.dtype == np.complex128
    assert np.max(np.abs(loaded - x)) < 2.0 / scale


def test_float32_acquisition_and_truncation(tmp_path: Path) -> None:
    fs = 2.0e6
    n = 2048
    rng = np.random.default_rng(1)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    signal = tmp_path / "capture.bin"
    _write_float32_iq(signal, x)
    descriptor = _write_descriptor(
        tmp_path,
        signal_file="capture.bin",
        sample_rate_hz=fs,
        fmt=FORMAT_FLOAT32,
        scale=1.0,
        full_scale=1.0,
        n_samples=n // 2,
        bandwidth_hz=1.5e6,
    )

    acquisition = load_acquisition(descriptor)
    assert acquisition.format == FORMAT_FLOAT32
    assert acquisition.bandwidth_hz == 1.5e6
    loaded = read_iq_file(acquisition)
    assert loaded.shape == (n // 2,)
    assert np.allclose(loaded, x[: n // 2], atol=1e-6)


def test_compute_averaged_psd_normalizes_noise() -> None:
    fs = 4.0e6
    n = 400_000  # 0,1 s
    rng = np.random.default_rng(2)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    freq_hz, psd_db, n_avg = compute_averaged_psd(
        noise,
        fs,
        bandwidth_hz=4e6,
        nperseg=1024,
        max_segments=128,
    )

    assert freq_hz.shape == psd_db.shape == (1024,)
    assert np.all(np.isfinite(psd_db))
    assert 16 <= n_avg <= 128
    floor = np.median(psd_db[(freq_hz > -1e6) & (freq_hz < 1e6)])
    assert abs(floor) < 1.0


def test_target_psd_length_matches_training_resolution() -> None:
    assert target_psd_length(80e6) == 8192
    assert target_psd_length(40e6) == 4096
    length = target_psd_length(72e6)
    assert length % 32 == 0
    assert abs(length - 72e6 / (80e6 / 8192)) < 64


def test_resample_psd_excludes_filter_flanks() -> None:
    freq_hz = np.linspace(-46.7e6, 46.7e6, 8192, endpoint=False)
    psd_db = np.zeros_like(freq_hz)
    # Flancs de filtre hors bande : +25 dB au-delà de ±40 MHz.
    psd_db[np.abs(freq_hz) > 40e6] = 25.0
    # Une porteuse dans la bande utile.
    carrier = (freq_hz > 2e6) & (freq_hz < 4e6)
    psd_db[carrier] = 12.0

    out_freq, out_psd = resample_psd_to_band(
        freq_hz, psd_db, bandwidth_hz=80e6
    )

    assert out_freq.size == 8192
    assert out_freq[0] == pytest.approx(-40e6)
    assert out_freq[-1] < 40e6
    assert np.max(out_psd[out_freq < -38e6]) < 3.0
    assert np.max(out_psd[out_freq > 38e6]) < 3.0
    inside = (out_freq > 2e6) & (out_freq < 4e6)
    assert np.median(out_psd[inside]) > 10.0


def test_missing_sample_rate_is_rejected(tmp_path: Path) -> None:
    descriptor = tmp_path / "acquisition.json"
    descriptor.write_text(
        json.dumps({"signal_file": "signal.bin", "format": "int16_le"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_acquisition(descriptor)

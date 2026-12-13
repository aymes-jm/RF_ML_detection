from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from carriers_io import carriers_payload, write_carriers_json

REQUIRED_TOP_LEVEL = {
    "detector",
    "version",
    "source",
    "spectrum",
    "detection",
    "noise_floor",
    "n_carriers",
    "carriers",
}
REQUIRED_CARRIER_FIELDS = {
    "id",
    "center_freq_hz",
    "bandwidth_hz",
    "occupied_band_hz",
    "snr_db",
    "peak_psd_db",
    "noise_psd_db",
    "cfar_margin_db",
    "support_bins",
    "frequency_resolution_hz",
    "bandwidth_resolution_limited",
    "center_freq_rf_hz",
    "occupied_band_rf_hz",
}


def _synthetic_spectrum() -> tuple[np.ndarray, np.ndarray]:
    freq_hz = np.linspace(-5e6, 5e6, 1001, dtype=np.float64)
    psd_db = np.zeros_like(freq_hz)
    for start, end in ((-3.0e6, -1.0e6), (1.0e6, 3.0e6)):
        inside = (freq_hz >= start) & (freq_hz < end)
        psd_db[inside] = 12.0
    return freq_hz, psd_db


def test_carriers_payload_is_compatible() -> None:
    freq_hz, psd_db = _synthetic_spectrum()
    intervals = np.asarray(
        [[-3.0e6, -1.0e6], [1.0e6, 3.0e6]], dtype=np.float64
    )
    probability = (psd_db > 6.0).astype(np.float64)
    payload = carriers_payload(
        intervals_hz=intervals,
        freq_hz=freq_hz,
        psd_db=psd_db,
        probability=probability,
        transponder_start_hz=-5e6,
        transponder_end_hz=5e6,
        threshold=0.5,
        min_interval_bins=3,
        max_hole_bins=0,
        n_avg=64,
        checkpoint="runs/unet/best.pt",
    )

    assert REQUIRED_TOP_LEVEL <= set(payload)
    assert payload["n_carriers"] == 2
    assert payload["source"]["transponder_bandwidth_hz"] == 10e6
    assert payload["source"]["f0_hz"] == 0.0
    assert payload["spectrum"]["n_segments"] == 64
    assert payload["detection"]["threshold"] == 0.5

    carriers = payload["carriers"]
    assert [carrier["id"] for carrier in carriers] == [0, 1]
    assert carriers[0]["center_freq_hz"] < carriers[1]["center_freq_hz"]
    for carrier in carriers:
        assert REQUIRED_CARRIER_FIELDS <= set(carrier)
        assert carrier["occupied_band_hz"][1] > carrier["occupied_band_hz"][0]
        assert carrier["bandwidth_hz"] > 0.0
        assert carrier["support_bins"] > 0
        assert carrier["snr_db"] > 0.0
        assert carrier["peak_psd_db"] > carrier["noise_psd_db"]
        assert carrier["center_freq_rf_hz"] == carrier["center_freq_hz"]
        assert carrier["is_dvb"] is False


def test_carriers_payload_handles_empty_detection() -> None:
    freq_hz, psd_db = _synthetic_spectrum()
    payload = carriers_payload(
        intervals_hz=np.empty((0, 2), dtype=np.float64),
        freq_hz=freq_hz,
        psd_db=psd_db,
        transponder_start_hz=-5e6,
        transponder_end_hz=5e6,
        threshold=0.7,
        min_interval_bins=6,
        max_hole_bins=0,
    )

    assert payload["n_carriers"] == 0
    assert payload["carriers"] == []
    assert payload["detection"]["min_bandwidth_hz"] > 0.0


def test_write_carriers_json_roundtrip(tmp_path: Path) -> None:
    freq_hz, psd_db = _synthetic_spectrum()
    payload = carriers_payload(
        intervals_hz=np.asarray([[-3e6, -1e6]], dtype=np.float64),
        freq_hz=freq_hz,
        psd_db=psd_db,
        transponder_start_hz=-5e6,
        transponder_end_hz=5e6,
        threshold=0.5,
        min_interval_bins=3,
        max_hole_bins=0,
    )
    path = write_carriers_json(payload, tmp_path / "carriers.json")

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["n_carriers"] == 1
    assert loaded["carriers"][0]["id"] == 0
    assert loaded["detector"] == "unet1d"

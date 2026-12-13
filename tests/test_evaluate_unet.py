from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from detect_carriers import main as detect_carriers_main
from evaluate_unet import interval_iou, load_sim_config, main, match_intervals
from simulate_transponder import SimConfig, generate_dataset
from train_unet import main as train_main


def test_interval_iou() -> None:
    assert interval_iou([0.0, 10.0], [0.0, 10.0]) == pytest.approx(1.0)
    assert interval_iou([0.0, 10.0], [5.0, 15.0]) == pytest.approx(1.0 / 3.0)
    assert interval_iou([0.0, 10.0], [10.0, 20.0]) == pytest.approx(0.0)
    assert interval_iou([0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)


def test_match_intervals_perfect_and_threshold() -> None:
    true = np.asarray(
        [[-3e6, -2e6], [0.0, 1e6], [2e6, 3e6]],
        dtype=np.float64,
    )
    pred = np.asarray(
        [[-3e6, -2e6], [0.0, 0.9e6], [2.5e6, 3.5e6], [5e6, 5.5e6]],
        dtype=np.float64,
    )

    match = match_intervals(true, pred, iou_threshold=0.5)
    assert match.n_matched == 2
    assert match.missed == [2]
    assert match.extra == [2, 3]
    assert match.pairs[0][0] == 0
    assert match.pairs[0][2] == pytest.approx(1.0)


def test_match_intervals_empty() -> None:
    none = np.empty((0, 2), dtype=np.float64)
    some = np.asarray([[0.0, 1e6]], dtype=np.float64)

    assert match_intervals(none, some).n_missed == 0
    assert match_intervals(none, some).n_extra == 1
    assert match_intervals(some, none).n_missed == 1
    assert match_intervals(none, none).n_matched == 0


def test_load_sim_config_roundtrip(tmp_path: Path) -> None:
    cfg = SimConfig(n_fft=512, n_carriers_min=3, n_carriers_max=5)
    generate_dataset(cfg, n_samples=2, seed=0, output_dir=tmp_path, plot_count=0)
    loaded = load_sim_config(tmp_path)
    assert loaded.n_fft == 512
    assert loaded.n_carriers_min == 3
    assert isinstance(loaded.rolloffs, tuple)


def test_evaluation_end_to_end(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    cfg = SimConfig(
        n_fft=512,
        n_carriers_min=3,
        n_carriers_max=5,
        avg_min=16,
        avg_max=16,
    )
    generate_dataset(cfg, n_samples=8, seed=3, output_dir=train_dir, plot_count=0)

    run_dir = tmp_path / "run"
    assert (
        train_main(
            [
                "--data-dir",
                str(train_dir),
                "--output-dir",
                str(run_dir),
                "--epochs",
                "2",
                "--batch-size",
                "2",
                "--base-channels",
                "4",
                "--depth",
                "3",
                "--val-fraction",
                "0.25",
                "--test-fraction",
                "0.25",
                "--prediction-plots",
                "0",
                "--device",
                "cpu",
                "--no-amp",
            ]
        )
        == 0
    )

    eval_dir = tmp_path / "eval"
    assert (
        main(
            [
                "--checkpoint",
                str(run_dir / "best.pt"),
                "--reference-data-dir",
                str(train_dir),
                "--output-dir",
                str(eval_dir),
                "--n-samples",
                "4",
                "--generation-seed",
                "99",
                "--batch-size",
                "2",
                "--device",
                "cpu",
                "--no-amp",
                "--failure-plots",
                "1",
            ]
        )
        == 0
    )

    summary = json.loads((eval_dir / "summary.json").read_text())
    assert summary["n_samples"] == 4
    assert 0.0 <= summary["success"]["overall_rate"] <= 1.0
    assert 0.0 <= summary["success"]["mask_rate"] <= 1.0
    assert 0.0 <= summary["success"]["carriers_rate"] <= 1.0
    assert summary["carrier_metrics"]["n_true"] > 0
    assert (
        summary["failure_modes"]["missed_fused"]
        + summary["failure_modes"]["missed_absent"]
        == summary["carrier_metrics"]["n_missed"]
    )
    assert (
        summary["failure_modes"]["extra_fragment"]
        + summary["failure_modes"]["extra_false"]
        == summary["carrier_metrics"]["n_extra"]
    )
    assert len(summary["detection_by_snr_db"]) == 4
    assert len(summary["detection_by_symbol_rate"]) == 4

    lines = (eval_dir / "per_sample.csv").read_text().strip().splitlines()
    assert len(lines) == 5
    assert "success" in lines[0]
    assert "missed_fused" in lines[0]
    assert (eval_dir / "report.md").exists()
    assert len(list((eval_dir / "generated_spectra" / "spectra").glob("*.npz"))) == 4
    assert len(list((eval_dir / "predictions").glob("*.npz"))) == 4
    carriers_files = sorted(
        (eval_dir / "carriers").glob("sample_*/carriers.json")
    )
    assert len(carriers_files) == 4
    carriers = json.loads(carriers_files[0].read_text(encoding="utf-8"))
    assert carriers["n_carriers"] == len(carriers["carriers"])
    assert "carriers" in carriers and isinstance(carriers["carriers"], list)

    single_output = tmp_path / "carriers.json"
    assert (
        detect_carriers_main(
            [
                "--checkpoint",
                str(run_dir / "best.pt"),
                "--spectrum",
                str(
                    eval_dir
                    / "generated_spectra"
                    / "spectra"
                    / "sample_000000.npz"
                ),
                "--output",
                str(single_output),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    single = json.loads(single_output.read_text(encoding="utf-8"))
    assert single["n_carriers"] == len(single["carriers"])
    assert single["carriers"] == [] or single["carriers"][0]["id"] == 0

    # Entrée acquisition.json (IQ int16 entrelacé).
    acquisition_dir = tmp_path / "acquisition"
    acquisition_dir.mkdir()
    fs = 1.0e6
    n_samples = 8192
    rng = np.random.default_rng(5)
    iq = 0.01 * (
        rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
    )
    scale = 1000.0
    raw = np.empty(2 * n_samples, dtype="<i2")
    raw[0::2] = np.rint(iq.real * scale).astype("<i2")
    raw[1::2] = np.rint(iq.imag * scale).astype("<i2")
    raw.tofile(acquisition_dir / "signal.bin")
    descriptor = {
        "descriptor": "acquisition",
        "version": "1.0",
        "f0_hz": 0.0,
        "sample_rate_hz": fs,
        "format": "int16_le",
        "signal_file": "signal.bin",
        "bandwidth_hz": fs,
        "scale": scale,
        "full_scale": 32767.0,
        "n_samples": n_samples,
    }
    (acquisition_dir / "acquisition.json").write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    acquisition_output = tmp_path / "carriers_acquisition.json"
    assert (
        detect_carriers_main(
            [
                "--checkpoint",
                str(run_dir / "best.pt"),
                "--acquisition",
                str(acquisition_dir / "acquisition.json"),
                "--output",
                str(acquisition_output),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    acquisition_payload = json.loads(
        acquisition_output.read_text(encoding="utf-8")
    )
    assert acquisition_payload["source"]["format"] == "int16_le"
    assert acquisition_payload["source"]["n_samples"] == n_samples
    assert acquisition_payload["n_carriers"] == len(
        acquisition_payload["carriers"]
    )


def test_missing_checkpoint_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        main(
            [
                "--checkpoint",
                str(tmp_path / "absent.pt"),
                "--reference-data-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "eval"),
                "--n-samples",
                "2",
                "--device",
                "cpu",
                "--no-amp",
            ]
        )

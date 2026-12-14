from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from carriers_io import carriers_payload
from detect_carriers import main as detect_carriers_main
from estimate_noise_floor import main as estimate_noise_floor_main
from noise_floor import (
    NoiseFloorLoss,
    NoiseFloorNet1D,
    discover_noise_floor_checkpoint,
    expected_noise_floor_db,
    load_noise_floor_dataset,
    sim_config_from_raw,
)
from simulate_transponder import SimConfig, _channel_gain_linear, generate_dataset
from train_noise_floor import main as train_noise_floor_main
from train_unet import main as train_unet_main


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dataset_dir = tmp_path_factory.mktemp("noise_floor_dataset")
    cfg = SimConfig(
        n_fft=512,
        n_carriers_min=3,
        n_carriers_max=5,
        avg_min=16,
        avg_max=32,
    )
    generate_dataset(cfg, n_samples=8, seed=5, output_dir=dataset_dir, plot_count=0)
    return dataset_dir


def test_expected_noise_floor_matches_channel_gain() -> None:
    cfg = SimConfig(
        n_fft=256,
        transponder_bw_hz=72e6,
        ripple_db_max=5.0,
        ripple_cycles_max=5,
        edge_taper_hz=2.0e6,
    )
    freq_hz = np.fft.fftshift(
        np.fft.fftfreq(cfg.n_fft, d=1.0 / cfg.sample_rate_hz)
    ).astype(np.float64)
    ripple_db, cycles, phase = 4.5, 3, 0.8
    mod_depth, mod_cycles, mod_phase = 0.5, 1, 0.4
    gain = _channel_gain_linear(
        freq_hz,
        cfg,
        ripple_db,
        cycles,
        phase,
        mod_depth,
        mod_cycles,
        mod_phase,
    )
    floor_db = expected_noise_floor_db(
        freq_hz,
        cfg,
        ripple_db,
        cycles,
        phase,
        mod_depth,
        mod_cycles,
        mod_phase,
    )
    assert np.allclose(floor_db, 10.0 * np.log10(cfg.noise_psd * gain))

    # Bords du transpondeur : gain ramené à 1 (0 dB).
    edges = np.abs(freq_hz) == pytest.approx(36e6, abs=cfg.bin_hz)
    assert np.allclose(floor_db[edges], 10.0 * np.log10(cfg.noise_psd), atol=0.2)
    # Le plancher varie bien à l'intérieur de la bande.
    in_band = np.abs(freq_hz) < 30e6
    assert np.ptp(floor_db[in_band]) > 3.0


def test_discover_noise_floor_checkpoint(tmp_path: Path) -> None:
    assert discover_noise_floor_checkpoint(tmp_path) is None

    older = tmp_path / "noise_floor_100" / "best.pt"
    newer = tmp_path / "noise_floor_200" / "best.pt"
    older.parent.mkdir()
    newer.parent.mkdir()
    older.write_bytes(b"x")
    newer.write_bytes(b"y")
    assert discover_noise_floor_checkpoint(tmp_path) in {older, newer}

    preferred = tmp_path / "noise_floor_4500" / "best.pt"
    preferred.parent.mkdir()
    preferred.write_bytes(b"z")
    assert discover_noise_floor_checkpoint(tmp_path) == preferred


def test_sim_config_without_edge_taper_uses_zero() -> None:
    raw = dataclasses.asdict(SimConfig())
    raw.pop("edge_taper_hz", None)
    cfg = sim_config_from_raw(raw)
    assert cfg.edge_taper_hz == 0.0


def test_sim_config_without_ripple_modulation_uses_zero() -> None:
    raw = dataclasses.asdict(SimConfig())
    raw.pop("ripple_mod_depth_max", None)
    raw.pop("ripple_mod_cycles_max", None)
    cfg = sim_config_from_raw(raw)
    assert cfg.ripple_mod_depth_max == 0.0
    assert cfg.ripple_mod_cycles_max == 0


def test_load_noise_floor_dataset_produces_relative_targets(
    tiny_dataset: Path,
) -> None:
    data = load_noise_floor_dataset(tiny_dataset)
    assert data.x_rel.shape == (8, 512)
    assert data.target_rel.shape == (8, 512)
    assert data.mask.shape == (8, 512)
    assert data.in_band.shape == (8, 512)
    assert np.all(np.isfinite(data.x_rel))
    assert np.all(np.isfinite(data.target_rel))
    # La cible est le plancher absolu moins la référence de chaque vue.
    assert data.target_rel.min() > -10.0
    assert data.target_rel.max() < 10.0


def test_noise_floor_net_forward_backward_and_loss() -> None:
    model = NoiseFloorNet1D(base_channels=4, depth=3)
    x = torch.randn(2, 1, 512)
    prediction = model(x)
    assert prediction.shape == (2, 1, 512)
    target = torch.zeros(2, 1, 512)
    carrier_mask = (torch.rand(2, 1, 512) > 0.7).float()
    in_band = torch.ones(2, 1, 512)
    loss = NoiseFloorLoss()(prediction, target, carrier_mask, in_band)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_noise_floor_training_estimation_and_carriers_integration(
    tiny_dataset: Path,
    tmp_path: Path,
) -> None:
    noise_run = tmp_path / "noise_run"
    assert (
        train_noise_floor_main(
            [
                "--data-dir",
                str(tiny_dataset),
                "--output-dir",
                str(noise_run),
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
                "1",
                "--device",
                "cpu",
                "--no-amp",
            ]
        )
        == 0
    )
    for name in (
        "best.pt",
        "last.pt",
        "history.csv",
        "split.json",
        "training_config.json",
        "test_metrics.json",
        "training_curves.png",
    ):
        assert (noise_run / name).exists(), name
    assert len(list((noise_run / "predictions").glob("sample_*.npz"))) == 2
    assert len(list((noise_run / "prediction_plots").glob("*.png"))) == 1

    metrics = json.loads((noise_run / "test_metrics.json").read_text())
    assert metrics["best_epoch"] >= 1
    for key in (
        "mae_db",
        "rmse_db",
        "mae_db_in_band",
        "mae_db_noise_bins",
        "mae_db_carrier_bins",
        "global_floor_mae_db",
    ):
        assert key in metrics
        assert np.isfinite(metrics[key])

    spectrum_path = tiny_dataset / "spectra" / "sample_000000.npz"
    output_json = tmp_path / "noise_floor.json"
    output_plot = tmp_path / "noise_floor.png"
    assert (
        estimate_noise_floor_main(
            [
                "--checkpoint",
                str(noise_run / "best.pt"),
                "--spectrum",
                str(spectrum_path),
                "--output",
                str(output_json),
                "--plot",
                str(output_plot),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["estimator"] == "noise_floor_unet1d"
    noise = payload["noise_floor"]
    assert noise["n_bins"] == 512
    assert len(noise["frequency_hz"]) == 512
    assert len(noise["level_db"]) == 512
    assert all(np.isfinite(noise["level_db"]))
    assert output_plot.exists()

    # Intégration directe dans carriers.json avec un plancher par bin.
    freq_hz = np.linspace(-5e6, 5e6, 101, dtype=np.float64)
    psd_db = np.zeros_like(freq_hz)
    carriers_mask = ((freq_hz > -3e6) & (freq_hz < -1e6)) | (
        (freq_hz > 1e6) & (freq_hz < 3e6)
    )
    psd_db[carriers_mask] = 12.0
    interval = np.asarray([[-3e6, -1e6], [1e6, 3e6]], dtype=np.float64)
    local_floor = np.linspace(-1.0, 1.0, freq_hz.size)
    carrier_payload = carriers_payload(
        intervals_hz=interval,
        freq_hz=freq_hz,
        psd_db=psd_db,
        transponder_start_hz=-5e6,
        transponder_end_hz=5e6,
        threshold=0.5,
        min_interval_bins=3,
        max_hole_bins=0,
        noise_floor_db=local_floor,
    )
    assert "réseau" in carrier_payload["noise_floor"]["method"]
    assert len(carrier_payload["noise_floor"]["level_db"]) > 0
    assert np.allclose(
        carrier_payload["noise_floor"]["level_db"],
        local_floor[:: max(1, int(np.ceil(freq_hz.size / 2048.0)))],
    )
    assert carrier_payload["carriers"][0]["noise_psd_db"] == pytest.approx(
        float(np.mean(local_floor[(freq_hz >= -3e6) & (freq_hz < -1e6)])),
        abs=0.05,
    )

    # Intégration de bout en bout avec un détecteur U-Net minuscule.
    detector_run = tmp_path / "detector_run"
    assert (
        train_unet_main(
            [
                "--data-dir",
                str(tiny_dataset),
                "--output-dir",
                str(detector_run),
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
    carriers_output = tmp_path / "carriers_with_floor.json"
    assert (
        detect_carriers_main(
            [
                "--checkpoint",
                str(detector_run / "best.pt"),
                "--spectrum",
                str(spectrum_path),
                "--output",
                str(carriers_output),
                "--noise-floor-checkpoint",
                str(noise_run / "best.pt"),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    detect_payload = json.loads(carriers_output.read_text(encoding="utf-8"))
    assert "réseau" in detect_payload["noise_floor"]["method"]


def test_noise_floor_fine_tuning_from_checkpoint(
    tiny_dataset: Path,
    tmp_path: Path,
) -> None:
    base_run = tmp_path / "base_run"
    base_args = [
        "--data-dir",
        str(tiny_dataset),
        "--output-dir",
        str(base_run),
        "--epochs",
        "1",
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
    assert train_noise_floor_main(base_args) == 0
    base_checkpoint = torch.load(
        base_run / "best.pt",
        map_location="cpu",
        weights_only=False,
    )

    fine_run = tmp_path / "fine_run"
    fine_args = list(base_args)
    fine_args[fine_args.index("--output-dir") + 1] = str(fine_run)
    fine_args.extend(
        ["--init-checkpoint", str(base_run / "best.pt")]
    )
    assert train_noise_floor_main(fine_args) == 0

    fine_checkpoint = torch.load(
        fine_run / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert fine_checkpoint["norm_mean"] == pytest.approx(
        base_checkpoint["norm_mean"]
    )
    assert fine_checkpoint["norm_std"] == pytest.approx(
        base_checkpoint["norm_std"]
    )
    assert Path(fine_checkpoint["args"]["init_checkpoint"]) == (
        base_run / "best.pt"
    )


def test_estimate_noise_floor_on_iq_acquisition(
    tiny_dataset: Path,
    tmp_path: Path,
) -> None:
    noise_run = tmp_path / "noise_run_acq"
    assert (
        train_noise_floor_main(
            [
                "--data-dir",
                str(tiny_dataset),
                "--output-dir",
                str(noise_run),
                "--epochs",
                "1",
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

    rng = np.random.default_rng(7)
    n = 16384
    fs = 1.0e6
    iq = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    raw = np.empty(2 * n, dtype="<f4")
    raw[0::2] = iq.real
    raw[1::2] = iq.imag
    signal_path = tmp_path / "capture.bin"
    raw.tofile(signal_path)
    descriptor = {
        "descriptor": "acquisition",
        "version": "1.0",
        "f0_hz": 10.0e6,
        "sample_rate_hz": fs,
        "format": "float32_le",
        "signal_file": "capture.bin",
        "bandwidth_hz": 0.8e6,
        "scale": 1.0,
        "full_scale": 1.0,
        "n_samples": n,
        "source": "test",
    }
    acquisition_path = tmp_path / "acquisition.json"
    acquisition_path.write_text(json.dumps(descriptor), encoding="utf-8")

    output_json = tmp_path / "noise_floor_acq.json"
    assert (
        estimate_noise_floor_main(
            [
                "--checkpoint",
                str(noise_run / "best.pt"),
                "--acquisition",
                str(acquisition_path),
                "--output",
                str(output_json),
                "--nperseg",
                "1024",
                "--max-segments",
                "8",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["source"]["type"] == "acquisition"
    assert payload["source"]["f0_hz"] == pytest.approx(10.0e6)
    noise = payload["noise_floor"]
    assert noise["n_bins"] == len(noise["level_db"]) == len(
        noise["frequency_hz"]
    )
    assert noise["n_bins"] >= 256
    assert all(np.isfinite(noise["level_db"]))
    # Le plancher est normalisé autour de 0 dB par la PSD Welch.
    assert abs(noise["global_floor_db"]) < 20.0

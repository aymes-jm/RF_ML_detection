from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simulate_transponder import (
    SimConfig,
    _channel_gain_linear,
    _sample_ripple,
    build_signal_psd,
    generate_dataset,
    generate_sample,
    srrc_power_shape,
)


def small_config(**overrides: object) -> SimConfig:
    base = dict(
        n_fft=4096,
        n_carriers_min=10,
        n_carriers_max=12,
        avg_min=16,
        avg_max=64,
        occupancy_min=0.65,
        occupancy_max=0.85,
    )
    base.update(overrides)
    return SimConfig(**base)  # type: ignore[arg-type]


def test_srrc_shape_support_and_normalization() -> None:
    symbol_rate = 1.0e6
    beta = 0.2
    freq = np.linspace(-1.0e6, 1.0e6, 200_001)
    shape = srrc_power_shape(freq, symbol_rate, beta)

    support = np.abs(freq) <= 0.5 * (1.0 + beta) * symbol_rate
    assert np.all(shape[~support] == 0.0)
    assert np.isclose(shape[np.argmin(np.abs(freq))], 1.0)
    # Moyenne de |H(f)|^2 sur le support (1 + beta) * Rs : 1 / (1 + beta).
    assert shape[support].mean() == pytest.approx(1.0 / (1.0 + beta), rel=1e-4)


def test_generate_sample_geometry_and_labels() -> None:
    cfg = small_config()
    sample = generate_sample(cfg, np.random.default_rng(123), sample_id=4)

    assert sample.freq_hz.shape == (cfg.n_fft,)
    assert sample.psd_db.shape == (cfg.n_fft,)
    assert sample.mask.shape == (cfg.n_fft,)
    assert np.all(np.isfinite(sample.psd_db))
    assert sample.n_avg in {16, 32, 64, 128, 256}
    assert cfg.n_carriers_min <= len(sample.carriers) <= cfg.n_carriers_max

    starts = np.asarray([c.start_hz for c in sample.carriers])
    ends = np.asarray([c.end_hz for c in sample.carriers])
    assert np.all(starts[1:] >= ends[:-1] - 1e-6)
    assert starts[0] >= cfg.transponder_start_hz - 1e-6
    assert ends[-1] <= cfg.transponder_end_hz + 1e-6

    for carrier in sample.carriers:
        assert carrier.symbol_rate_hz >= cfg.symbol_rate_min_hz - 1e-3
        assert carrier.symbol_rate_hz <= cfg.symbol_rate_max_hz + 1e-3
        assert carrier.rolloff in cfg.rolloffs
        assert cfg.snr_db_min <= carrier.snr_db <= cfg.snr_db_max
        assert carrier.end_hz > carrier.start_hz

    # Un minimum de deux bins entre deux supports doit laisser des zéros
    # exploitables entre deux porteuses dans le masque.
    for left, right in zip(sample.carriers, sample.carriers[1:]):
        gap = right.start_hz - left.end_hz
        assert gap >= cfg.min_gap_bins * cfg.bin_hz - 1e-6

    assert int(sample.mask.sum()) > 0
    expected_mask = np.zeros(cfg.n_fft, dtype=np.uint8)
    for carrier in sample.carriers:
        expected_mask[
            (sample.freq_hz >= carrier.start_hz)
            & (sample.freq_hz < carrier.end_hz)
        ] = 1
    assert np.array_equal(sample.mask, expected_mask)

    # Chaque porteuse doit former une composante connexe distincte dans le
    # masque (pas de fusion de deux porteuses accolées).
    transitions = np.diff(np.concatenate(([0], sample.mask.astype(np.int8), [0])))
    assert int(np.sum(transitions == 1)) == len(sample.carriers)
    assert int(np.sum(transitions == -1)) == len(sample.carriers)


def test_channel_gain_is_smooth_at_transponder_edges() -> None:
    cfg = small_config(
        ripple_db_max=5.0,
        ripple_cycles_max=5,
        edge_taper_hz=2.0e6,
    )
    freq = np.linspace(
        cfg.transponder_start_hz,
        cfg.transponder_end_hz,
        20_001,
    )
    gain = _channel_gain_linear(
        freq,
        cfg,
        ripple_pp_db=5.0,
        ripple_cycles=3,
        ripple_phase_rad=0.7,
    )
    # Le gain vaut 1 exactement aux deux bords, puis rejoint l'ondulation.
    assert gain[0] == pytest.approx(1.0, abs=1e-9)
    assert gain[-1] == pytest.approx(1.0, abs=1e-9)
    # À 2 MHz des bords, l'ondulation est pleinement appliquée.
    inner = (freq > cfg.transponder_start_hz + 2.1e6) & (
        freq < cfg.transponder_end_hz - 2.1e6
    )
    assert np.ptp(10.0 * np.log10(gain[inner])) > 3.0
    # Pas de saut de gain entre deux bins voisins près du bord.
    max_step_db = np.max(
        np.abs(np.diff(10.0 * np.log10(gain)))
    )
    assert max_step_db < 0.05


def test_channel_gain_secondary_slow_amplitude_modulation() -> None:
    cfg = small_config(edge_taper_hz=0.0)
    freq = np.linspace(
        cfg.transponder_start_hz,
        cfg.transponder_end_hz,
        20_001,
    )
    ripple_pp, cycles, phase = 4.0, 5, 0.3
    mod_depth, mod_cycles, mod_phase = 0.6, 1, 0.4
    gain = _channel_gain_linear(
        freq,
        cfg,
        ripple_pp,
        cycles,
        phase,
        mod_depth,
        mod_cycles,
        mod_phase,
    )
    u = (freq - cfg.transponder_start_hz) / cfg.transponder_bw_hz
    envelope = 1.0 + mod_depth * np.cos(
        2.0 * np.pi * mod_cycles * u + mod_phase
    )
    expected_db = (
        0.5
        * ripple_pp
        * envelope
        * np.cos(2.0 * np.pi * cycles * u + phase)
    )
    gain_db = 10.0 * np.log10(gain)
    assert np.allclose(gain_db, expected_db, atol=1e-9)

    # L'amplitude locale de l'ondulation varie lentement sur la bande.
    left = (u > 0.0) & (u < 0.25)
    middle = (u > 0.35) & (u < 0.65)
    assert np.ptp(gain_db[left]) > 2.0 * np.ptp(gain_db[middle])

    # Sans cycle de modulation, le gain est identique au modèle constant.
    base = _channel_gain_linear(freq, cfg, ripple_pp, cycles, phase)
    unmodulated = _channel_gain_linear(
        freq, cfg, ripple_pp, cycles, phase, mod_depth, 0, mod_phase
    )
    assert np.allclose(unmodulated, base)


def test_sample_ripple_draws_slow_modulation() -> None:
    cfg = small_config(
        ripple_db_max=5.0,
        ripple_cycles_max=5,
        ripple_mod_depth_max=0.7,
        ripple_mod_cycles_max=3,
    )
    rng = np.random.default_rng(1234)
    draws = [_sample_ripple(rng, cfg) for _ in range(400)]
    for ripple_pp, cycles, phase, depth, mod_cycles, mod_phase in draws:
        assert 0.0 <= ripple_pp <= 5.0
        assert 0 <= cycles <= 5
        assert 0.0 <= phase <= 2.0 * np.pi + 1e-9
        assert 0.0 <= depth <= 0.7
        assert 0 <= mod_cycles <= 3
        if cycles == 0 or mod_cycles == 0:
            assert depth == 0.0
            assert mod_phase == 0.0
        else:
            assert 0.0 <= mod_phase <= 2.0 * np.pi + 1e-9
    assert any(draw[4] > 0 for draw in draws)
    assert any(draw[4] == 0 for draw in draws)

    with pytest.raises(ValueError):
        small_config(ripple_mod_depth_max=1.2).validate()
    with pytest.raises(ValueError):
        small_config(ripple_mod_cycles_max=-1).validate()


def test_zero_carrier_view_is_noise_only() -> None:
    cfg = small_config(n_carriers_min=0, n_carriers_max=0)
    sample = generate_sample(cfg, np.random.default_rng(7), sample_id=0)

    assert sample.carriers == []
    assert sample.intervals_hz.shape == (0, 2)
    assert not sample.mask.any()
    assert np.all(np.isfinite(sample.psd_db))
    assert sample.metadata()["n_carriers"] == 0


def test_signal_psd_is_zero_outside_transponder() -> None:
    cfg = small_config()
    sample = generate_sample(cfg, np.random.default_rng(3), sample_id=0)
    signal_psd = build_signal_psd(sample.freq_hz, sample.carriers, cfg)

    outside = (sample.freq_hz < cfg.transponder_start_hz) | (
        sample.freq_hz > cfg.transponder_end_hz
    )
    assert np.all(signal_psd[outside] == 0.0)
    assert signal_psd.max() > 0.0


def test_generation_is_reproducible() -> None:
    cfg = small_config()
    a = generate_sample(
        cfg, np.random.default_rng(np.random.SeedSequence([42, 7])), sample_id=7
    )
    b = generate_sample(
        cfg, np.random.default_rng(np.random.SeedSequence([42, 7])), sample_id=7
    )
    assert np.array_equal(a.psd_db, b.psd_db)
    assert np.array_equal(a.mask, b.mask)
    assert a.intervals_hz.shape == b.intervals_hz.shape
    assert np.allclose(a.intervals_hz, b.intervals_hz)


def test_generate_dataset_writes_files(tmp_path: Path) -> None:
    cfg = small_config()
    generate_dataset(cfg, n_samples=2, seed=5, output_dir=tmp_path, plot_count=1)

    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "metadata.jsonl").exists()
    assert (tmp_path / "spectra" / "sample_000000.npz").exists()
    assert (tmp_path / "spectra" / "sample_000001.npz").exists()
    assert (tmp_path / "plots" / "sample_000000.png").exists()

    rows = (tmp_path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    meta = json.loads(rows[0])
    assert meta["n_carriers"] == len(meta["carriers"])
    assert len(meta["carriers"]) >= cfg.n_carriers_min
    assert "ripple_mod_depth" in meta
    assert "ripple_mod_cycles" in meta
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["ripple_mod_depth_max"] == cfg.ripple_mod_depth_max
    assert config["ripple_mod_cycles_max"] == cfg.ripple_mod_cycles_max

    with np.load(tmp_path / "spectra" / "sample_000000.npz") as data:
        assert data["psd_db"].shape == (cfg.n_fft,)
        assert data["mask"].shape == (cfg.n_fft,)
        assert data["intervals_hz"].shape[1] == 2
        assert "ripple_mod_depth" in data
        assert "ripple_mod_cycles" in data
        assert "ripple_mod_phase_rad" in data

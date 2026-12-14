from __future__ import annotations

import numpy as np

from simulated_case import (
    build_simulated_acquisition,
    generate_training_like_case,
    match_interval_counts,
    training_like_config,
)


def test_training_like_config_matches_recent_datasets() -> None:
    cfg = training_like_config()
    cfg.validate()
    assert cfg.sample_rate_hz == 80e6
    assert cfg.transponder_bw_hz == 72e6
    assert cfg.n_fft == 8192
    assert (cfg.n_carriers_min, cfg.n_carriers_max) == (0, 50)
    assert cfg.symbol_rate_min_hz == 100e3
    assert cfg.symbol_rate_max_hz == 60e6
    assert cfg.edge_taper_hz == 2e6
    assert cfg.snr_db_min == 1.0
    assert cfg.snr_db_max == 20.0
    assert (cfg.avg_min, cfg.avg_max) == (16, 256)
    assert cfg.ripple_mod_depth_max == 0.6
    assert cfg.ripple_mod_cycles_max == 3


def test_generated_case_is_reproducible() -> None:
    first = generate_training_like_case(4001)
    second = generate_training_like_case(4001)
    other = generate_training_like_case(4002)

    assert first.sample_id == 4001
    assert np.array_equal(first.psd_db, second.psd_db)
    assert np.array_equal(first.freq_hz, second.freq_hz)
    assert not np.array_equal(first.psd_db, other.psd_db)
    assert first.n_avg in {16, 32, 64, 128, 256}
    assert first.config == training_like_config()
    assert np.all(np.isfinite(first.psd_db))


def test_simulated_acquisition_describes_the_case() -> None:
    sample = generate_training_like_case(123)
    acquisition = build_simulated_acquisition(sample, 123)

    assert acquisition.source == "simulation"
    assert acquisition.f0_hz == 0.0
    assert acquisition.sample_rate_hz == 80e6
    assert acquisition.bandwidth_hz == 72e6
    assert acquisition.n_samples is None
    assert acquisition.raw["seed"] == 123
    assert acquisition.raw["n_carriers"] == len(sample.carriers)


def test_match_interval_counts_iou() -> None:
    truth = np.asarray([[0.0, 10.0], [20.0, 30.0], [40.0, 50.0]])
    predicted = np.asarray(
        [
            [0.5, 9.5],  # IoU 0.9 : apparié
            [20.0, 21.0],  # IoU 0.1 : non apparié
            [41.0, 51.0],  # IoU 0.8 : apparié
            [60.0, 70.0],  # aucune vérité terrain
        ]
    )
    matched_truth, matched_pred = match_interval_counts(truth, predicted)
    assert matched_truth == 2
    assert matched_pred == 2

    assert match_interval_counts(truth, np.empty((0, 2))) == (0, 0)
    assert match_interval_counts(np.empty((0, 2)), predicted) == (0, 0)

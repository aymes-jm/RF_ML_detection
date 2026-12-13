from __future__ import annotations

from pathlib import Path

from plot_spectra import plot_individual, plot_overview
from simulate_transponder import SimConfig, generate_dataset


def test_plot_overview_and_individual(tmp_path: Path) -> None:
    cfg = SimConfig(
        n_fft=2048,
        n_carriers_min=10,
        n_carriers_max=12,
        avg_min=16,
        avg_max=16,
    )
    generate_dataset(cfg, n_samples=3, seed=2, output_dir=tmp_path, plot_count=0)

    overview = plot_overview(tmp_path, tmp_path / "plots" / "overview.png", count=2)
    assert overview.exists()
    assert overview.stat().st_size > 0

    written = plot_individual(tmp_path, tmp_path / "plots", limit=2)
    assert len(written) == 2
    for path in written:
        assert path.exists()
        assert path.stat().st_size > 0

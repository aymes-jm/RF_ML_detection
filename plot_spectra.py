#!/usr/bin/env python3
"""Traçage de vues PNG à partir d'un dataset de spectres simulés.

Le script relit un répertoire produit par ``simulate_transponder.py`` et génère :

- une vue d'ensemble ``plots/overview.png`` en grille ;
- éventuellement des PNG individuels ``plots/sample_XXXXXX.png``.

Exemples :
    python plot_spectra.py --dataset-dir simulated_spectra
    python plot_spectra.py --dataset-dir simulated_spectra --individual 5
    python plot_spectra.py --dataset-dir simulated_spectra --all
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Iterable

import numpy as np

from simulate_transponder import Carrier, SimConfig, SpectrumSample, plot_sample


def _load_config(dataset_dir: Path) -> SimConfig:
    config_path = dataset_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration introuvable : {config_path}")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(SimConfig)}
    values = {key: value for key, value in raw.items() if key in allowed}
    if "rolloffs" in values:
        values["rolloffs"] = tuple(values["rolloffs"])
    return SimConfig(**values)


def discover_samples(dataset_dir: Path) -> list[Path]:
    """Retourne les fichiers .npz triés du dataset."""

    spectra_dir = dataset_dir / "spectra"
    if not spectra_dir.is_dir():
        raise FileNotFoundError(f"Dossier de spectres introuvable : {spectra_dir}")
    files = sorted(spectra_dir.glob("sample_*.npz"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier sample_*.npz dans {spectra_dir}")
    return files


def load_sample(path: Path, config: SimConfig) -> SpectrumSample:
    """Reconstruit un ``SpectrumSample`` depuis un fichier .npz."""

    sample_id = int(path.stem.rsplit("_", 1)[-1])
    with np.load(path) as data:
        carriers = [
            Carrier(
                center_hz=float(center),
                symbol_rate_hz=float(rate),
                rolloff=float(rolloff),
                snr_db=float(snr),
                start_hz=float(start),
                end_hz=float(end),
            )
            for center, rate, rolloff, snr, start, end in zip(
                data["carrier_center_hz"],
                data["carrier_symbol_rate_hz"],
                data["carrier_rolloff"],
                data["carrier_snr_db"],
                data["carrier_start_hz"],
                data["carrier_end_hz"],
                strict=True,
            )
        ]
        return SpectrumSample(
            sample_id=sample_id,
            freq_hz=data["freq_hz"],
            psd_db=data["psd_db"],
            mask=data["mask"],
            carriers=carriers,
            n_avg=int(data["n_avg"]),
            ripple_pp_db=float(data["ripple_pp_db"]),
            ripple_cycles=int(data["ripple_cycles"]),
            ripple_phase_rad=float(data["ripple_phase_rad"]),
            config=config,
            ripple_mod_depth=(
                float(data["ripple_mod_depth"])
                if "ripple_mod_depth" in data
                else 0.0
            ),
            ripple_mod_cycles=(
                int(data["ripple_mod_cycles"])
                if "ripple_mod_cycles" in data
                else 0
            ),
            ripple_mod_phase_rad=(
                float(data["ripple_mod_phase_rad"])
                if "ripple_mod_phase_rad" in data
                else 0.0
            ),
        )


def _plot_on_axis(ax: object, sample: SpectrumSample, show_xlabel: bool) -> None:
    freq_mhz = sample.freq_hz.astype(np.float64) / 1e6
    ax.plot(freq_mhz, sample.psd_db, color="#1f77b4", linewidth=0.55)
    for carrier in sample.carriers:
        ax.axvspan(
            carrier.start_hz / 1e6,
            carrier.end_hz / 1e6,
            color="#ff7f0e",
            alpha=0.20,
            linewidth=0,
        )
    ax.axvline(
        sample.config.transponder_start_hz / 1e6,
        color="black",
        linestyle="--",
        linewidth=0.7,
    )
    ax.axvline(
        sample.config.transponder_end_hz / 1e6,
        color="black",
        linestyle="--",
        linewidth=0.7,
    )
    ax.set_xlim(
        -sample.config.sample_rate_hz / 2e6,
        sample.config.sample_rate_hz / 2e6,
    )
    y_floor = float(np.percentile(sample.psd_db, 0.5))
    y_ceil = float(np.max(sample.psd_db))
    ax.set_ylim(y_floor - 2.0, y_ceil + 2.0)
    ax.grid(True, alpha=0.2)
    ax.set_title(
        f"Vue {sample.sample_id} - {len(sample.carriers)} porteuses - "
        f"moy. {sample.n_avg} - ond. {sample.ripple_pp_db:.1f} dB",
        fontsize=9,
    )
    ax.set_ylabel("PSD (dB)", fontsize=8)
    if show_xlabel:
        ax.set_xlabel("Fréquence (MHz)", fontsize=8)


def plot_overview(
    dataset_dir: Path,
    output_path: Path,
    count: int = 12,
    sample_ids: Iterable[int] | None = None,
) -> Path:
    """Génère une grille PNG de plusieurs spectres du dataset."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = discover_samples(dataset_dir)
    config = _load_config(dataset_dir)

    if sample_ids is None:
        if count <= 0:
            raise ValueError("count doit être > 0.")
        indices = np.linspace(0, len(files) - 1, min(count, len(files)), dtype=int)
        indices = sorted(set(int(index) for index in indices))
        selected_files = [files[index] for index in indices]
    else:
        selected_files = [
            dataset_dir / "spectra" / f"sample_{sample_id:06d}.npz"
            for sample_id in sample_ids
        ]
        missing = [path for path in selected_files if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Fichiers introuvables : {missing}")

    samples = [load_sample(path, config) for path in selected_files]
    n_panels = len(samples)
    n_cols = min(3, n_panels)
    n_rows = int(math.ceil(n_panels / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(18.0, 2.9 * n_rows),
        squeeze=False,
    )
    flat_axes = axes.ravel()
    last_row_start = (n_rows - 1) * n_cols
    for index, (ax, sample) in enumerate(zip(flat_axes, samples, strict=False)):
        _plot_on_axis(ax, sample, show_xlabel=index >= last_row_start)
    for ax in flat_axes[n_panels:]:
        ax.axis("off")

    fig.suptitle(
        f"Aperçu de {n_panels} vues simulées - transpondeur 72 MHz - "
        f"PSD moyennée",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def plot_individual(
    dataset_dir: Path,
    output_dir: Path,
    limit: int | None = None,
) -> list[Path]:
    """Génère un PNG par vue, éventuellement limité aux ``limit`` premières."""

    files = discover_samples(dataset_dir)
    if limit is not None:
        files = files[: max(0, limit)]
    config = _load_config(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for path in files:
        sample = load_sample(path, config)
        output_path = output_dir / f"sample_{sample.sample_id:06d}.png"
        plot_sample(sample, output_path)
        written.append(output_path)
    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Génère une vue PNG d'ensemble et/ou des PNG individuels à partir "
            "d'un dataset de spectres simulés."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("simulated_spectra"),
        help="Répertoire contenant config.json et spectra/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Répertoire de sortie (défaut : <dataset>/plots).",
    )
    parser.add_argument(
        "--overview-count",
        type=int,
        default=12,
        help="Nombre de vues dans la grille overview.png (0 pour désactiver).",
    )
    parser.add_argument(
        "--individual",
        type=int,
        default=0,
        help="Nombre de PNG individuels à générer (0 pour aucun).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Génère un PNG individuel pour toutes les vues.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    dataset_dir = args.dataset_dir
    output_dir = args.output_dir or (dataset_dir / "plots")

    if args.overview_count > 0:
        overview_path = plot_overview(
            dataset_dir,
            output_dir / "overview.png",
            count=args.overview_count,
        )
        print(f"Vue d'ensemble écrite : {overview_path}")

    if args.all:
        written = plot_individual(dataset_dir, output_dir, limit=None)
        print(f"{len(written)} PNG individuels écrits dans {output_dir}")
    elif args.individual > 0:
        written = plot_individual(dataset_dir, output_dir, limit=args.individual)
        print(f"{len(written)} PNG individuels écrits dans {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

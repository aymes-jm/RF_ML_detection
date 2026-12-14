#!/usr/bin/env python3
"""Cas simulé à la demande, homogène avec les jeux d'entraînement.

La GUI de détection utilise ce module pour créer un spectre de transpondeur
semblable aux vues qui ont servi à entraîner le U-Net et l'estimateur de
plancher :

- transpondeur de 72 MHz, bande de base complexe à 80 Msps, 8 192 bins ;
- 0 à 50 porteuses, de 100 kbaud à 60 Mbaud, SRRC de rolloff 0,05 à 0,40 ;
- SNR de 1 à 20 dB, moyennage de 16 à 256 périodogrammes ;
- ondulation de canal jusqu'à 5 dB, dont l'amplitude peut être modulée par
  une vobulation lente secondaire (0 à 3 cycles, profondeur jusqu'à 0,6), et
  bords lissés sur 2 MHz.

Le spectre produit est directement exploitable par la chaîne de détection,
sans passer par un fichier IQ ou un ``acquisition.json``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from acquisition_io import Acquisition
from simulate_transponder import (
    SimConfig,
    SpectrumSample,
    generate_sample,
)


def training_like_config() -> SimConfig:
    """Configuration des jeux d'entraînement récents.

    Les jeux ``simulated_wide_smooth*`` utilisent 0 à 50 porteuses, des débits
    jusqu'à 60 Mbaud et une transition de bord de 2 MHz. Les autres
    paramètres (SNR, moyennage, ondulation, occupation) sont les valeurs par
    défaut de :class:`SimConfig`.
    """

    return SimConfig(
        n_carriers_min=0,
        n_carriers_max=50,
        symbol_rate_min_hz=100e3,
        symbol_rate_max_hz=60e6,
        edge_taper_hz=2e6,
    )


def generate_training_like_case(seed: int) -> SpectrumSample:
    """Génère une vue de spectre à partir d'une graine reproductible."""

    if seed < 0:
        raise ValueError("La graine doit être >= 0.")
    config = training_like_config()
    return generate_sample(
        config,
        np.random.default_rng(seed),
        sample_id=seed % 100_000,
    )


def build_simulated_acquisition(
    sample: SpectrumSample,
    seed: int,
) -> Acquisition:
    """Construit un descripteur en mémoire pour un cas simulé.

    Le chemin du descripteur est fictif tant que la vue n'est pas enregistrée
    en ``.npz`` ; ``save_sample`` puis un ``replace`` mettent ensuite à jour
    la référence utilisée dans ``carriers.json``.
    """

    descriptor = Path(f"simulation_graine_{seed}.npz")
    return Acquisition(
        descriptor_path=descriptor,
        signal_path=descriptor,
        f0_hz=0.0,
        sample_rate_hz=sample.config.sample_rate_hz,
        bandwidth_hz=sample.config.transponder_bw_hz,
        format="simulation",
        scale=1.0,
        full_scale=1.0,
        n_samples=None,
        source="simulation",
        raw={
            "descriptor": "simulation",
            "seed": int(seed),
            "n_carriers": len(sample.carriers),
            "n_avg": int(sample.n_avg),
        },
    )


def match_interval_counts(
    truth_hz: np.ndarray,
    predicted_hz: np.ndarray,
    min_iou: float = 0.5,
) -> tuple[int, int]:
    """Compte les intervalles appariés entre vérité terrain et détections.

    Deux intervalles sont appariés lorsque leur intersection sur union atteint
    ``min_iou``. Retourne ``(vérités retrouvées, détections correctes)``.
    """

    truth = np.asarray(truth_hz, dtype=np.float64).reshape(-1, 2)
    predicted = np.asarray(predicted_hz, dtype=np.float64).reshape(-1, 2)
    if truth.size == 0 or predicted.size == 0:
        return 0, 0

    starts = np.maximum(truth[:, None, 0], predicted[None, :, 0])
    ends = np.minimum(truth[:, None, 1], predicted[None, :, 1])
    intersection = np.clip(ends - starts, 0.0, None)
    truth_width = truth[:, 1] - truth[:, 0]
    predicted_width = predicted[:, 1] - predicted[:, 0]
    union = truth_width[:, None] + predicted_width[None, :] - intersection
    iou = intersection / np.maximum(union, 1e-12)
    matched = iou >= min_iou
    return (
        int(np.count_nonzero(np.any(matched, axis=1))),
        int(np.count_nonzero(np.any(matched, axis=0))),
    )

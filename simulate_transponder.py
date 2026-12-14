#!/usr/bin/env python3
"""Simulation de spectres moyens de transpondeur satellite.

Le script génère des vues 1D de densité spectrale de puissance (PSD) moyenne
d'un transpondeur de 72 MHz, échantillonné en bande de base complexe à 80 Msps.
Chaque vue contient entre 10 et 50 porteuses à support fréquentiel disjoint,
avec une mise en forme SRRC et un canal transpondeur ondulé.

Sortie principale :
    - un fichier .npz par vue (fréquence, PSD en dB, masque, intervalles) ;
    - un fichier metadata.jsonl décrivant chaque porteuse (vérité terrain) ;
    - éventuellement des figures de contrôle.

Exemple :
    python simulate_transponder.py --n-samples 100 --output-dir data/simulated --plots 3
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROLLOFFS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 9))
_EPS = 1e-12


@dataclass(frozen=True)
class SimConfig:
    """Paramètres de simulation.

    Les fréquences sont exprimées en Hz. Le transpondeur est centré en 0 Hz :
    son support est [-transponder_bw_hz/2, +transponder_bw_hz/2].
    """

    sample_rate_hz: float = 80e6
    transponder_bw_hz: float = 72e6
    n_fft: int = 8192

    n_carriers_min: int = 10
    n_carriers_max: int = 50

    # Plage nominale demandée, de 100 kbaud à 40 Mbaud. Le placement contraint
    # ensuite les largeurs au budget fréquentiel disponible dans le transpondeur.
    symbol_rate_min_hz: float = 100e3
    symbol_rate_max_hz: float = 40e6
    snr_db_min: float = 1.0
    snr_db_max: float = 20.0

    avg_min: int = 16
    avg_max: int = 256

    ripple_db_max: float = 5.0
    ripple_cycles_max: int = 5
    # Modulation lente de l'amplitude de l'ondulation : la profondeur est une
    # fraction de l'amplitude nominale (0 = amplitude constante, 1 = amplitude
    # modulée entre 0 et 2 fois la valeur nominale).
    ripple_mod_depth_max: float = 0.6
    ripple_mod_cycles_max: int = 3

    # Taux d'occupation du transpondeur par les supports SRRC, hors gaps.
    occupancy_min: float = 0.55
    occupancy_max: float = 0.92

    # Marge maximale (fraction de la BW) entre bord du transpondeur et zone utile.
    edge_margin_fraction: float = 0.01

    # Largeur de la transition douce de l'ondulation de canal aux bords du
    # transpondeur. Sans elle, le gain saute brutalement de la valeur
    # d'ondulation à 1 en entrant dans la bande.
    edge_taper_hz: float = 2.0e6

    # Espacement minimal entre deux supports, en bins FFT. Cela garantit que
    # deux porteuses accolées restent séparables dans le masque binaire.
    min_gap_bins: float = 2.0

    # PSD du bruit ramenée à 1.0 (unités arbitraires).
    noise_psd: float = 1.0

    rolloffs: tuple[float, ...] = ROLLOFFS

    @property
    def bin_hz(self) -> float:
        return self.sample_rate_hz / self.n_fft

    @property
    def transponder_start_hz(self) -> float:
        return -0.5 * self.transponder_bw_hz

    @property
    def transponder_end_hz(self) -> float:
        return 0.5 * self.transponder_bw_hz

    def validate(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz doit être > 0")
        if self.transponder_bw_hz <= 0:
            raise ValueError("transponder_bw_hz doit être > 0")
        if self.transponder_bw_hz > self.sample_rate_hz + _EPS:
            raise ValueError("La BW du transpondeur ne peut pas dépasser Fe.")
        if self.n_fft < 256 or self.n_fft & (self.n_fft - 1):
            raise ValueError("n_fft doit être une puissance de 2 >= 256.")
        if not (0 <= self.n_carriers_min <= self.n_carriers_max):
            raise ValueError("Plage du nombre de porteuses invalide.")
        if not (0 < self.symbol_rate_min_hz < self.symbol_rate_max_hz):
            raise ValueError("Plage de rythme symbole invalide.")
        if not (0 <= self.snr_db_min < self.snr_db_max):
            raise ValueError("Plage de SNR invalide.")
        if not (_is_power_of_two(self.avg_min) and _is_power_of_two(self.avg_max)):
            raise ValueError("avg_min et avg_max doivent être des puissances de 2.")
        if self.avg_min > self.avg_max:
            raise ValueError("avg_min doit être <= avg_max.")
        if not (0 <= self.ripple_db_max <= 20):
            raise ValueError("ripple_db_max doit être dans [0, 20] dB.")
        if not (0 <= self.ripple_cycles_max <= 50):
            raise ValueError("ripple_cycles_max doit être dans [0, 50].")
        if not (0.0 <= self.ripple_mod_depth_max <= 1.0):
            raise ValueError(
                "ripple_mod_depth_max doit être dans [0, 1]."
            )
        if not (0 <= self.ripple_mod_cycles_max <= 50):
            raise ValueError("ripple_mod_cycles_max doit être dans [0, 50].")
        if not (0 <= self.occupancy_min < self.occupancy_max < 1):
            raise ValueError("La plage d'occupation doit être dans [0, 1[.")
        if not (0 <= self.edge_margin_fraction < 0.2):
            raise ValueError("edge_margin_fraction doit être dans [0, 0.2[.")
        if not (0 <= self.edge_taper_hz <= 0.5 * self.transponder_bw_hz):
            raise ValueError(
                "edge_taper_hz doit être dans [0, BW/2]."
            )
        if self.min_gap_bins < 0:
            raise ValueError("min_gap_bins doit être >= 0.")
        if self.noise_psd <= 0:
            raise ValueError("noise_psd doit être > 0.")
        if not self.rolloffs:
            raise ValueError("La liste des rolloffs est vide.")
        if any((beta <= 0 or beta > 1) for beta in self.rolloffs):
            raise ValueError("Chaque rolloff doit être dans ]0, 1].")


@dataclass(frozen=True)
class Carrier:
    """Porteuse simulée et son intervalle fréquentiel de support SRRC."""

    center_hz: float
    symbol_rate_hz: float
    rolloff: float
    snr_db: float
    start_hz: float
    end_hz: float

    @property
    def occupied_bw_hz(self) -> float:
        return self.end_hz - self.start_hz

    @property
    def snr_linear(self) -> float:
        return 10.0 ** (self.snr_db / 10.0)

    def as_dict(self) -> dict[str, float]:
        return {
            "center_hz": float(self.center_hz),
            "start_hz": float(self.start_hz),
            "end_hz": float(self.end_hz),
            "occupied_bw_hz": float(self.occupied_bw_hz),
            "symbol_rate_hz": float(self.symbol_rate_hz),
            "symbol_rate_baud": float(self.symbol_rate_hz),
            "rolloff": float(self.rolloff),
            "snr_db": float(self.snr_db),
        }


@dataclass
class SpectrumSample:
    """Une vue de spectre moyenné avec sa vérité terrain."""

    sample_id: int
    freq_hz: np.ndarray
    psd_db: np.ndarray
    mask: np.ndarray
    carriers: list[Carrier]
    n_avg: int
    ripple_pp_db: float
    ripple_cycles: int
    ripple_phase_rad: float
    config: SimConfig
    ripple_mod_depth: float = 0.0
    ripple_mod_cycles: int = 0
    ripple_mod_phase_rad: float = 0.0

    @property
    def intervals_hz(self) -> np.ndarray:
        return np.asarray(
            [[c.start_hz, c.end_hz] for c in self.carriers], dtype=np.float64
        ).reshape(-1, 2)

    def metadata(self, file: str | None = None) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "sample_id": int(self.sample_id),
            "n_carriers": len(self.carriers),
            "n_avg": int(self.n_avg),
            "ripple_pp_db": float(self.ripple_pp_db),
            "ripple_cycles": int(self.ripple_cycles),
            "ripple_phase_rad": float(self.ripple_phase_rad),
            "ripple_mod_depth": float(self.ripple_mod_depth),
            "ripple_mod_cycles": int(self.ripple_mod_cycles),
            "ripple_mod_phase_rad": float(self.ripple_mod_phase_rad),
            "transponder_start_hz": float(self.config.transponder_start_hz),
            "transponder_end_hz": float(self.config.transponder_end_hz),
            "freq_min_hz": float(self.freq_hz[0]),
            "freq_max_hz": float(self.freq_hz[-1]),
            "carriers": [c.as_dict() for c in self.carriers],
        }
        if file is not None:
            meta["file"] = file
        return meta


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def srrc_power_shape(
    freq_offset_hz: np.ndarray,
    symbol_rate_hz: float,
    rolloff: float,
) -> np.ndarray:
    """Gabarit de puissance |H(f)|^2 d'un filtre SRRC.

    Le retour est normalisé à 1 dans la partie plate et vaut 0 hors du support
    de largeur (1 + rolloff) * Rs. L'intégrale de la forme n'est pas normalisée.
    """

    if symbol_rate_hz <= 0:
        raise ValueError("symbol_rate_hz doit être > 0")
    if not (0 <= rolloff <= 1):
        raise ValueError("rolloff doit être dans [0, 1].")

    f = np.abs(np.asarray(freq_offset_hz, dtype=np.float64))
    half_bw = 0.5 * (1.0 + rolloff) * symbol_rate_hz
    shape = np.zeros_like(f)

    inside = f <= half_bw + _EPS
    if rolloff <= _EPS:
        shape[inside] = 1.0
        return shape

    flat_edge = 0.5 * (1.0 - rolloff) * symbol_rate_hz
    flat = f <= flat_edge + _EPS
    transition = inside & ~flat
    shape[flat] = 1.0
    x = (f[transition] - flat_edge) / (rolloff * symbol_rate_hz)
    x = np.clip(x, 0.0, 1.0)
    shape[transition] = 0.5 * (1.0 + np.cos(np.pi * x))
    return shape


def _scale_to_total(
    values: np.ndarray,
    target: float,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Met à l'échelle un vecteur pour atteindre ``target`` avec bornes.

    Les éléments déjà bloqués à une borne sont exclus de l'échelle, comme dans
    un remplissage d'eau. Utilisé pour ajuster les largeurs de support au
    budget fréquentiel du transpondeur.
    """

    values = np.asarray(values, dtype=np.float64).copy()
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    if target < lower.sum() - _EPS:
        raise ValueError("Budget fréquentiel insuffisant pour les largeurs minimales.")
    if target > upper.sum() + _EPS:
        raise ValueError("Budget fréquentiel supérieur aux largeurs maximales.")

    for _ in range(200):
        total = values.sum()
        if abs(total - target) <= 1e-9 * max(1.0, target):
            break

        at_lower = values <= lower + 1e-9 * np.maximum(1.0, lower)
        at_upper = values >= upper - 1e-9 * np.maximum(1.0, upper)
        free = ~(at_lower | at_upper)
        if not np.any(free):
            break

        fixed_total = values[~free].sum()
        free_total = values[free].sum()
        if free_total <= 0:
            break

        proposed = values[free] * ((target - fixed_total) / free_total)
        new_values = values.copy()
        new_values[free] = np.clip(proposed, lower[free], upper[free])
        if np.allclose(new_values, values, rtol=1e-12, atol=1e-9):
            values = new_values
            break
        values = new_values

    return values


def _sample_carrier_layout(rng: np.random.Generator, cfg: SimConfig) -> list[Carrier]:
    """Tire un lot de porteuses disjointes et les place dans le transpondeur."""

    n_carriers = int(rng.integers(cfg.n_carriers_min, cfg.n_carriers_max + 1))
    if n_carriers == 0:
        return []
    betas = rng.choice(np.asarray(cfg.rolloffs, dtype=np.float64), size=n_carriers)

    # Marge aléatoire aux bords du transpondeur.
    margin_left = rng.uniform(0.0, cfg.edge_margin_fraction * cfg.transponder_bw_hz)
    margin_right = rng.uniform(0.0, cfg.edge_margin_fraction * cfg.transponder_bw_hz)
    usable_start = cfg.transponder_start_hz + margin_left
    usable_end = cfg.transponder_end_hz - margin_right
    usable_bw = usable_end - usable_start

    occupancy = rng.uniform(cfg.occupancy_min, cfg.occupancy_max)
    target_occupied = occupancy * usable_bw

    # Tirage initial log-uniforme sur les rythmes symboles. Le maximum de tirage
    # dépend du budget, sinon la normalisation écraserait presque tout au plancher.
    mean_beta = float(np.mean(betas))
    typical_rate = target_occupied / (n_carriers * (1.0 + mean_beta))
    draw_max = min(
        cfg.symbol_rate_max_hz,
        max(10.0 * typical_rate, 10.0 * cfg.symbol_rate_min_hz),
    )
    draw_max = max(draw_max, 1.01 * cfg.symbol_rate_min_hz)

    initial_rates = np.exp(
        rng.uniform(
            math.log(cfg.symbol_rate_min_hz),
            math.log(draw_max),
            size=n_carriers,
        )
    )
    widths = initial_rates * (1.0 + betas)

    lower = cfg.symbol_rate_min_hz * (1.0 + betas)
    upper = cfg.symbol_rate_max_hz * (1.0 + betas)
    # Avec très peu de porteuses, l'occupation tirée peut dépasser la largeur
    # maximale atteignable : on la plafonne au budget réel.
    target_occupied = min(target_occupied, float(upper.sum()))
    widths = _scale_to_total(widths, target_occupied, lower, upper)

    # Mélange l'ordre des largeurs pour ne pas corréler taille et position.
    order = rng.permutation(n_carriers)
    widths = widths[order]
    betas = betas[order]

    gap_total = usable_bw - float(widths.sum())
    if gap_total < 0 and abs(gap_total) < 1e-6:
        gap_total = 0.0

    # Espacement minimal demandé. Si la résolution FFT est trop grossière pour
    # garantir 2 bins avec 50 porteuses, on dégrade proprement l'espacement au
    # lieu de faire échouer la génération.
    if n_carriers > 1:
        requested_min_gap_hz = cfg.min_gap_bins * cfg.bin_hz
        min_gap_hz = min(requested_min_gap_hz, gap_total / (n_carriers - 1))
        min_gap_hz = max(0.0, min_gap_hz)
        min_internal_gap = (n_carriers - 1) * min_gap_hz
    else:
        min_gap_hz = 0.0
        min_internal_gap = 0.0

    if gap_total < min_internal_gap - 1e-6:
        raise ValueError("Pas assez de bande pour placer les porteuses.")

    # Les gaps de bord restent petits ; le reste est réparti entre porteuses.
    max_edge_budget = min(
        0.01 * cfg.transponder_bw_hz,
        0.5 * max(0.0, gap_total - min_internal_gap),
    )
    edge_budget = rng.uniform(0.0, max_edge_budget)
    left_gap = edge_budget * rng.uniform(0.0, 1.0)
    right_gap = edge_budget - left_gap
    internal_total = gap_total - edge_budget
    extra = internal_total - min_internal_gap

    if n_carriers > 1:
        weights = rng.dirichlet(np.full(n_carriers - 1, 0.25))
        gaps = min_gap_hz + extra * weights

        # Force une partie des gaps à l'espacement minimal : les porteuses
        # peuvent ainsi être réellement presque accolées.
        force_min = rng.random(n_carriers - 1) < 0.30
        if np.any(force_min):
            freed = float(np.sum(gaps[force_min] - min_gap_hz))
            gaps[force_min] = min_gap_hz
            keep = ~force_min
            if np.any(keep) and freed > 0:
                gaps[keep] += freed * rng.dirichlet(np.ones(int(np.sum(keep))))
    else:
        gaps = np.empty(0, dtype=np.float64)
        # Pour une porteuse unique, le budget de bord peut absorber tout le gap.
        left_gap = gap_total * rng.uniform(0.0, 1.0)
        right_gap = gap_total - left_gap

    starts = np.empty(n_carriers, dtype=np.float64)
    ends = np.empty(n_carriers, dtype=np.float64)
    cursor = usable_start + left_gap
    for idx, width in enumerate(widths):
        starts[idx] = cursor
        ends[idx] = cursor + width
        if idx < n_carriers - 1:
            cursor = ends[idx] + gaps[idx]

    # Contrôle géométrique : supports non chevauchants, dans le transpondeur.
    if np.any(starts[1:] < ends[:-1] - 1e-6):
        raise RuntimeError("Chevauchement de porteuses détecté.")
    if starts[0] < cfg.transponder_start_hz - 1e-3:
        raise RuntimeError("Porteuse hors bande (bord bas).")
    if ends[-1] > cfg.transponder_end_hz + 1e-3:
        raise RuntimeError("Porteuse hors bande (bord haut).")

    snrs_db = rng.uniform(cfg.snr_db_min, cfg.snr_db_max, size=n_carriers)
    rates = widths / (1.0 + betas)

    carriers: list[Carrier] = []
    for idx in range(n_carriers):
        carriers.append(
            Carrier(
                center_hz=0.5 * (starts[idx] + ends[idx]),
                symbol_rate_hz=float(rates[idx]),
                rolloff=float(betas[idx]),
                snr_db=float(snrs_db[idx]),
                start_hz=float(starts[idx]),
                end_hz=float(ends[idx]),
            )
        )
    return carriers


def build_signal_psd(
    freq_hz: np.ndarray,
    carriers: list[Carrier],
    cfg: SimConfig,
) -> np.ndarray:
    """Construit la PSD attendue des porteuses (avant bruit et canal).

    Pour chaque porteuse, la PSD est normalisée pour que sa puissance totale
    intégrée soit SNR_lin * N0 * BW_occupée. Autrement dit, le SNR fourni est
    un SNR intégré sur le support occupé, avant bruit additif.
    """

    psd = np.zeros_like(freq_hz, dtype=np.float64)
    for carrier in carriers:
        shape = srrc_power_shape(
            freq_hz - carrier.center_hz,
            carrier.symbol_rate_hz,
            carrier.rolloff,
        )
        support = (freq_hz >= carrier.start_hz) & (freq_hz < carrier.end_hz)
        if not np.any(support):
            continue
        mean_shape = float(np.mean(shape[support]))
        if mean_shape <= 0:
            continue
        psd[support] += (
            carrier.snr_linear * cfg.noise_psd * shape[support] / mean_shape
        )
    return psd


def _sample_ripple(
    rng: np.random.Generator, cfg: SimConfig
) -> tuple[float, int, float, float, int, float]:
    """Tire une ondulation sinusoïdale modulée en amplitude.

    L'ondulation primaire est décrite par son amplitude crête-à-crête, son
    nombre de cycles et sa phase. Une vobulation lente secondaire peut moduler
    cette amplitude selon ``1 + profondeur * cos(2π * cycles_mod * u + phase)``.
    """

    cycles = int(rng.integers(0, cfg.ripple_cycles_max + 1))
    if cycles == 0:
        return 0.0, 0, 0.0, 0.0, 0, 0.0
    ripple_pp_db = float(rng.uniform(0.0, cfg.ripple_db_max))
    phase_rad = float(rng.uniform(0.0, 2.0 * math.pi))
    mod_cycles = int(rng.integers(0, cfg.ripple_mod_cycles_max + 1))
    if mod_cycles == 0 or cfg.ripple_mod_depth_max <= 0.0:
        return ripple_pp_db, cycles, phase_rad, 0.0, 0, 0.0
    mod_depth = float(rng.uniform(0.0, cfg.ripple_mod_depth_max))
    mod_phase_rad = float(rng.uniform(0.0, 2.0 * math.pi))
    return ripple_pp_db, cycles, phase_rad, mod_depth, mod_cycles, mod_phase_rad


def _channel_gain_linear(
    freq_hz: np.ndarray,
    cfg: SimConfig,
    ripple_pp_db: float,
    ripple_cycles: int,
    ripple_phase_rad: float,
    ripple_mod_depth: float = 0.0,
    ripple_mod_cycles: int = 0,
    ripple_mod_phase_rad: float = 0.0,
) -> np.ndarray:
    gain = np.ones_like(freq_hz, dtype=np.float64)
    if ripple_cycles <= 0 or ripple_pp_db <= 0:
        return gain

    inside = (freq_hz >= cfg.transponder_start_hz) & (
        freq_hz <= cfg.transponder_end_hz
    )
    u = (freq_hz[inside] - cfg.transponder_start_hz) / cfg.transponder_bw_hz
    amplitude = np.ones_like(u)
    if ripple_mod_cycles > 0 and ripple_mod_depth > 0:
        amplitude = 1.0 + ripple_mod_depth * np.cos(
            2.0 * math.pi * ripple_mod_cycles * u + ripple_mod_phase_rad
        )
        # Une profondeur <= 1 garantit une amplitude positive ; le clip protège
        # aussi les appels directs avec une valeur plus élevée.
        amplitude = np.maximum(amplitude, 0.0)
    gain_db = 0.5 * ripple_pp_db * amplitude * np.cos(
        2.0 * math.pi * ripple_cycles * u + ripple_phase_rad
    )
    if cfg.edge_taper_hz > 0:
        # Transition douce vers 0 dB aux deux bords : le gain vaut exactement
        # 1 en entrant dans la bande, puis rejoint l'ondulation sur
        # ``edge_taper_hz``.
        distance = np.minimum(
            freq_hz[inside] - cfg.transponder_start_hz,
            cfg.transponder_end_hz - freq_hz[inside],
        )
        t = np.clip(distance / cfg.edge_taper_hz, 0.0, 1.0)
        gain_db *= 0.5 - 0.5 * np.cos(math.pi * t)
    gain[inside] = 10.0 ** (gain_db / 10.0)
    return gain


def _average_periodograms(
    rng: np.random.Generator,
    signal_psd: np.ndarray,
    noise_psd: float,
    n_avg: int,
) -> np.ndarray:
    """Moyenne ``n_avg`` périodogrammes complexes bruités.

    Le bruit complexe a une PSD moyenne de ``noise_psd`` par bin. La phase du
    signal est randomisée à chaque période pour représenter une modulation de
    données ; les termes croisés signal/bruit s'annulent alors en moyenne.
    """

    amplitude = np.sqrt(np.maximum(signal_psd, 0.0))
    noise_sigma = math.sqrt(0.5 * noise_psd)
    acc = np.zeros_like(signal_psd, dtype=np.float64)
    n_bins = signal_psd.size

    for _ in range(n_avg):
        noise = noise_sigma * (
            rng.standard_normal(n_bins) + 1j * rng.standard_normal(n_bins)
        )
        phase = rng.uniform(0.0, 2.0 * math.pi, size=n_bins)
        field = amplitude * np.exp(1j * phase) + noise
        acc += field.real * field.real + field.imag * field.imag

    return acc / float(n_avg)


def generate_sample(
    cfg: SimConfig,
    rng: np.random.Generator,
    sample_id: int = 0,
) -> SpectrumSample:
    """Génère une vue de spectre moyenné et sa vérité terrain."""

    cfg.validate()
    freq_hz = np.fft.fftshift(
        np.fft.fftfreq(cfg.n_fft, d=1.0 / cfg.sample_rate_hz)
    )
    carriers = _sample_carrier_layout(rng, cfg)

    signal_psd = build_signal_psd(freq_hz, carriers, cfg)
    (
        ripple_pp_db,
        ripple_cycles,
        ripple_phase_rad,
        ripple_mod_depth,
        ripple_mod_cycles,
        ripple_mod_phase_rad,
    ) = _sample_ripple(rng, cfg)
    channel_gain = _channel_gain_linear(
        freq_hz,
        cfg,
        ripple_pp_db,
        ripple_cycles,
        ripple_phase_rad,
        ripple_mod_depth,
        ripple_mod_cycles,
        ripple_mod_phase_rad,
    )

    avg_exp_min = int(round(math.log2(cfg.avg_min)))
    avg_exp_max = int(round(math.log2(cfg.avg_max)))
    n_avg = int(2 ** rng.integers(avg_exp_min, avg_exp_max + 1))

    psd_linear = _average_periodograms(rng, signal_psd, cfg.noise_psd, n_avg)
    psd_linear *= channel_gain
    psd_db = 10.0 * np.log10(np.maximum(psd_linear, 1e-20))

    mask = np.zeros(cfg.n_fft, dtype=np.uint8)
    for carrier in carriers:
        mask[(freq_hz >= carrier.start_hz) & (freq_hz < carrier.end_hz)] = 1

    return SpectrumSample(
        sample_id=sample_id,
        freq_hz=freq_hz.astype(np.float32),
        psd_db=psd_db.astype(np.float32),
        mask=mask,
        carriers=carriers,
        n_avg=n_avg,
        ripple_pp_db=ripple_pp_db,
        ripple_cycles=ripple_cycles,
        ripple_phase_rad=ripple_phase_rad,
        config=cfg,
        ripple_mod_depth=ripple_mod_depth,
        ripple_mod_cycles=ripple_mod_cycles,
        ripple_mod_phase_rad=ripple_mod_phase_rad,
    )


def save_sample(sample: SpectrumSample, path: Path) -> None:
    """Sauvegarde une vue et ses annotations dans un fichier .npz."""

    intervals = sample.intervals_hz
    np.savez_compressed(
        path,
        freq_hz=sample.freq_hz,
        psd_db=sample.psd_db,
        psd_linear=np.power(
            10.0, sample.psd_db.astype(np.float32) / 10.0
        ).astype(np.float32),
        mask=sample.mask,
        intervals_hz=intervals,
        carrier_center_hz=np.asarray([c.center_hz for c in sample.carriers]),
        carrier_start_hz=np.asarray([c.start_hz for c in sample.carriers]),
        carrier_end_hz=np.asarray([c.end_hz for c in sample.carriers]),
        carrier_symbol_rate_hz=np.asarray(
            [c.symbol_rate_hz for c in sample.carriers]
        ),
        carrier_rolloff=np.asarray([c.rolloff for c in sample.carriers]),
        carrier_snr_db=np.asarray([c.snr_db for c in sample.carriers]),
        n_avg=np.int32(sample.n_avg),
        ripple_pp_db=np.float64(sample.ripple_pp_db),
        ripple_cycles=np.int32(sample.ripple_cycles),
        ripple_phase_rad=np.float64(sample.ripple_phase_rad),
        ripple_mod_depth=np.float64(sample.ripple_mod_depth),
        ripple_mod_cycles=np.int32(sample.ripple_mod_cycles),
        ripple_mod_phase_rad=np.float64(sample.ripple_mod_phase_rad),
        transponder_start_hz=np.float64(sample.config.transponder_start_hz),
        transponder_end_hz=np.float64(sample.config.transponder_end_hz),
    )


def plot_sample(sample: SpectrumSample, path: Path) -> None:
    """Trace la PSD et les intervalles de vérité terrain."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    freq_mhz = sample.freq_hz.astype(np.float64) / 1e6
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.plot(freq_mhz, sample.psd_db, color="#1f77b4", linewidth=0.7)
    for carrier in sample.carriers:
        ax.axvspan(
            carrier.start_hz / 1e6,
            carrier.end_hz / 1e6,
            color="#ff7f0e",
            alpha=0.18,
            linewidth=0,
        )
        ax.axvline(
            carrier.center_hz / 1e6,
            color="#d62728",
            alpha=0.55,
            linewidth=0.45,
        )
    ax.axvline(
        sample.config.transponder_start_hz / 1e6,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )
    ax.axvline(
        sample.config.transponder_end_hz / 1e6,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )
    ax.set_xlim(-sample.config.sample_rate_hz / 2e6, sample.config.sample_rate_hz / 2e6)
    y_floor = float(np.percentile(sample.psd_db, 0.5))
    y_ceil = float(np.max(sample.psd_db))
    ax.set_ylim(y_floor - 2.0, y_ceil + 2.0)
    ax.set_xlabel("Fréquence (MHz, bande de base complexe)")
    ax.set_ylabel("PSD moyennée (dB)")
    ax.set_title(
        f"Vue {sample.sample_id} - {len(sample.carriers)} porteuses - "
        f"moyennage {sample.n_avg} - ondulation {sample.ripple_pp_db:.2f} dB "
        f"({sample.ripple_cycles} cycles)"
        + (
            f" - modulation {sample.ripple_mod_depth:.2f} "
            f"({sample.ripple_mod_cycles} cycles)"
            if sample.ripple_mod_cycles > 0
            else ""
        )
    )
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def generate_dataset(
    cfg: SimConfig,
    n_samples: int,
    seed: int,
    output_dir: Path,
    plot_count: int = 0,
) -> None:
    """Génère ``n_samples`` vues et écrit les fichiers de sortie."""

    if n_samples <= 0:
        raise ValueError("n_samples doit être > 0.")
    if seed < 0:
        raise ValueError("seed doit être >= 0.")
    cfg.validate()

    output_dir = Path(output_dir)
    spectra_dir = output_dir / "spectra"
    plots_dir = output_dir / "plots"
    spectra_dir.mkdir(parents=True, exist_ok=True)
    if plot_count > 0:
        plots_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(asdict(cfg), fh, indent=2, ensure_ascii=False)

    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as metadata_fh:
        for sample_id in range(n_samples):
            # Une graine indépendante et reproductible par vue.
            rng = np.random.default_rng(np.random.SeedSequence([seed, sample_id]))
            sample = generate_sample(cfg, rng, sample_id=sample_id)

            relative_file = Path("spectra") / f"sample_{sample_id:06d}.npz"
            save_sample(sample, output_dir / relative_file)

            metadata = sample.metadata(file=str(relative_file))
            metadata_fh.write(json.dumps(metadata, ensure_ascii=False) + "\n")

            if sample_id < plot_count:
                plot_sample(
                    sample,
                    plots_dir / f"sample_{sample_id:06d}.png",
                )

    print(
        f"{n_samples} vues écrites dans {output_dir} "
        f"(spectres: {spectra_dir}, métadonnées: {metadata_path})."
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Génère des spectres moyens simulés de transpondeur satellite "
            "avec annotations des porteuses."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-samples", type=int, default=100, help="Nombre de vues.")
    parser.add_argument("--output-dir", type=Path, default=Path("simulated_spectra"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-fft", type=int, default=8192)
    parser.add_argument("--sample-rate-mhz", type=float, default=80.0)
    parser.add_argument("--bandwidth-mhz", type=float, default=72.0)
    parser.add_argument("--n-carriers-min", type=int, default=10)
    parser.add_argument("--n-carriers-max", type=int, default=50)
    parser.add_argument("--symbol-rate-min-kbaud", type=float, default=100.0)
    parser.add_argument("--symbol-rate-max-mbaud", type=float, default=40.0)
    parser.add_argument("--snr-min-db", type=float, default=1.0)
    parser.add_argument("--snr-max-db", type=float, default=20.0)
    parser.add_argument("--avg-min", type=int, default=16)
    parser.add_argument("--avg-max", type=int, default=256)
    parser.add_argument("--ripple-max-db", type=float, default=5.0)
    parser.add_argument("--ripple-cycles-max", type=int, default=5)
    parser.add_argument(
        "--ripple-mod-depth-max",
        type=float,
        default=0.6,
        help=(
            "Profondeur maximale de la modulation lente de l'amplitude de "
            "l'ondulation (0 = amplitude constante, 1 = modulation de 0 à 2x)."
        ),
    )
    parser.add_argument(
        "--ripple-mod-cycles-max",
        type=int,
        default=3,
        help="Nombre maximal de cycles de la vobulation lente secondaire.",
    )
    parser.add_argument("--occupancy-min", type=float, default=0.55)
    parser.add_argument("--occupancy-max", type=float, default=0.92)
    parser.add_argument("--min-gap-bins", type=float, default=2.0)
    parser.add_argument(
        "--edge-taper-mhz",
        type=float,
        default=2.0,
        help=(
            "Largeur de la transition douce de l'ondulation aux bords du "
            "transpondeur (0 = transition brutale)."
        ),
    )
    parser.add_argument(
        "--plots",
        type=int,
        default=0,
        help="Nombre de figures de contrôle à enregistrer (0 = aucune).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    cfg = SimConfig(
        sample_rate_hz=args.sample_rate_mhz * 1e6,
        transponder_bw_hz=args.bandwidth_mhz * 1e6,
        n_fft=args.n_fft,
        n_carriers_min=args.n_carriers_min,
        n_carriers_max=args.n_carriers_max,
        symbol_rate_min_hz=args.symbol_rate_min_kbaud * 1e3,
        symbol_rate_max_hz=args.symbol_rate_max_mbaud * 1e6,
        snr_db_min=args.snr_min_db,
        snr_db_max=args.snr_max_db,
        avg_min=args.avg_min,
        avg_max=args.avg_max,
        ripple_db_max=args.ripple_max_db,
        ripple_cycles_max=args.ripple_cycles_max,
        ripple_mod_depth_max=args.ripple_mod_depth_max,
        ripple_mod_cycles_max=args.ripple_mod_cycles_max,
        occupancy_min=args.occupancy_min,
        occupancy_max=args.occupancy_max,
        min_gap_bins=args.min_gap_bins,
        edge_taper_hz=args.edge_taper_mhz * 1e6,
    )
    try:
        generate_dataset(
            cfg=cfg,
            n_samples=args.n_samples,
            seed=args.seed,
            output_dir=args.output_dir,
            plot_count=args.plots,
        )
    except ValueError as exc:
        raise SystemExit(f"Erreur de configuration : {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Estimateur de plancher de bruit par réseau de neurones 1D.

Le U-Net de détection répond à la question « où sont les porteuses ? ». Ce
module fournit un réseau annexe qui estime le **plancher de bruit** de chaque
bin d'une PSD moyennée, y compris l'ondulation lente du canal transpondeur et
sa transition aux bords.

Principe
--------
Dans les spectres simulés, la PSD observée s'écrit

    PSD(f) = [signal(f) + bruit(f)] * gain_canal(f)

et le plancher de bruit attendu est donc ``N0 * gain_canal(f)``. Les porteuses
masquent localement ce plancher, mais celui-ci est lisse en fréquence : le
réseau apprend à le reconstruire à partir des bins de bruit visibles.

Pour rester indépendant du niveau absolu de la PSD (utile sur une acquisition
réelle dont l'échelle est arbitraire), l'entrée et la cible sont exprimées
relativement à un quantile bas de la PSD dans la bande du transpondeur :

    référence(f) = percentile_5(PSD_dB dans la bande)

Le réseau prédit ``plancher_dB - référence``. À l'inférence, on ajoute la
référence pour retrouver un plancher dans l'échelle de la PSD d'entrée.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from simulate_transponder import SimConfig, _channel_gain_linear

# Quantile bas servant d'ancrage au niveau absolu de la PSD.
REFERENCE_PERCENTILE = 5.0


def discover_noise_floor_checkpoint(
    runs_dir: Path = Path("runs"),
) -> Path | None:
    """Trouve le checkpoint de l'estimateur de plancher de bruit.

    Le run ``noise_floor_4500`` est privilégié ; à défaut, le checkpoint le
    plus récent parmi ``runs/noise_floor*/best.pt`` est retourné.
    """

    runs_dir = Path(runs_dir)
    preferred = runs_dir / "noise_floor_4500" / "best.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted(
        runs_dir.glob("noise_floor*/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# Cibles et normalisation
# ---------------------------------------------------------------------------


def sim_config_from_raw(raw: dict[str, Any]) -> SimConfig:
    """Construit une ``SimConfig`` depuis le JSON d'un dataset.

    Les datasets antérieurs à l'ajout de ``edge_taper_hz`` ne contiennent pas
    ce champ : ils avaient été générés avec une transition abrupte (0 Hz). On
    utilise donc 0 Hz par défaut lorsque le champ est absent, et non la valeur
    courante de ``SimConfig``. De même, les datasets antérieurs à la modulation
    lente de l'ondulation n'ont pas de champ ``ripple_mod_depth_max`` : leur
    amplitude d'ondulation était constante, donc la profondeur est mise à 0.
    """

    allowed = {field.name for field in fields(SimConfig)}
    values = {key: value for key, value in raw.items() if key in allowed}
    if "edge_taper_hz" not in values:
        values["edge_taper_hz"] = 0.0
    if "ripple_mod_depth_max" not in values:
        values["ripple_mod_depth_max"] = 0.0
    if "ripple_mod_cycles_max" not in values:
        values["ripple_mod_cycles_max"] = 0
    if "rolloffs" in values:
        values["rolloffs"] = tuple(values["rolloffs"])
    return SimConfig(**values)


def load_sim_config_with_compat(dataset_dir: Path) -> SimConfig:
    """Recharge la configuration de simulation d'un dataset."""

    config_path = Path(dataset_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration introuvable : {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return sim_config_from_raw(raw)


def expected_noise_floor_db(
    freq_hz: np.ndarray,
    cfg: SimConfig,
    ripple_pp_db: float,
    ripple_cycles: int,
    ripple_phase_rad: float,
    ripple_mod_depth: float = 0.0,
    ripple_mod_cycles: int = 0,
    ripple_mod_phase_rad: float = 0.0,
) -> np.ndarray:
    """Plancher de bruit attendu (dB) pour chaque bin d'une vue simulée."""

    gain = _channel_gain_linear(
        np.asarray(freq_hz, dtype=np.float64),
        cfg,
        float(ripple_pp_db),
        int(ripple_cycles),
        float(ripple_phase_rad),
        float(ripple_mod_depth),
        int(ripple_mod_cycles),
        float(ripple_mod_phase_rad),
    )
    return 10.0 * np.log10(np.maximum(cfg.noise_psd * gain, 1e-30))


def compute_reference_db(
    psd_db: np.ndarray,
    in_band: np.ndarray,
    percentile: float = REFERENCE_PERCENTILE,
) -> float:
    """Niveau de référence robuste de la PSD dans la bande du transpondeur."""

    psd_db = np.asarray(psd_db, dtype=np.float64)
    in_band = np.asarray(in_band, dtype=bool)
    values = psd_db[in_band] if np.any(in_band) else psd_db
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, percentile))


def expected_noise_floor_from_sample(
    sample: Any,
    dataset_dir: Path | None = None,
    cfg: SimConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcule le plancher attendu, le masque de bande et la référence.

    ``sample`` est un ``NpzFile`` issu d'un dataset simulé. On peut fournir
    ``cfg`` pour éviter de relire ``config.json`` à chaque vue.
    """

    if cfg is None:
        if dataset_dir is None:
            raise ValueError("dataset_dir ou cfg doit être fourni.")
        cfg = load_sim_config_with_compat(dataset_dir)
    freq_hz = np.asarray(sample["freq_hz"], dtype=np.float64)
    transponder_start = float(
        sample["transponder_start_hz"]
        if "transponder_start_hz" in sample
        else cfg.transponder_start_hz
    )
    transponder_end = float(
        sample["transponder_end_hz"]
        if "transponder_end_hz" in sample
        else cfg.transponder_end_hz
    )
    if not (
        math.isclose(transponder_start, cfg.transponder_start_hz)
        and math.isclose(transponder_end, cfg.transponder_end_hz)
    ):
        cfg = replace(
            cfg,
            transponder_bw_hz=transponder_end - transponder_start,
        )
    ripple_pp_db = float(sample["ripple_pp_db"]) if "ripple_pp_db" in sample else 0.0
    ripple_cycles = int(sample["ripple_cycles"]) if "ripple_cycles" in sample else 0
    ripple_phase_rad = (
        float(sample["ripple_phase_rad"]) if "ripple_phase_rad" in sample else 0.0
    )
    ripple_mod_depth = (
        float(sample["ripple_mod_depth"]) if "ripple_mod_depth" in sample else 0.0
    )
    ripple_mod_cycles = (
        int(sample["ripple_mod_cycles"]) if "ripple_mod_cycles" in sample else 0
    )
    ripple_mod_phase_rad = (
        float(sample["ripple_mod_phase_rad"])
        if "ripple_mod_phase_rad" in sample
        else 0.0
    )
    floor_db = expected_noise_floor_db(
        freq_hz,
        cfg,
        ripple_pp_db,
        ripple_cycles,
        ripple_phase_rad,
        ripple_mod_depth,
        ripple_mod_cycles,
        ripple_mod_phase_rad,
    )
    in_band = (freq_hz >= transponder_start) & (freq_hz <= transponder_end)
    psd_db = np.asarray(sample["psd_db"], dtype=np.float64)
    reference_db = compute_reference_db(psd_db, in_band)
    return floor_db, in_band, reference_db


# ---------------------------------------------------------------------------
# Dataset chargé
# ---------------------------------------------------------------------------


@dataclass
class LoadedNoiseFloorDataset:
    """Dataset de régression du plancher de bruit."""

    x_rel: np.ndarray  # PSD - référence, forme (N, bins)
    target_rel: np.ndarray  # plancher attendu - référence, forme (N, bins)
    mask: np.ndarray  # masque des porteuses, forme (N, bins)
    in_band: np.ndarray  # masque de bande, forme (N, bins)
    reference_db: np.ndarray  # référence par vue, forme (N,)
    freq_hz: np.ndarray
    sample_ids: np.ndarray
    transponder_start_hz: float
    transponder_end_hz: float
    config: dict[str, Any]
    sample_to_index: dict[int, int]


class NoiseFloorDataset(torch.utils.data.Dataset):
    """Dataset PyTorch pour l'estimateur de plancher de bruit."""

    def __init__(
        self,
        data: LoadedNoiseFloorDataset,
        indices: np.ndarray,
        mean: float,
        std: float,
    ) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = float(mean)
        self.std = float(std) if std > 1e-8 else 1.0

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(
        self, item: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        x = ((self.data.x_rel[index] - self.mean) / self.std).astype(np.float32)
        target = self.data.target_rel[index].astype(np.float32)
        mask = self.data.mask[index].astype(np.float32)
        in_band = self.data.in_band[index].astype(np.float32)
        sample_id = int(self.data.sample_ids[index])
        return (
            torch.from_numpy(x[None, :]),
            torch.from_numpy(target[None, :]),
            torch.from_numpy(mask[None, :]),
            torch.from_numpy(in_band[None, :]),
            torch.tensor(sample_id, dtype=torch.long),
        )


def load_noise_floor_dataset(
    data_dir: Path,
    max_samples: int = 0,
) -> LoadedNoiseFloorDataset:
    """Charge un dataset simulé et calcule les cibles de plancher de bruit."""

    data_dir = Path(data_dir)
    spectra_dir = data_dir / "spectra"
    if not spectra_dir.is_dir():
        raise FileNotFoundError(f"Dossier de spectres introuvable : {spectra_dir}")

    files = sorted(spectra_dir.glob("sample_*.npz"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier sample_*.npz dans {spectra_dir}")
    if max_samples > 0:
        files = files[:max_samples]

    config_path = data_dir / "config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = sim_config_from_raw(config) if config else SimConfig()

    x_list: list[np.ndarray] = []
    target_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    in_band_list: list[np.ndarray] = []
    reference_list: list[float] = []
    sample_ids: list[int] = []
    freq_ref: np.ndarray | None = None
    transponder_start = -0.5 * float(config.get("transponder_bw_hz", 72e6))
    transponder_end = 0.5 * float(config.get("transponder_bw_hz", 72e6))

    for path in files:
        with np.load(path) as sample:
            freq = np.asarray(sample["freq_hz"], dtype=np.float32)
            if freq_ref is None:
                freq_ref = freq
                if "transponder_start_hz" in sample:
                    transponder_start = float(sample["transponder_start_hz"])
                    transponder_end = float(sample["transponder_end_hz"])
            elif freq.shape != freq_ref.shape or not np.allclose(freq, freq_ref):
                raise ValueError(f"Axe fréquentiel incohérent dans {path}.")

            psd_db = np.asarray(sample["psd_db"], dtype=np.float32)
            mask = np.asarray(sample["mask"], dtype=np.uint8)
            floor_db, in_band, reference_db = expected_noise_floor_from_sample(
                sample, cfg=cfg
            )
            x_list.append((psd_db.astype(np.float64) - reference_db).astype(np.float32))
            target_list.append(
                (floor_db.astype(np.float64) - reference_db).astype(np.float32)
            )
            mask_list.append(mask)
            in_band_list.append(in_band.astype(np.uint8))
            reference_list.append(float(reference_db))
            sample_ids.append(int(path.stem.rsplit("_", 1)[-1]))

    sample_ids_array = np.asarray(sample_ids, dtype=np.int64)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Identifiants de vues dupliqués dans le dataset.")

    return LoadedNoiseFloorDataset(
        x_rel=np.stack(x_list, axis=0),
        target_rel=np.stack(target_list, axis=0),
        mask=np.stack(mask_list, axis=0),
        in_band=np.stack(in_band_list, axis=0),
        reference_db=np.asarray(reference_list, dtype=np.float32),
        freq_hz=freq_ref if freq_ref is not None else np.empty(0, dtype=np.float32),
        sample_ids=sample_ids_array,
        transponder_start_hz=transponder_start,
        transponder_end_hz=transponder_end,
        config=config,
        sample_to_index={
            int(sample_id): index
            for index, sample_id in enumerate(sample_ids_array.tolist())
        },
    )


def concat_noise_floor_datasets(
    primary: LoadedNoiseFloorDataset,
    extra: LoadedNoiseFloorDataset,
) -> LoadedNoiseFloorDataset:
    """Concatène deux datasets de plancher en réindexant les identifiants."""

    if primary.freq_hz.shape != extra.freq_hz.shape or not np.allclose(
        primary.freq_hz,
        extra.freq_hz,
    ):
        raise ValueError("Axes fréquentiels incompatibles entre les datasets.")
    if not (
        np.isclose(primary.transponder_start_hz, extra.transponder_start_hz)
        and np.isclose(primary.transponder_end_hz, extra.transponder_end_hz)
    ):
        raise ValueError("Transpondeurs incompatibles entre les datasets.")

    offset = int(primary.sample_ids.max()) + 1 if primary.sample_ids.size else 0
    extra_ids = np.arange(
        offset,
        offset + int(len(extra.sample_ids)),
        dtype=np.int64,
    )
    sample_ids = np.concatenate([primary.sample_ids, extra_ids])
    return LoadedNoiseFloorDataset(
        x_rel=np.concatenate([primary.x_rel, extra.x_rel], axis=0),
        target_rel=np.concatenate([primary.target_rel, extra.target_rel], axis=0),
        mask=np.concatenate([primary.mask, extra.mask], axis=0),
        in_band=np.concatenate([primary.in_band, extra.in_band], axis=0),
        reference_db=np.concatenate(
            [primary.reference_db, extra.reference_db], axis=0
        ),
        freq_hz=primary.freq_hz,
        sample_ids=sample_ids,
        transponder_start_hz=primary.transponder_start_hz,
        transponder_end_hz=primary.transponder_end_hz,
        config=primary.config,
        sample_to_index={
            int(sample_id): index
            for index, sample_id in enumerate(sample_ids.tolist())
        },
    )


def compute_input_normalization(
    data: LoadedNoiseFloorDataset,
    train_indices: np.ndarray,
) -> tuple[float, float]:
    """Moyenne et écart-type de l'entrée relative sur le jeu d'entraînement."""

    train_x = data.x_rel[np.asarray(train_indices, dtype=np.int64)]
    mean = float(train_x.mean())
    std = float(train_x.std())
    if std < 1e-8:
        std = 1.0
    return mean, std


# ---------------------------------------------------------------------------
# Réseau
# ---------------------------------------------------------------------------


def _group_count(channels: int, requested: int = 8) -> int:
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class NoiseFloorConvBlock(nn.Module):
    """Deux convolutions 1D + GroupNorm + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        groups = _group_count(out_channels)
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout1d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class NoiseFloorNet1D(nn.Module):
    """Encodeur-décodeur 1D sans connexions de saut.

    L'absence de sauts force le réseau à produire une courbe lisse : il ne
    peut pas recopier les porteuses de l'entrée bin par bin. Le goulot contient
    des convolutions dilatées qui donnent un champ réceptif global, nécessaire
    pour reconstruire l'ondulation du canal sous des porteuses larges.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 24,
        depth: int = 5,
        dropout: float = 0.0,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth doit être >= 1.")
        if base_channels < 1:
            raise ValueError("base_channels doit être >= 1.")

        self.depth = int(depth)
        channels = [base_channels * (2**level) for level in range(depth)]
        self.stem = NoiseFloorConvBlock(in_channels, channels[0], dropout)

        self.downsample = nn.ModuleList()
        for level in range(depth - 1):
            out_channels = channels[level + 1]
            self.downsample.append(
                nn.Sequential(
                    nn.Conv1d(
                        channels[level],
                        out_channels,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(_group_count(out_channels), out_channels),
                    nn.ReLU(inplace=True),
                    NoiseFloorConvBlock(out_channels, out_channels, dropout),
                )
            )

        bottleneck_channels = channels[-1] * 2
        bottleneck_layers: list[nn.Module] = [
            NoiseFloorConvBlock(channels[-1], bottleneck_channels, dropout)
        ]
        for dilation in dilations:
            bottleneck_layers.extend(
                [
                    nn.Conv1d(
                        bottleneck_channels,
                        bottleneck_channels,
                        kernel_size=3,
                        padding=int(dilation),
                        dilation=int(dilation),
                        bias=False,
                    ),
                    nn.GroupNorm(
                        _group_count(bottleneck_channels),
                        bottleneck_channels,
                    ),
                    nn.ReLU(inplace=True),
                ]
            )
        self.bottleneck = nn.Sequential(*bottleneck_layers)

        self.upsample = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current_channels = bottleneck_channels
        for level in reversed(range(depth - 1)):
            out_channels = channels[level]
            self.upsample.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.decoders.append(
                nn.Sequential(
                    nn.Conv1d(
                        current_channels,
                        out_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(_group_count(out_channels), out_channels),
                    nn.ReLU(inplace=True),
                    NoiseFloorConvBlock(out_channels, out_channels, dropout),
                )
            )
            current_channels = out_channels

        self.head = nn.Conv1d(current_channels, 1, kernel_size=1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.GroupNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        x = self.stem(x)
        for down in self.downsample:
            x = down(x)
        x = self.bottleneck(x)
        for up, decoder in zip(self.upsample, self.decoders, strict=True):
            x = up(x)
            x = decoder(x)
        if x.shape[-1] != length:
            # Retour à la résolution exacte si la longueur n'est pas un
            # multiple de 2^(depth-1).
            x = F.interpolate(x, size=length, mode="linear", align_corners=False)
        return self.head(x)


class NoiseFloorLoss(nn.Module):
    """Perte de régression robuste avec lissage et contrainte de niveau global."""

    def __init__(
        self,
        *,
        in_band_weight: float = 1.0,
        out_band_weight: float = 0.25,
        carrier_weight: float = 0.5,
        smooth_weight: float = 0.02,
        global_weight: float = 0.5,
        huber_beta: float = 0.5,
    ) -> None:
        super().__init__()
        if in_band_weight <= 0:
            raise ValueError("in_band_weight doit être > 0.")
        if not (0 <= out_band_weight <= 1):
            raise ValueError("out_band_weight doit être dans [0, 1].")
        if not (0 <= carrier_weight <= 1):
            raise ValueError("carrier_weight doit être dans [0, 1].")
        if smooth_weight < 0 or global_weight < 0:
            raise ValueError("Les poids de lissage doivent être >= 0.")
        self.in_band_weight = float(in_band_weight)
        self.out_band_weight = float(out_band_weight)
        self.carrier_weight = float(carrier_weight)
        self.smooth_weight = float(smooth_weight)
        self.global_weight = float(global_weight)
        self.huber_beta = float(huber_beta)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        carrier_mask: torch.Tensor,
        in_band: torch.Tensor,
    ) -> torch.Tensor:
        target = target.float()
        carrier_mask = carrier_mask.float()
        in_band = in_band.float()

        weights = self.out_band_weight + (
            self.in_band_weight - self.out_band_weight
        ) * in_band
        weights = weights * (
            1.0 - (1.0 - self.carrier_weight) * carrier_mask
        )
        regression = F.smooth_l1_loss(
            prediction,
            target,
            beta=self.huber_beta,
            reduction="none",
        )
        loss = (regression * weights).sum() / weights.sum().clamp_min(1.0)

        if self.smooth_weight > 0 and prediction.shape[-1] >= 3:
            second_difference = (
                prediction[:, :, 2:]
                - 2.0 * prediction[:, :, 1:-1]
                + prediction[:, :, :-2]
            )
            loss = loss + self.smooth_weight * (second_difference**2).mean()

        if self.global_weight > 0:
            count = in_band.sum(dim=-1, keepdim=True).clamp_min(1.0)
            pred_mean = (prediction * in_band).sum(dim=-1, keepdim=True) / count
            target_mean = (target * in_band).sum(dim=-1, keepdim=True) / count
            global_error = F.smooth_l1_loss(
                pred_mean,
                target_mean,
                beta=self.huber_beta,
            )
            loss = loss + self.global_weight * global_error

        return loss


@dataclass
class NoiseFloorMetrics:
    mae_db: float
    rmse_db: float
    bias_db: float
    mae_db_in_band: float
    rmse_db_in_band: float
    mae_db_noise_bins: float
    mae_db_carrier_bins: float
    global_floor_mae_db: float
    global_floor_rmse_db: float


def noise_floor_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    carrier_mask: np.ndarray,
    in_band: np.ndarray,
) -> NoiseFloorMetrics:
    """Métriques de régression en dB sur un ensemble de vues."""

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    carrier_mask = np.asarray(carrier_mask, dtype=bool)
    in_band = np.asarray(in_band, dtype=bool)
    error = prediction - target

    def _mae(values: np.ndarray) -> float:
        return float(np.mean(np.abs(values))) if values.size else 0.0

    def _rmse(values: np.ndarray) -> float:
        return float(np.sqrt(np.mean(values**2))) if values.size else 0.0

    noise_bins = in_band & ~carrier_mask
    carrier_bins = in_band & carrier_mask
    count = in_band.sum(axis=-1)
    valid_views = count > 0
    if np.any(valid_views):
        pred_mean = (prediction[valid_views] * in_band[valid_views]).sum(
            axis=-1
        ) / count[valid_views]
        target_mean = (target[valid_views] * in_band[valid_views]).sum(
            axis=-1
        ) / count[valid_views]
        global_error = pred_mean - target_mean
        global_mae = float(np.mean(np.abs(global_error)))
        global_rmse = float(np.sqrt(np.mean(global_error**2)))
    else:
        global_mae = 0.0
        global_rmse = 0.0

    return NoiseFloorMetrics(
        mae_db=_mae(error),
        rmse_db=_rmse(error),
        bias_db=float(np.mean(error)) if error.size else 0.0,
        mae_db_in_band=_mae(error[in_band]),
        rmse_db_in_band=_rmse(error[in_band]),
        mae_db_noise_bins=_mae(error[noise_bins]),
        mae_db_carrier_bins=_mae(error[carrier_bins]),
        global_floor_mae_db=global_mae,
        global_floor_rmse_db=global_rmse,
    )


# ---------------------------------------------------------------------------
# Inférence
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_noise_floor(
    model: NoiseFloorNet1D,
    checkpoint: dict[str, Any],
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    *,
    transponder_start_hz: float,
    transponder_end_hz: float,
    device: torch.device,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Estime le plancher de bruit d'une PSD déjà calculée.

    Retourne un dictionnaire contenant le plancher par bin (``floor_db``), le
    plancher global (médiane dans la bande), la référence et les tableaux
    utilisables pour l'affichage ou ``carriers.json``.
    """

    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    psd_db = np.asarray(psd_db, dtype=np.float64)
    if freq_hz.shape != psd_db.shape:
        raise ValueError("freq_hz et psd_db doivent avoir la même longueur.")

    in_band = (freq_hz >= transponder_start_hz) & (
        freq_hz <= transponder_end_hz
    )
    reference_db = compute_reference_db(
        psd_db,
        in_band,
        percentile=float(checkpoint.get("reference_percentile", REFERENCE_PERCENTILE)),
    )
    mean = float(checkpoint["norm_mean"])
    std = float(checkpoint["norm_std"])
    x_rel = (psd_db - reference_db).astype(np.float32)
    x = torch.from_numpy(((x_rel - mean) / std).astype(np.float32))
    x = x.unsqueeze(0).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        if use_amp and device.type == "cuda":
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                prediction_rel = model(x)
        else:
            prediction_rel = model(x)
        prediction_rel = prediction_rel.float().cpu().numpy()[0, 0]

    floor_db = prediction_rel.astype(np.float64) + reference_db
    in_band_values = floor_db[in_band] if np.any(in_band) else floor_db
    global_floor_db = (
        float(np.median(in_band_values)) if in_band_values.size else 0.0
    )
    return {
        "freq_hz": freq_hz,
        "psd_db": psd_db,
        "floor_db": floor_db,
        "floor_rel_db": prediction_rel.astype(np.float64),
        "reference_db": float(reference_db),
        "global_floor_db": global_floor_db,
        "mean_floor_db": (
            float(np.mean(in_band_values)) if in_band_values.size else 0.0
        ),
        "min_floor_db": (
            float(np.min(in_band_values)) if in_band_values.size else 0.0
        ),
        "max_floor_db": (
            float(np.max(in_band_values)) if in_band_values.size else 0.0
        ),
        "in_band": in_band,
    }


def load_noise_floor_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[NoiseFloorNet1D, dict[str, Any]]:
    """Reconstruit l'estimateur à partir de son checkpoint."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model = NoiseFloorNet1D(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint

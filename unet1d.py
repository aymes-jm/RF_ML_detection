"""U-Net 1D et utilitaires pour la détection de porteuses.

Le réseau prend une PSD moyennée de longueur `n_fft` et produit un logit par
bin. La cible est un masque binaire : 1 dans le support d'une porteuse, 0
ailleurs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _group_count(channels: int, requested: int = 8) -> int:
    """Plus grand diviseur de ``channels`` inférieur ou égal à ``requested``."""

    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Deux convolutions 1D + GroupNorm + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        groups: int = 8,
    ) -> None:
        super().__init__()
        norm_groups = _group_count(out_channels, groups)
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(norm_groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(norm_groups, out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout1d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet1D(nn.Module):
    """U-Net 1D avec connexions de saut.

    Paramètres
    ----------
    in_channels:
        Nombre de canaux d'entrée (1 pour une PSD).
    out_channels:
        Nombre de canaux de sortie (1 logit binaire).
    base_channels:
        Nombre de canaux au premier niveau.
    depth:
        Nombre de niveaux d'encodeur. La longueur est divisée par 2^depth au
        goulot.
    dropout:
        Taux de dropout appliqué dans les blocs.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth doit être >= 1.")

        self.depth = depth
        encoder_channels = [base_channels * (2**level) for level in range(depth)]

        self.encoders = nn.ModuleList()
        for level, channels in enumerate(encoder_channels):
            input_channels = in_channels if level == 0 else encoder_channels[level - 1]
            self.encoders.append(
                ConvBlock(input_channels, channels, dropout=dropout)
            )

        bottleneck_channels = encoder_channels[-1] * 2
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.bottleneck = ConvBlock(
            encoder_channels[-1],
            bottleneck_channels,
            dropout=dropout,
        )

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current_channels = bottleneck_channels
        for skip_channels in reversed(encoder_channels):
            self.ups.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.decoders.append(
                ConvBlock(
                    current_channels + skip_channels,
                    skip_channels,
                    dropout=dropout,
                )
            )
            current_channels = skip_channels

        self.head = nn.Conv1d(current_channels, out_channels, kernel_size=1)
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
        skips: list[torch.Tensor] = []
        for level, encoder in enumerate(self.encoders):
            x = encoder(x)
            skips.append(x)
            if level < self.depth - 1:
                x = self.pool(x)

        x = self.bottleneck(x)

        for up, decoder, skip in zip(
            self.ups, self.decoders, reversed(skips), strict=True
        ):
            x = up(x)
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
            x = decoder(torch.cat([x, skip], dim=1))

        return self.head(x)


class BCEDiceLoss(nn.Module):
    """Combinaison BCEWithLogits et Dice loss.

    ``gap_weight`` pondère les bins de fond situés à proximité immédiate
    d'une porteuse (les gaps). Cela aide le réseau à ne pas combler les
    séparations étroites entre porteuses accolées.
    """

    def __init__(
        self,
        pos_weight: float | None = None,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
        gap_weight: float = 0.0,
        gap_radius: int = 2,
    ) -> None:
        super().__init__()
        if bce_weight < 0 or dice_weight < 0:
            raise ValueError("Les poids de loss doivent être >= 0.")
        if bce_weight + dice_weight <= 0:
            raise ValueError("Au moins un poids de loss doit être > 0.")
        if gap_weight < 0:
            raise ValueError("gap_weight doit être >= 0.")
        if gap_radius < 0:
            raise ValueError("gap_radius doit être >= 0.")
        self.pos_weight = None if pos_weight is None else float(pos_weight)
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)
        self.gap_weight = float(gap_weight)
        self.gap_radius = int(gap_radius)
        kernel = torch.ones(1, 1, 2 * self.gap_radius + 1)
        self.register_buffer("gap_kernel", kernel, persistent=False)

    def _gap_mask(self, target: torch.Tensor) -> torch.Tensor:
        """Bins de fond proches d'une porteuse, hors support de porteuse."""

        if self.gap_weight <= 0:
            return torch.zeros_like(target)
        dilation = F.conv1d(
            target,
            self.gap_kernel.to(dtype=target.dtype),
            padding=self.gap_radius,
        )
        return (dilation > 0) & (target < 0.5)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        loss = logits.new_zeros(())
        if self.bce_weight > 0:
            pos_weight = (
                None
                if self.pos_weight is None
                else torch.tensor([self.pos_weight], device=logits.device)
            )
            if self.gap_weight > 0:
                bce = F.binary_cross_entropy_with_logits(
                    logits,
                    target,
                    pos_weight=pos_weight,
                    reduction="none",
                )
                weights = 1.0 + self.gap_weight * self._gap_mask(target).to(
                    dtype=bce.dtype
                )
                bce = (bce * weights).mean()
            else:
                bce = F.binary_cross_entropy_with_logits(
                    logits,
                    target,
                    pos_weight=pos_weight,
                )
            loss = loss + self.bce_weight * bce

        if self.dice_weight > 0:
            probabilities = torch.sigmoid(logits)
            dims = tuple(range(1, probabilities.ndim))
            intersection = (probabilities * target).sum(dim=dims)
            denominator = probabilities.sum(dim=dims) + target.sum(dim=dims)
            dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
            loss = loss + self.dice_weight * (1.0 - dice.mean())

        return loss


@torch.no_grad()
def segmentation_stats(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, int]:
    """Comptes TP/FP/FN/TN pour un batch de logits."""

    prediction = torch.sigmoid(logits) >= threshold
    truth = target >= 0.5
    return {
        "tp": int((prediction & truth).sum().item()),
        "fp": int((prediction & ~truth).sum().item()),
        "fn": int((~prediction & truth).sum().item()),
        "tn": int((~prediction & ~truth).sum().item()),
    }


def merge_stats(total: dict[str, int], batch: dict[str, int]) -> None:
    for key in total:
        total[key] += batch[key]


def metrics_from_stats(stats: dict[str, int]) -> dict[str, float]:
    tp = float(stats["tp"])
    fp = float(stats["fp"])
    fn = float(stats["fn"])
    tn = float(stats["tn"])
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    if tp == 0.0 and fp == 0.0 and fn == 0.0:
        # Deux masques vides : la segmentation est parfaite.
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
    else:
        dice = 2.0 * tp / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
    }


def _binary_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Retourne les intervalles [début, fin) de 1 dans un masque 1D."""

    mask = np.asarray(mask, dtype=bool)
    padded = np.concatenate(([False], mask, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def postprocess_binary_mask(
    mask: np.ndarray,
    min_bins: int = 1,
    max_hole_bins: int = 0,
) -> np.ndarray:
    """Nettoie un masque binaire 1D.

    - remplit les trous internes de longueur <= ``max_hole_bins`` ;
    - supprime les composantes de longueur < ``min_bins``.
    """

    cleaned = np.asarray(mask, dtype=bool).copy()
    if max_hole_bins > 0:
        for start, end in _binary_runs(~cleaned):
            if start > 0 and end < cleaned.size and (end - start) <= max_hole_bins:
                cleaned[start:end] = True

    if min_bins > 1:
        for start, end in _binary_runs(cleaned):
            if (end - start) < min_bins:
                cleaned[start:end] = False
    return cleaned


def mask_to_intervals(
    mask: np.ndarray,
    freq_hz: np.ndarray,
    transponder_start_hz: float,
    transponder_end_hz: float,
    min_bins: int = 1,
    max_hole_bins: int = 0,
    return_clean_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Convertit un masque binaire en intervalles fréquentiels en Hz."""

    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    cleaned = postprocess_binary_mask(mask, min_bins=min_bins, max_hole_bins=max_hole_bins)
    runs = _binary_runs(cleaned)
    if not runs:
        intervals = np.empty((0, 2), dtype=np.float64)
    else:
        if freq_hz.size > 1:
            bin_hz = float(np.median(np.abs(np.diff(freq_hz))))
        else:
            bin_hz = 0.0
        intervals = np.empty((len(runs), 2), dtype=np.float64)
        for index, (start, end) in enumerate(runs):
            start_hz = float(freq_hz[start] - 0.5 * bin_hz)
            end_hz = float(freq_hz[end - 1] + 0.5 * bin_hz)
            intervals[index, 0] = max(start_hz, transponder_start_hz)
            intervals[index, 1] = min(end_hz, transponder_end_hz)
        valid = intervals[:, 1] > intervals[:, 0]
        intervals = intervals[valid]

    if return_clean_mask:
        return intervals, cleaned
    return intervals


@dataclass(frozen=True)
class BinaryMetrics:
    dice: float
    iou: float
    precision: float
    recall: float


def binary_metrics(prediction: np.ndarray, target: np.ndarray) -> BinaryMetrics:
    """Métriques binaires pour un masque unique."""

    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = int(np.sum(prediction & target))
    fp = int(np.sum(prediction & ~target))
    fn = int(np.sum(~prediction & target))
    eps = 1e-9
    if tp == 0 and fp == 0 and fn == 0:
        # Deux masques vides : Dice et IoU valent 1 par convention.
        return BinaryMetrics(dice=1.0, iou=1.0, precision=1.0, recall=1.0)
    return BinaryMetrics(
        dice=2.0 * tp / (2.0 * tp + fp + fn + eps),
        iou=tp / (tp + fp + fn + eps),
        precision=tp / (tp + fp + eps),
        recall=tp / (tp + fn + eps),
    )


@dataclass(frozen=True)
class IntervalMatch:
    """Résultat de l'appariement intervalles vrais / intervalles prédits."""

    ious: np.ndarray
    pairs: list[tuple[int, int, float]]
    missed: list[int]
    extra: list[int]

    @property
    def n_matched(self) -> int:
        return len(self.pairs)

    @property
    def n_missed(self) -> int:
        return len(self.missed)

    @property
    def n_extra(self) -> int:
        return len(self.extra)


def interval_iou(first: np.ndarray, second: np.ndarray) -> float:
    """IoU de deux intervalles ``[début, fin]`` en Hz."""

    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    intersection = max(
        0.0,
        float(min(first[1], second[1]) - max(first[0], second[0])),
    )
    union = float(max(first[1], second[1]) - min(first[0], second[0]))
    if union <= 0.0:
        return 0.0
    return intersection / union


def match_intervals(
    true_intervals: np.ndarray,
    predicted_intervals: np.ndarray,
    iou_threshold: float = 0.5,
) -> IntervalMatch:
    """Apparie les intervalles par IoU décroissant, sans réutilisation.

    Chaque intervalle vrai et chaque intervalle prédit ne peut être apparié
    qu'une seule fois. Un appariement n'est accepté que si son IoU dépasse
    ``iou_threshold``.
    """

    true_intervals = np.asarray(true_intervals, dtype=np.float64).reshape(-1, 2)
    predicted_intervals = np.asarray(
        predicted_intervals, dtype=np.float64
    ).reshape(-1, 2)
    n_true = int(true_intervals.shape[0])
    n_pred = int(predicted_intervals.shape[0])

    ious = np.zeros((n_true, n_pred), dtype=np.float64)
    for true_index in range(n_true):
        for pred_index in range(n_pred):
            ious[true_index, pred_index] = interval_iou(
                true_intervals[true_index],
                predicted_intervals[pred_index],
            )

    used_true: set[int] = set()
    used_pred: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    if n_true > 0 and n_pred > 0:
        flat_order = np.argsort(ious, axis=None)[::-1]
        for flat_index in flat_order:
            true_index, pred_index = divmod(int(flat_index), n_pred)
            score = float(ious[true_index, pred_index])
            if score < iou_threshold:
                break
            if true_index in used_true or pred_index in used_pred:
                continue
            used_true.add(true_index)
            used_pred.add(pred_index)
            pairs.append((true_index, pred_index, score))

    missed = [index for index in range(n_true) if index not in used_true]
    extra = [index for index in range(n_pred) if index not in used_pred]
    return IntervalMatch(ious=ious, pairs=pairs, missed=missed, extra=extra)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

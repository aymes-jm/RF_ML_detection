from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from simulate_transponder import SimConfig, generate_dataset
from train_unet import (
    SpectrumDataset,
    compute_normalization,
    concat_datasets,
    load_dataset,
    main,
    split_indices,
)
from unet1d import BCEDiceLoss, UNet1D, binary_metrics, mask_to_intervals


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dataset_dir = tmp_path_factory.mktemp("tiny_dataset")
    cfg = SimConfig(
        n_fft=512,
        n_carriers_min=3,
        n_carriers_max=5,
        avg_min=16,
        avg_max=32,
    )
    generate_dataset(cfg, n_samples=8, seed=3, output_dir=dataset_dir, plot_count=0)
    return dataset_dir


def test_unet_forward_and_loss() -> None:
    model = UNet1D(base_channels=4, depth=3)
    logits = model(torch.zeros(2, 1, 512))
    assert logits.shape == (2, 1, 512)

    target = (torch.rand(2, 1, 512) > 0.6).float()
    loss = BCEDiceLoss(pos_weight=0.8)(logits, target)
    assert torch.isfinite(loss)

    weighted_loss = BCEDiceLoss(pos_weight=0.8, gap_weight=10.0)(logits, target)
    assert torch.isfinite(weighted_loss)
    assert not torch.isclose(loss, weighted_loss)


def test_split_indices_are_disjoint_and_deterministic() -> None:
    train_a, val_a, test_a = split_indices(100, 0.1, 0.1, seed=7)
    train_b, val_b, test_b = split_indices(100, 0.1, 0.1, seed=7)

    assert np.array_equal(train_a, train_b)
    assert np.array_equal(val_a, val_b)
    assert np.array_equal(test_a, test_b)
    assert len(train_a) + len(val_a) + len(test_a) == 100
    combined = np.concatenate([train_a, val_a, test_a])
    assert len(set(combined.tolist())) == 100


def test_load_dataset_and_normalization(tiny_dataset: Path) -> None:
    data = load_dataset(tiny_dataset)
    assert data.x.shape == (8, 512)
    assert data.y.shape == (8, 512)
    assert data.freq_hz.shape == (512,)
    assert set(np.unique(data.y).tolist()) <= {0.0, 1.0}
    assert len(data.intervals) == 8
    assert data.transponder_start_hz == pytest.approx(-36e6)
    assert data.transponder_end_hz == pytest.approx(36e6)

    train_indices, _, _ = split_indices(8, 0.2, 0.2, seed=1)
    mean, std = compute_normalization(data, train_indices)
    assert np.isfinite(mean)
    assert std > 0

    dataset = SpectrumDataset(data, train_indices, mean, std)
    x, y, sample_id = dataset[0]
    assert x.shape == (1, 512)
    assert y.shape == (1, 512)
    assert x.dtype == torch.float32
    assert y.dtype == torch.float32
    assert sample_id.dtype == torch.long


def test_binary_metrics_empty_masks_are_perfect() -> None:
    empty = np.zeros(64, dtype=bool)
    metrics = binary_metrics(empty, empty)
    assert metrics.dice == 1.0
    assert metrics.iou == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0

    not_empty = empty.copy()
    not_empty[10:20] = True
    false_alarm = binary_metrics(not_empty, empty)
    assert false_alarm.dice == 0.0
    assert false_alarm.recall == 0.0


def test_concat_datasets_reindexes_ids(tiny_dataset: Path) -> None:
    first = load_dataset(tiny_dataset)
    second = load_dataset(tiny_dataset)
    combined = concat_datasets(first, second)
    assert combined.x.shape[0] == 16
    assert combined.y.shape[0] == 16
    assert len(combined.intervals) == 16
    assert len(set(combined.sample_ids.tolist())) == 16
    assert combined.sample_ids.max() >= 8
    assert combined.sample_to_index[int(combined.sample_ids[-1])] == 15


def test_mask_to_intervals_respects_transponder_bounds() -> None:
    freq_hz = np.fft.fftshift(
        np.fft.fftfreq(1024, d=1.0 / 80e6)
    ).astype(np.float64)
    mask = np.zeros(1024, dtype=bool)
    mask[100:150] = True
    mask[400:410] = True

    intervals, cleaned = mask_to_intervals(
        mask,
        freq_hz,
        -36e6,
        36e6,
        min_bins=3,
        max_hole_bins=1,
        return_clean_mask=True,
    )
    assert intervals.shape == (2, 2)
    assert np.all(intervals[:, 1] > intervals[:, 0])
    assert np.all(intervals[:, 0] >= -36e6)
    assert np.all(intervals[:, 1] <= 36e6)
    assert cleaned.sum() == 60


def test_training_end_to_end_cpu(tiny_dataset: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    exit_code = main(
        [
            "--data-dir",
            str(tiny_dataset),
            "--output-dir",
            str(output_dir),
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
            "--num-workers",
            "0",
            "--prediction-plots",
            "1",
            "--device",
            "cpu",
            "--no-amp",
        ]
    )
    assert exit_code == 0

    for name in (
        "best.pt",
        "last.pt",
        "history.csv",
        "split.json",
        "training_config.json",
        "test_metrics.json",
        "test_predictions.jsonl",
        "training_curves.png",
        "postprocess.json",
    ):
        assert (output_dir / name).exists(), name

    metrics = json.loads((output_dir / "test_metrics.json").read_text())
    assert 0.0 <= metrics["dice"] <= 1.0
    assert metrics["best_epoch"] >= 1
    assert "postprocess" in metrics
    assert 0.0 <= metrics["postprocess"]["threshold"] <= 1.0

    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
    assert "postprocess" in checkpoint
    assert checkpoint["args"]["max_hole_bins"] in (0, 1)

    predictions = sorted((output_dir / "predictions").glob("sample_*.npz"))
    assert len(predictions) == 2
    with np.load(predictions[0]) as prediction:
        assert "probability" in prediction
        assert "pred_intervals_hz" in prediction
        assert "true_intervals_hz" in prediction
    carriers_files = sorted(
        (output_dir / "carriers").glob("sample_*/carriers.json")
    )
    assert len(carriers_files) == 2
    carriers = json.loads(carriers_files[0].read_text(encoding="utf-8"))
    assert carriers["detector"] == "unet1d"
    assert carriers["n_carriers"] == len(carriers["carriers"])
    assert len(list((output_dir / "prediction_plots").glob("*.png"))) == 1


def test_training_fine_tuning_from_checkpoint(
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
    assert main(base_args) == 0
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
    assert main(fine_args) == 0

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


def test_training_rejects_incompatible_depth(tiny_dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--data-dir",
                str(tiny_dataset),
                "--output-dir",
                str(tmp_path / "bad_depth"),
                "--epochs",
                "1",
                "--depth",
                "10",
                "--device",
                "cpu",
                "--no-amp",
            ]
        )

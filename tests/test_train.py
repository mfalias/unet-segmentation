"""Tests for the U-Net and the training step.

The load-bearing test here is `test_single_training_step_*`: it asserts the loss
is finite and that the prediction is shaped like the mask it is scored against.
A shape mismatch that broadcasts instead of raising is the failure mode this
guards — it produces a plausible-looking loss curve from a meaningless
comparison, and nothing downstream would catch it.

Most tests run on synthetic tensors so the suite is meaningful without the
2 GB dataset on disk; the ones marked `requires_data` run the same step against
real slices from the loader.
"""

from pathlib import Path

import pytest
import torch

import numpy as np

from unet_seg.data import LGGSegmentationDataset, discover_patients
from unet_seg.model import UNet
from unet_seg.train import (
    BCEDiceLoss,
    SegmentationMetrics,
    make_balanced_sampler,
    soft_dice_loss,
    train_one_epoch,
)

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_3m"

requires_data = pytest.mark.skipif(
    not DATA_ROOT.is_dir(), reason=f"dataset not extracted at {DATA_ROOT}"
)


@pytest.fixture
def model() -> UNet:
    # base_width=4: same architecture, small enough to run on CPU in a test.
    return UNet(in_channels=1, out_channels=1, base_width=4)


# --- model shape contract ----------------------------------------------------


def test_output_shape_matches_input_resolution(model):
    x = torch.rand(2, 1, 64, 64)
    assert model(x).shape == (2, 1, 64, 64)


def test_output_is_single_channel_at_dataset_resolution(model):
    """256x256 is what the loader emits; 1 channel is the binary mask."""
    assert model(torch.rand(1, 1, 256, 256)).shape == (1, 1, 256, 256)


@pytest.mark.parametrize("base_width", [4, 8, 16])
def test_base_width_is_configurable_without_changing_output_shape(base_width):
    net = UNet(base_width=base_width)
    assert net(torch.rand(1, 1, 64, 64)).shape == (1, 1, 64, 64)


def test_wider_model_has_more_parameters():
    narrow = sum(p.numel() for p in UNet(base_width=4).parameters())
    wide = sum(p.numel() for p in UNet(base_width=8).parameters())
    assert wide > narrow


def test_indivisible_input_size_fails_loudly(model):
    """Better a clear error than a concat-time size mismatch four layers deep."""
    with pytest.raises(ValueError, match="divisible"):
        model(torch.rand(1, 1, 50, 64))


def test_output_is_logits_not_probabilities():
    """A tanh-like squashing or a stray sigmoid would break BCEWithLogitsLoss."""
    net = UNet(base_width=4)
    # Bias the head hard positive; a sigmoid in the head would cap this at 1.0.
    with torch.no_grad():
        net.head.bias.fill_(5.0)
        net.head.weight.fill_(0.0)
        assert float(net(torch.rand(1, 1, 64, 64)).max()) > 1.0


# --- loss --------------------------------------------------------------------


def test_dice_loss_is_near_zero_for_a_confident_correct_prediction():
    targets = torch.zeros(1, 1, 8, 8)
    targets[..., 2:6, 2:6] = 1.0
    logits = torch.where(targets > 0, 20.0, -20.0)
    assert float(soft_dice_loss(logits, targets)) < 1e-3


def test_dice_loss_is_near_one_for_a_confidently_wrong_prediction():
    targets = torch.zeros(1, 1, 8, 8)
    targets[..., 2:6, 2:6] = 1.0
    logits = torch.where(targets > 0, -20.0, 20.0)
    assert float(soft_dice_loss(logits, targets)) > 0.9


def test_dice_loss_handles_an_empty_mask():
    """~2/3 of LGG slices have no abnormality — this case is the common one."""
    targets = torch.zeros(1, 1, 8, 8)
    loss = soft_dice_loss(torch.full((1, 1, 8, 8), -20.0), targets)
    assert torch.isfinite(loss) and float(loss) < 1e-3


def test_combined_loss_is_finite_and_differentiable():
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    targets = (torch.rand(2, 1, 16, 16) > 0.5).float()
    loss = BCEDiceLoss()(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


# --- metrics -----------------------------------------------------------------


def test_metrics_are_perfect_for_an_exact_prediction():
    targets = torch.zeros(2, 1, 8, 8)
    targets[..., 2:6, 2:6] = 1.0
    metrics = SegmentationMetrics()
    metrics.update(torch.where(targets > 0, 10.0, -10.0), targets)
    assert metrics.dice == pytest.approx(1.0)
    assert metrics.iou == pytest.approx(1.0)


def test_metrics_are_zero_when_prediction_and_target_do_not_overlap():
    targets = torch.zeros(1, 1, 8, 8)
    targets[..., 0:4, :] = 1.0
    predictions = torch.zeros(1, 1, 8, 8)
    predictions[..., 4:8, :] = 1.0
    metrics = SegmentationMetrics()
    metrics.update(torch.where(predictions > 0, 10.0, -10.0), targets)
    assert metrics.dice == pytest.approx(0.0)
    assert metrics.iou == pytest.approx(0.0)


def test_metrics_pool_across_batches_rather_than_averaging():
    """An empty slice predicted empty must not score 1.0 on its own.

    Under a per-image average, the empty batch below would contribute a perfect
    score and drag the reported Dice up. Pooled, it contributes nothing.
    """
    hit = torch.ones(1, 1, 4, 4)
    metrics = SegmentationMetrics()
    metrics.update(torch.full((1, 1, 4, 4), 10.0), hit)  # correct, foreground
    metrics.update(torch.full((1, 1, 4, 4), -10.0), torch.zeros(1, 1, 4, 4))  # empty
    assert metrics.dice == pytest.approx(1.0)

    metrics.update(torch.full((1, 1, 4, 4), 10.0), torch.zeros(1, 1, 4, 4))  # all FP
    assert metrics.dice < 1.0


def test_iou_is_stricter_than_dice_on_partial_overlap():
    targets = torch.zeros(1, 1, 8, 8)
    targets[..., 0:4, :] = 1.0
    predictions = torch.zeros(1, 1, 8, 8)
    predictions[..., 2:6, :] = 1.0
    metrics = SegmentationMetrics()
    metrics.update(torch.where(predictions > 0, 10.0, -10.0), targets)
    assert 0.0 < metrics.iou < metrics.dice < 1.0


# --- class balancing ---------------------------------------------------------


def test_sampler_lifts_tumour_slices_to_the_target_fraction():
    """65/35 empty/tumour in, ~50/50 out."""
    flags = np.array([True] * 35 + [False] * 65)
    sampler = make_balanced_sampler(flags, tumour_fraction=0.5, seed=0)
    drawn = np.array(list(sampler))
    assert len(drawn) == len(flags), "an epoch must stay the same length"
    assert flags[drawn].mean() == pytest.approx(0.5, abs=0.12)


def test_sampler_honours_a_non_default_fraction():
    flags = np.array([True] * 35 + [False] * 65)
    drawn = np.array(list(make_balanced_sampler(flags, tumour_fraction=0.8, seed=0)))
    assert flags[drawn].mean() == pytest.approx(0.8, abs=0.12)


def test_sampler_keeps_empty_slices_reachable():
    """The point of sampling rather than filtering: empty slices still appear.

    A model that never sees an empty slice will light up on the ~65% of real
    inference inputs that contain no tumour.
    """
    flags = np.array([True] * 35 + [False] * 65)
    drawn = np.array(list(make_balanced_sampler(flags, tumour_fraction=0.5, seed=0)))
    assert (~flags[drawn]).sum() > 0
    # And a decent spread of distinct empty slices, not the same one repeatedly.
    assert len(set(drawn[~flags[drawn]].tolist())) > 20


def test_sampler_is_deterministic_for_a_seed():
    flags = np.array([True] * 35 + [False] * 65)
    a = list(make_balanced_sampler(flags, seed=1))
    b = list(make_balanced_sampler(flags, seed=1))
    c = list(make_balanced_sampler(flags, seed=2))
    assert a == b and a != c


def test_sampler_rejects_a_single_class():
    with pytest.raises(ValueError, match="both classes"):
        make_balanced_sampler(np.array([True, True, True]))


def test_sampler_rejects_a_degenerate_fraction():
    flags = np.array([True, False, True, False])
    with pytest.raises(ValueError, match="tumour_fraction"):
        make_balanced_sampler(flags, tumour_fraction=0.0)
    with pytest.raises(ValueError, match="tumour_fraction"):
        make_balanced_sampler(flags, tumour_fraction=1.0)


def test_pos_weight_penalises_missed_foreground_more_than_false_positives():
    """The asymmetry pos_weight exists to create.

    Same number of wrong pixels either way; missing real foreground must cost
    more than inventing it.
    """
    targets = torch.zeros(1, 1, 8, 8)
    targets[..., 0:2, :] = 1.0  # 16 foreground pixels

    missed = torch.full((1, 1, 8, 8), -5.0)  # predicts nothing: 16 FN
    invented = torch.where(targets > 0, 5.0, -5.0).clone()
    invented[..., 2:4, :] = 5.0  # gets it right, plus 16 FP

    weighted = BCEDiceLoss(pos_weight=4.0, dice_weight=0.0)
    assert float(weighted(missed, targets)) > float(weighted(invented, targets))

    # Without pos_weight the plain BCE is near-symmetric between the two.
    unweighted = BCEDiceLoss(pos_weight=None, dice_weight=0.0)
    assert float(unweighted(missed, targets)) == pytest.approx(
        float(unweighted(invented, targets)), rel=0.05
    )


def test_pos_weight_moves_with_the_module_to_a_device():
    """Regression guard: a bare float attribute would strand it on the CPU."""
    criterion = BCEDiceLoss(pos_weight=4.0).to("cpu")
    assert criterion.bce.pos_weight is not None
    loss = criterion(torch.randn(1, 1, 8, 8), torch.zeros(1, 1, 8, 8))
    assert torch.isfinite(loss)


# --- the training step -------------------------------------------------------


def test_single_training_step_gives_a_finite_loss_and_matching_shapes(model):
    """One optimiser step on synthetic data: loss finite, prediction shaped
    like the mask, and every gradient finite."""
    images = torch.rand(2, 1, 64, 64)
    masks = (torch.rand(2, 1, 64, 64) > 0.7).float()

    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    logits = model(images)
    assert logits.shape == masks.shape, "prediction must match the mask it is scored against"

    loss = criterion(logits, masks)
    assert torch.isfinite(loss), f"loss is not finite: {loss}"

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)
    optimizer.step()

    assert torch.isfinite(criterion(model(images), masks))


def test_repeated_steps_on_one_batch_reduce_the_loss(model):
    """Sanity check that the loop can learn at all — it should overfit a single
    fixed batch. Not a result; the smallest evidence the wiring is correct."""
    torch.manual_seed(0)
    images = torch.rand(2, 1, 64, 64)
    masks = torch.zeros(2, 1, 64, 64)
    masks[..., 16:48, 16:48] = 1.0

    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    first_loss = None
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), masks)
        loss.backward()
        optimizer.step()
        if first_loss is None:
            first_loss = loss.detach().item()

    assert loss.detach().item() < first_loss


def test_train_one_epoch_returns_a_finite_loss_and_updates_weights(model):
    """The epoch function itself, over a tiny in-memory dataset."""
    images = torch.rand(4, 1, 64, 64)
    masks = (torch.rand(4, 1, 64, 64) > 0.7).float()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(images, masks), batch_size=2
    )

    before = model.head.weight.detach().clone()
    loss = train_one_epoch(
        model,
        loader,
        BCEDiceLoss(),
        torch.optim.Adam(model.parameters(), lr=1e-3),
        torch.device("cpu"),
    )

    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(before, model.head.weight), "weights did not update"


# --- the same step, against real slices --------------------------------------


@requires_data
def test_single_training_step_on_a_real_batch(model):
    """The end-to-end wiring: loader -> model -> loss -> backward.

    Duplicates the synthetic test on purpose. That one proves the step is
    correct; this one proves the loader's output is what the model accepts —
    a channel-order or dtype mismatch would only surface here.
    """
    subset_ids = sorted(discover_patients(DATA_ROOT))[:5]
    dataset = LGGSegmentationDataset.from_root(DATA_ROOT, subset_ids)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)

    images, masks = next(iter(loader))
    assert images.shape == (2, 1, 256, 256)

    logits = model(images)
    assert logits.shape == masks.shape

    loss = BCEDiceLoss()(logits, masks)
    loss.backward()
    assert torch.isfinite(loss)

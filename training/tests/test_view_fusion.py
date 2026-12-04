import numpy as np
import pytest

from placa_train import view_fusion as vf


def dist(position_hot, n=36):
    """A (7, 36) distribution that puts 0.9 on the given symbol index in every position."""
    p = np.full((7, n), 0.1 / (n - 1))
    p[:, position_hot] = 0.9
    return p


def test_a_single_view_is_returned_unchanged_by_both_modes():
    view = dist(5)[None]

    assert np.allclose(vf.fuse(view, "mean"), view[0]) and np.allclose(vf.fuse(view, "log"), view[0])


def test_mean_averages_and_log_sharpens_agreement_and_punishes_disagreement():
    agree = np.stack([dist(5), dist(5)])
    disagree = np.stack([dist(5), dist(6)])

    assert vf.fuse(agree, "log")[0, 5] > vf.fuse(agree, "mean")[0, 5] - 1e-9          # agreement: at least as sure
    mean, log = vf.fuse(disagree, "mean"), vf.fuse(disagree, "log")
    assert mean[0, 5] == pytest.approx(mean[0, 6])                                     # a tie, but both ~0.45
    assert log[0, 5] == pytest.approx(log[0, 6]) and log[0, 5] < 0.5                   # and no more sure than the mean
    assert np.allclose(vf.fuse(disagree, "mean").sum(-1), 1) and np.allclose(vf.fuse(disagree, "log").sum(-1), 1)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        vf.fuse(np.stack([dist(1)]), "median")


def test_prepare_resizes_to_the_recognizer_input_and_joint_multiplies_the_chosen_probabilities():
    assert vf.prepare(np.zeros((30, 90), np.uint8)).shape == (64, 192)
    assert vf.prepare(np.zeros((300, 900), np.uint8)).shape == (64, 192)

    probs = np.zeros((7, 36))
    probs[np.arange(7), [10, 11, 12, 1, 13, 2, 3]] = 0.5  # "ABC1D23"

    assert vf.joint(probs, "ABC1D23") == pytest.approx(0.5**7)

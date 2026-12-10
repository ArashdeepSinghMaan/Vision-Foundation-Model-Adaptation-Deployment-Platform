import numpy as np
import pytest

from evaluation.metrics import classification_metrics, iou_dice, mean_iou, recall_at_k, robustness_summary


def test_classification_metrics_hand_computed():
    y = [0, 0, 1, 1, 2, 2]
    p = [0, 1, 1, 1, 2, 0]
    m = classification_metrics(y, p, 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    # precision: c0 1/2, c1 2/3, c2 1/1 ; recall: c0 1/2, c1 1, c2 1/2
    assert m["precision"] == pytest.approx((0.5 + 2 / 3 + 1) / 3)
    assert m["recall"] == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_iou_dice():
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    r = iou_dice(a, b)
    assert r["iou"] == pytest.approx(4 / 12) and r["dice"] == pytest.approx(8 / 16)
    assert mean_iou(np.array([[0, 1]]), np.array([[0, 1]]), 2) == 1.0


def test_recall_at_k():
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    g = np.array([[0.9, 0.1], [0.1, 0.9], [1.0, 0.05]])
    r = recall_at_k(q, g, [0, 1], [1, 1, 0], ks=(1, 2))
    assert r["recall@1"] == 1.0 and r["recall@2"] == 1.0


def test_robustness_summary():
    s = robustness_summary({"clear": {"accuracy": 0.9}, "fog": {"accuracy": 0.6}})
    assert s["fog"]["drop_abs"] == pytest.approx(0.3) and s["_worst_condition"] == "fog"

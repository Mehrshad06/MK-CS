import pytest

from weldlab.scores import scores_from_confusion


def test_detection_scores_include_misclassification_and_background():
    result = scores_from_confusion(
        {
            "matrix": [[3, 1, 2], [2, 4, 1], [1, 2, 0]],
            "labels": ["a", "b", "background"],
            "confidence": 0.45,
            "iou_threshold": 0.5,
        }
    )
    assert result["micro"]["TP"] == 7
    assert result["micro"]["FP"] == result["micro"]["FN"] == 6
    assert result["micro"]["F1_percent"] == pytest.approx(100 * 7 / 13)
    assert result["per_class"]["a"]["F1_percent"] == 50
    assert result["accuracy"] is None


def test_detection_background_cannot_be_true_negatives():
    with pytest.raises(ValueError, match="true negatives"):
        scores_from_confusion(
            {"matrix": [[1, 0], [0, 9]], "labels": ["a", "background"]}
        )

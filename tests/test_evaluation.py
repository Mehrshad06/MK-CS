from weldlab.evaluation import group_bootstrap


def test_detection_confusion_counts_misclassification_false_positive_and_miss():
    from weldlab.evaluation import detection_confusion

    truth = {
        "images": [{"id": 1}],
        "categories": [{"id": 0, "name": "spatter"}, {"id": 1, "name": "undercut"}],
        "annotations": [
            {"image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10]},
            {"image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10]},
        ],
    }
    detections = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 0, "bbox": [50, 50, 5, 5], "score": 0.7},
    ]
    result = detection_confusion(truth, detections, confidence=0.5)
    assert result["matrix"] == [[0, 1, 0], [0, 0, 1], [1, 0, 0]]


def test_official_coco_metrics_on_exact_and_missing_predictions():
    import pytest
    from weldlab.evaluation import coco_metrics

    truth = {
        "info": {},
        "images": [{"id": 1, "width": 100, "height": 100, "group_id": "a"}],
        "categories": [{"id": 0, "name": "spatter"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 0,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
        ],
    }
    exact = [{"image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20], "score": 0.9}]
    assert coco_metrics(truth, exact)["metrics"]["AP50_95"] == pytest.approx(1.0)
    assert coco_metrics(truth, [])["metrics"]["AP50_95"] == pytest.approx(0.0)


def test_bootstrap_resamples_groups_and_remaps_repeated_image_ids():
    truth = {
        "images": [{"id": 1, "group_id": "a"}, {"id": 2, "group_id": "b"}],
        "categories": [{"id": 0, "name": "spatter"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 2, 2]},
            {"id": 2, "image_id": 2, "category_id": 0, "bbox": [0, 0, 2, 2]},
        ],
    }

    def scorer(sample, predictions):
        ids = [image["id"] for image in sample["images"]]
        assert len(ids) == len(set(ids)) == 2
        assert all(
            annotation["image_id"] in ids for annotation in sample["annotations"]
        )
        return {"metrics": {"AP50_95": 0.5}}

    result = group_bootstrap(truth, [], samples=20, scorer=scorer)
    assert result["ci95"] == [0.5, 0.5]
    assert result["resampling_unit"] == "source_group"

import pytest
from weldlab.splitting import balanced_group_split, assert_disjoint


def sample_records():
    return [
        {
            "group_id": f"g{i}",
            "is_original_rendering": True,
            "curated_boxes": [{"class_name": "spatter"}, {"class_name": "undercut"}],
            "sha256": str(i),
        }
        for i in range(10)
    ]


def test_split_is_deterministic_and_group_disjoint():
    records = sample_records()
    first = balanced_group_split(records, seed=42, candidates=30)
    assert first == balanced_group_split(records, seed=42, candidates=30)
    assert set(first.values()) == {"train", "val", "test"}
    for row in records:
        row["split"] = first[row["group_id"]]
    assert assert_disjoint(records)["exact_hash_leakages"] == 0


def test_content_duplicate_in_different_groups_is_detected():
    rows = [
        {"group_id": "a", "sha256": "same", "split": "train"},
        {"group_id": "b", "sha256": "same", "split": "test"},
    ]
    with pytest.raises(AssertionError):
        assert_disjoint(rows)


def test_augmentation_does_not_change_split_selection():
    rows = sample_records()
    first = balanced_group_split(rows, candidates=40)
    rows.append({**rows[0], "is_original_rendering": False})
    assert first == balanced_group_split(rows, candidates=40)

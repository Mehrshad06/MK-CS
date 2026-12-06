from weldlab.grouping import source_evidence, assign_groups


def smaw(uid, sha, names):
    return {
        "id": uid,
        "dataset": "D05_SMAW_SS45",
        "sha256": sha,
        "source_occurrences": [{"filename": name} for name in names],
    }


def test_original_alias_overrides_misleading_augmentation_filename():
    record = smaw(
        "a",
        "hash",
        [
            "Blur_IMG_20230612_101104_jpg.rf.x.jpg",
            "Original_IMG_20230612_101104_jpg.rf.x.jpg",
        ],
    )
    evidence = source_evidence(record)
    assert evidence["is_original_rendering"]
    assert evidence["group_candidates"] == ["smaw_photo_20230612_101104"]


def test_augmentation_and_timestamp_aliases_cannot_cross_groups():
    records = [
        smaw("a", "same", ["orig_20230612_100000_jpg.rf.x.jpg"]),
        smaw("b", "same", ["Blur_20230612_100001_jpg.rf.y.jpg"]),
        smaw("c", "other", ["Rotate_90_CW_20230612_100001_jpg.rf.z.jpg"]),
    ]
    assert len({row["group_id"] for row in assign_groups(records)}) == 1

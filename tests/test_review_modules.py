from ai_spine_med.review_modules.fusion import episode_data


def test_direct_and_mfe_preserve_source_records_and_unknown_grades():
    upload_id = "upload-" + "a" * 32
    episode = {
        "episode_id": "episode-" + "b" * 32,
        "upload_id": upload_id,
        "revision": 4,
        "answers": {"Q06": {"current": 0}, "Q15": {"value": "unknown"}},
        "exam": {
            "observations": {
                "M05_left": {
                    "test_id": "M05",
                    "side": "left",
                    "status": "not_tested",
                    "reason": "Нет данных",
                }
            }
        },
    }
    study = {
        "status": "completed",
        "targets": [{"level": "L4-L5", "status": "ok", "prediction": 0}],
        "modules": {
            "disc_morphology": {
                "status": "completed",
                "levels": [
                    {
                        "level": "L4-L5",
                        "representative_slice_key": "slice-0001",
                        "frames": [
                            {"slice_key": "slice-0001", "geometry_measurable": False, "D_mm": 5.0}
                        ],
                    }
                ],
            },
        },
    }

    direct = episode_data(
        episode,
        lambda identifier: study if identifier == upload_id else None,
        "direct",
        include_features=True,
    )
    mfe = episode_data(
        episode,
        lambda identifier: study if identifier == upload_id else None,
        "mfe",
        include_features=True,
    )

    assert direct["features"] == mfe["features"]
    assert "alignment_groups" not in direct
    facts = {(item["source"], item["code"], item["level"]): item for item in mfe["features"]}
    assert facts["psp_intake", "Q06", None]["value"] == {"current": 0}
    assert facts["psp_intake", "Q15", None]["status"] == "unknown"
    assert facts["psp_exam", "M05", None]["status"] == "not_tested"
    assert facts["central_stenosis", "central_stenosis", "L4-L5"]["value"] == 0
    assert facts["central_stenosis", "central_stenosis", "L5-S1"]["value"] is None
    assert facts["disc_morphology", "representative_slice", "L4-L5"]["quality"] == "indeterminate"
    same_level = next(group for group in mfe["alignment_groups"] if group["level"] == "L4-L5")
    assert {mfe["features"][i]["source"] for i in same_level["feature_indices"]} == {
        "central_stenosis",
        "disc_morphology",
    }


def test_psp_without_mri_keeps_original_summary():
    episode = {
        "episode_id": "episode-" + "a" * 32,
        "revision": 1,
        "summary": {"findings": ["Вымышленная жалоба"]},
    }
    result = episode_data(episode, None, "direct")
    assert result["summary"] == episode["summary"]
    assert "mri" not in result
    assert result["clinical_modules"]["episode_revision"] == 1

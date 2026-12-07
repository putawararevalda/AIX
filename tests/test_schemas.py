"""Tests for structured LLM output schemas."""

import json

import pytest
from pydantic import ValidationError

from talent_estimation.skills.schemas import (
    AiAssistBatch,
    ClassificationBatch,
    FactorAssessment,
    QualityReview,
    RequestExtraction,
)


def test_factor_assessment_unwraps_json_array_string():
    actors_json = json.dumps(
        [{"name": "LLM Gateway", "category": "Complex", "count": 1.0, "source": "14.1.3"}]
    )
    ratings_json = json.dumps([{"code": "T11", "rating": 4, "evidence": "Strict security"}])

    result = FactorAssessment.model_validate(
        {"actors": actors_json, "rating_changes": ratings_json}
    )

    assert len(result.actors) == 1
    assert result.actors[0].name == "LLM Gateway"
    assert result.actors[0].category == "Complex"
    assert len(result.rating_changes) == 1
    assert result.rating_changes[0].code == "T11"
    assert result.rating_changes[0].rating == 4


def test_factor_assessment_unwraps_wrapped_json_object_string():
    actors_wrapped = json.dumps(
        {
            "actors": [
                {
                    "name": "LLM API",
                    "category": "Average",
                    "count": 2,
                    "source": "14.1.3, 15.3.3",
                }
            ]
        }
    )
    ratings_wrapped = json.dumps(
        {"rating_changes": [{"code": "E3", "rating": 5, "evidence": "Senior team"}]}
    )

    result = FactorAssessment.model_validate(
        {"actors": actors_wrapped, "rating_changes": ratings_wrapped}
    )

    assert len(result.actors) == 1
    assert result.actors[0].name == "LLM API"
    assert result.actors[0].source == "14.1.3, 15.3.3"
    assert len(result.rating_changes) == 1
    assert result.rating_changes[0].code == "E3"


def test_classification_batch_unwraps_nested_stringified_lists():
    capabilities_json = json.dumps(
        [{"pillar": "Data", "skill": "ETL", "reason": "Build pipeline"}]
    )
    roles_wrapped = json.dumps(
        {
            "roles": [
                {
                    "role": "DE",
                    "involvement": "Utama",
                    "steps": 3,
                    "classification": "Average",
                    "classification_reason": "Standard pipeline",
                    "allocation_fte": 1.0,
                    "allocation_reason": "Full sprint",
                    "capabilities": capabilities_json,
                }
            ]
        }
    )
    items_json = json.dumps([{"item_id": "WBS-1", "roles": roles_wrapped}])

    batch = ClassificationBatch.model_validate({"items": items_json})

    assert len(batch.items) == 1
    assert batch.items[0].item_id == "WBS-1"
    assert len(batch.items[0].roles) == 1
    assert batch.items[0].roles[0].role == "DE"
    assert batch.items[0].roles[0].capabilities[0].skill == "ETL"


def test_other_schemas_unwrap_stringified_lists():
    req = RequestExtraction.model_validate(
        {
            "project_name": "AIX",
            "requested": json.dumps([{"role": "BE", "fte": 2.0, "evidence": "Need 2 BE"}]),
            "existing": json.dumps({"existing": [{"role": "QA", "fte": 1.0, "evidence": "1 QA"}]}),
        }
    )
    assert req.requested[0].role == "BE"
    assert req.existing[0].role == "QA"

    review = QualityReview.model_validate(
        {
            "findings": json.dumps([{"kind": "gap", "message": "Missing test"}]),
            "reclassify": json.dumps(
                {"reclassify": [{"item_id": "1", "role": "DE", "reason": "Too low"}]}
            ),
            "additional_items": json.dumps([]),
        }
    )
    assert review.findings[0].kind == "gap"
    assert review.reclassify[0].item_id == "1"
    assert review.additional_items == []

    assist = AiAssistBatch.model_validate(
        {
            "rows": json.dumps(
                [
                    {
                        "item_id": "1",
                        "role": "DE",
                        "tasks": json.dumps(
                            [
                                {
                                    "task": "Write SQL",
                                    "weight": 1.0,
                                    "category": "code_gen",
                                }
                            ]
                        ),
                    }
                ]
            )
        }
    )
    assert assist.rows[0].tasks[0].task == "Write SQL"


def test_invalid_stringified_list_still_fails_validation():
    with pytest.raises(ValidationError):
        FactorAssessment.model_validate({"actors": "not valid json"})

    with pytest.raises(ValidationError):
        FactorAssessment.model_validate({"actors": json.dumps({"wrong_key": []})})

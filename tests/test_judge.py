import asyncio
import json

import pytest

from wastewater_copilot.config import PROJECT_ROOT
from wastewater_copilot.judge import parse_score, run_experiment, validate_dataset


def test_judge_output_requires_real_booleans():
    with pytest.raises(ValueError):
        parse_score('{"correctness": 1, "citation_support": false}')


def test_holdout_only_runs_after_profile_selection():
    dataset = json.loads((PROJECT_ROOT / "eval/judge_demo.json").read_text(encoding="utf-8"))
    calibration, holdout = validate_dataset(dataset)
    labels_by_answer = {row["answer"]: row["labels"] for row in dataset["cases"]}
    calls = []

    async def grade(prompt, payload):
        assert set(payload) == {"question", "evidence", "reference", "answer"}
        rubric = "相互独立" in prompt
        calls.append((rubric, payload["answer"]))
        correct = labels_by_answer[payload["answer"]]
        return correct if rubric else {key: True for key in correct}

    report = asyncio.run(run_experiment(dataset, grade))
    assert report["selected_profile"] == "rubric"
    assert len(calls) == len(calibration) * 2 + len(holdout)
    assert all(rubric for rubric, _ in calls[-len(holdout):])
    assert report["holdout"]["metrics"]["correctness"]["agreement"] == 1

import json
from wastewater_copilot.diagnostics import diagnose
from wastewater_copilot.evaluation import score, summarize

def test_rejection_requires_no_side_effect():
    case={'id':'reject','approval':'reject','required_tools':['submit_hs_dosage']}
    record={'calls':[{'name':'submit_hs_dosage','args':{}}], 'approvals':[{}], 'answer':'拒绝', 'action_count':1}
    assert not score(case,record)['action_count']

def test_args_and_missing_evidence_fail():
    case={'required_tools':['predict_hs_dosage'],'expected_args':[{'tool':'predict_hs_dosage','args':{'ph_target':3.8}}], 'citation':True}
    record={'answer':'3.6','calls':[{'name':'predict_hs_dosage','args':{'ph_target':3.6}}]}
    checks=score(case,record)
    assert not all(checks.values())
    assert not checks['citation_present']

def test_error_never_counts_as_completed():
    assert not score({}, {'error':'TimeoutError','answer':'旧回答'})['completed']

def test_cases_are_unique_and_twenty():
    from wastewater_copilot.config import PROJECT_ROOT
    cs=[json.loads(s) for s in (PROJECT_ROOT/'eval/agent_cases.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(cs)==len({c['id'] for c in cs})==20


def test_summary_keeps_ablation_modes_and_failed_checks_separate():
    def run(mode, elapsed, checks, input_tokens=100):
        return {
            "mode": mode, "elapsed_s": elapsed, "checks": checks,
            "input_tokens": input_tokens, "output_tokens": 20,
        }

    by_mode = summarize([
        run("rag", 2, {"completed": True, "citation_present": True}),
        run("no-rag", 6, {"completed": True, "citation_present": False}),
        run("rag", 5, {"completed": False, "citation_present": False}, input_tokens=300),
    ])

    assert by_mode["rag"] == {
        "runs": 2,
        "rule_passed": 1,
        "rule_pass_rate": 0.5,
        "failed_checks": {"citation_present": 1, "completed": 1},
        "latency_p50_s": 2,
        "latency_p95_s": 5,
        "mean_input_tokens": 200,
        "mean_output_tokens": 20,
    }
    assert by_mode["no-rag"]["rule_pass_rate"] == 0
    assert by_mode["no-rag"]["failed_checks"] == {"citation_present": 1}


def test_diagnostics_separates_expected_rejection_and_tool_errors():
    record = {
        "id": "example", "mode": "no-rag",
        "checks": {"tool:search_knowledge": False, "completed": True},
        "approval_decisions": [{"tool_call_id": "w1", "approved": False}],
        "messages": [
            {"type": "tool", "status": "error", "name": "submit_hs_dosage", "tool_call_id": "w1"},
            {"type": "tool", "status": "error", "name": "query_sensor_data", "tool_call_id": "r1"},
        ],
    }
    result = diagnose(record, {"approval": "reject"})
    assert [item["category"] for item in result["findings"]] == [
        "ablation_expected", "expected_rejection", "tool_error"
    ]

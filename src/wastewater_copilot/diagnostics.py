"""根据确定性规则和工具结果标记可观察的问题。"""

from collections import Counter


def diagnose(record, case):
    findings = []
    for check, passed in record["checks"].items():
        if passed:
            continue
        if record["mode"] == "no-rag" and check == "tool:search_knowledge":
            category = "ablation_expected"
        elif check == "tool:search_knowledge":
            category = "retrieval_missing"
        elif check.startswith("tool:"):
            category = "tool_missing"
        elif check.startswith("args:"):
            category = "argument_mismatch"
        elif check in {"approval_requested", "action_count"}:
            category = "approval_or_action_mismatch"
        elif check == "tool_error_budget":
            category = "tool_error_budget"
        elif check == "citation_present":
            category = "citation_format"
        elif check == "completed":
            category = "run_error" if record.get("error") else "answer_missing"
        else:
            category = "rule_failure"
        findings.append({"category": category, "check": check})

    if "approval_decisions" in record:
        rejected = {entry["tool_call_id"] for entry in record["approval_decisions"] if not entry["approved"]}
    else:
        # 老记录只保存审批请求，使用题目预设的拒绝场景定位拒绝的调用。
        rejected = {entry.get("tool_call_id") for entry in record.get("approvals", [])
                    if case.get("approval") == "reject"}
    requested = {call["id"]: call["name"] for call in record.get("calls", [])}
    for message in record.get("messages", []):
        if message.get("type") != "tool" or message.get("status") != "error":
            continue
        call_id = message.get("tool_call_id")
        category = "tool_error"
        if call_id in rejected:
            category = "expected_rejection" if case.get("approval") == "reject" else "approval_rejection"
        findings.append({"category": category, "tool": message.get("name") or requested.get(call_id),
                         "tool_call_id": call_id})
    return {
        "id": record["id"], "mode": record["mode"], "repeat": record.get("repeat", 1),
        "trace_id": record.get("trace_id"),
        "rule_passed": all(record["checks"].values()), "findings": findings,
    }


def diagnosis_report(records, cases):
    by_id = {case["id"]: case for case in cases}
    runs = [diagnose(record, by_id.get(record["id"], {})) for record in records]
    counts = Counter(finding["category"] for run in runs for finding in run["findings"])
    return {"runs": runs, "finding_counts": dict(sorted(counts.items()))}

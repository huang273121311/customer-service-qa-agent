"""Reusable metrics calculator and evidence grounding verifier for V1/V2/V3 evaluation."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

# Strip whitespace and common Chinese/ASCII punctuation for fuzzy verbatim verification
_PUNCT_AND_SPACE = re.compile(r"[\s，。！？；：、“”‘’（）【】《》、…—～·,.!?;:\"'()\[\]{}<>\-_/\\|`~@#%^&*+=]+")

# Default DeepSeek deepseek-chat uncached standard pricing (RMB per 1M tokens)
DEFAULT_INPUT_PRICE_PER_1M = 2.0
DEFAULT_OUTPUT_PRICE_PER_1M = 8.0


def normalize_for_grounding(text: str) -> str:
    return _PUNCT_AND_SPACE.sub("", text).lower()


def verify_evidence_grounding(
    conversation: dict[str, Any],
    finding: dict[str, Any],
) -> dict[str, Any]:
    """Verify whether finding's evidence_quote exists in the cited agent turn."""
    # Deterministic code-layer event rules (e.g. timeout / missing closing) carry factual markers
    if finding.get("source") == "layer1_code" and finding.get("rule_id") in (
        "CODE_RESPONSE_TIMEOUT",
        "CODE_MISSING_GREETING_OR_CLOSING",
    ):
        return {"grounded": True, "match_type": "code_fact", "actual_speaker": "agent"}

    turn_map = {t["turn_id"]: t for t in conversation.get("turns", [])}
    tid = str(finding.get("evidence_turn_id", "")).strip()
    quote = str(finding.get("evidence_quote", "")).strip()

    if not tid or tid not in turn_map:
        return {"grounded": False, "match_type": "missing_turn_id", "actual_speaker": None}

    turn = turn_map[tid]
    speaker = turn.get("speaker")
    if speaker != "agent":
        return {"grounded": False, "match_type": "non_agent_speaker", "actual_speaker": speaker}

    if not quote:
        return {"grounded": False, "match_type": "empty_quote", "actual_speaker": speaker}

    turn_text = str(turn.get("text", ""))
    if quote in turn_text:
        return {"grounded": True, "match_type": "exact", "actual_speaker": speaker}

    norm_quote = normalize_for_grounding(quote)
    norm_text = normalize_for_grounding(turn_text)
    if len(norm_quote) >= 2 and norm_quote in norm_text:
        return {"grounded": True, "match_type": "normalized", "actual_speaker": speaker}

    return {"grounded": False, "match_type": "quote_not_found", "actual_speaker": speaker}


def _safe_div(num: int | float, den: int | float) -> float | None:
    if den == 0:
        return None
    return round(float(num) / float(den), 4)


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    elif precision == 0.0 or recall == 0.0:
        f1 = 0.0
    else:
        f1 = None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def evaluate_predictions(
    dataset_records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    confidence_threshold: float = 0.85,
    input_price_per_1m: float = DEFAULT_INPUT_PRICE_PER_1M,
    output_price_per_1m: float = DEFAULT_OUTPUT_PRICE_PER_1M,
) -> dict[str, Any]:
    """Compute rule-level P/R/F1, clean-session FPR, grounding rate, HITL rate, latency, cost, and Bad Cases."""
    pred_by_id = {p["conversation_id"]: p for p in predictions}

    total_tp = total_fp = total_fn = 0
    sev_counts: dict[str, dict[str, int]] = {
        s: {"tp": 0, "fp": 0, "fn": 0} for s in ("P0", "P1", "P2")
    }
    rule_fp_counter: Counter[str] = Counter()
    rule_fn_counter: Counter[str] = Counter()

    clean_sessions = 0
    clean_fp_sessions = 0

    total_pred_findings = 0
    grounded_findings = 0
    grounding_breakdown: Counter[str] = Counter()

    human_review_sessions = 0
    review_reason_counts: Counter[str] = Counter()
    api_or_parse_errors = 0

    latencies: list[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    bad_cases: list[dict[str, Any]] = []

    for rec in dataset_records:
        conv = rec["conversation"]
        cid = conv["conversation_id"]
        turn_map = {t["turn_id"]: t for t in conv["turns"]}
        gold_list = rec.get("gold_findings", [])
        pred = pred_by_id.get(cid, {})

        status = pred.get("status", "missing")
        if status != "ok":
            api_or_parse_errors += 1

        latencies.append(float(pred.get("latency_ms", 0.0)))
        total_prompt_tokens += int(pred.get("prompt_tokens", 0))
        total_completion_tokens += int(pred.get("completion_tokens", 0))

        pred_findings = pred.get("findings", [])

        # Grounding verification & HITL routing calculation
        session_needs_review = False
        session_review_reasons: list[str] = []
        if status != "ok":
            session_needs_review = True
            session_review_reasons.append(status)

        for pf in pred_findings:
            total_pred_findings += 1
            g = verify_evidence_grounding(conv, pf)
            grounding_breakdown[g["match_type"]] += 1
            if g["grounded"]:
                grounded_findings += 1
            else:
                session_needs_review = True
                session_review_reasons.append("evidence_mismatch")
                bad_cases.append({
                    "type": "EVIDENCE_MISMATCH",
                    "conversation_id": cid,
                    "rule_id": pf.get("rule_id"),
                    "severity": pf.get("severity"),
                    "evidence_turn_id": pf.get("evidence_turn_id"),
                    "evidence_quote": pf.get("evidence_quote"),
                    "mismatch_reason": g["match_type"],
                    "actual_turn_text": (turn_map.get(str(pf.get("evidence_turn_id", ""))) or {}).get("text", "")[:120],
                })

            if pf.get("severity") == "P0":
                session_needs_review = True
                session_review_reasons.append("p0_hit")
            conf = pf.get("confidence")
            if conf is not None and float(conf) < confidence_threshold:
                session_needs_review = True
                session_review_reasons.append("low_confidence")

        if session_needs_review:
            human_review_sessions += 1
            for r in set(session_review_reasons):
                review_reason_counts[r] += 1

        # Rule-level exact matching on (conversation_id, rule_id)
        gold_rules: dict[str, dict[str, Any]] = {}
        for gf in gold_list:
            gold_rules[gf["rule_id"]] = gf

        pred_rules: dict[str, dict[str, Any]] = {}
        for pf in pred_findings:
            rid = pf.get("rule_id")
            if rid and rid not in pred_rules:
                pred_rules[rid] = pf

        gold_set = set(gold_rules.keys())
        pred_set = set(pred_rules.keys())

        if not gold_set:
            clean_sessions += 1
            if pred_set:
                clean_fp_sessions += 1

        tps = gold_set & pred_set
        fps = pred_set - gold_set
        fns = gold_set - pred_set

        total_tp += len(tps)
        total_fp += len(fps)
        total_fn += len(fns)

        for rid in tps:
            sev = gold_rules[rid].get("severity", "P2")
            if sev in sev_counts:
                sev_counts[sev]["tp"] += 1

        for rid in fps:
            pf = pred_rules[rid]
            sev = pf.get("severity", "P2")
            if sev in sev_counts:
                sev_counts[sev]["fp"] += 1
            rule_fp_counter[rid] += 1
            tid = str(pf.get("evidence_turn_id", ""))
            bad_cases.append({
                "type": "FP",
                "conversation_id": cid,
                "rule_id": rid,
                "severity": sev,
                "confidence": pf.get("confidence"),
                "evidence_turn_id": tid,
                "evidence_quote": str(pf.get("evidence_quote", ""))[:120],
                "actual_turn_text": (turn_map.get(tid) or {}).get("text", "")[:120],
            })

        for rid in fns:
            gf = gold_rules[rid]
            sev = gf.get("severity", "P2")
            if sev in sev_counts:
                sev_counts[sev]["fn"] += 1
            rule_fn_counter[rid] += 1
            bad_cases.append({
                "type": "FN",
                "conversation_id": cid,
                "rule_id": rid,
                "severity": sev,
                "evidence_turn_id": gf.get("evidence_turn_id"),
                "evidence_quote": str(gf.get("evidence_quote", ""))[:120],
                "gold_reason": gf.get("reason", ""),
            })

    n = len(dataset_records)
    total_cost_rmb = (
        (total_prompt_tokens / 1_000_000.0) * input_price_per_1m
        + (total_completion_tokens / 1_000_000.0) * output_price_per_1m
    )
    cost_per_1k_rmb = round((total_cost_rmb / n) * 1000.0, 2) if n else 0.0

    return {
        "sample_count": n,
        "overall_rule_level": _compute_prf(total_tp, total_fp, total_fn),
        "by_severity": {
            sev: _compute_prf(c["tp"], c["fp"], c["fn"]) for sev, c in sev_counts.items()
        },
        "clean_session_fpr": {
            "clean_sessions": clean_sessions,
            "clean_fp_sessions": clean_fp_sessions,
            "fpr": _safe_div(clean_fp_sessions, clean_sessions),
        },
        "evidence_grounding": {
            "total_predicted_findings": total_pred_findings,
            "grounded_findings": grounded_findings,
            "grounding_rate": _safe_div(grounded_findings, total_pred_findings),
            "breakdown": dict(grounding_breakdown),
        },
        "human_review": {
            "confidence_threshold": confidence_threshold,
            "review_sessions": human_review_sessions,
            "review_rate": _safe_div(human_review_sessions, n),
            "reason_counts": dict(review_reason_counts),
        },
        "latency_ms": {
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "mean": round(sum(latencies) / n, 2) if n else 0.0,
        },
        "cost_and_tokens": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "run_cost_rmb": round(total_cost_rmb, 4),
            "cost_per_1k_sessions_rmb": cost_per_1k_rmb,
            "pricing_note": f"input=¥{input_price_per_1m}/1M, output=¥{output_price_per_1m}/1M",
        },
        "api_or_parse_errors": api_or_parse_errors,
        "top_fp_rules": rule_fp_counter.most_common(10),
        "top_fn_rules": rule_fn_counter.most_common(10),
        "bad_cases": bad_cases,
    }

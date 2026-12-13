"""Layer 3 Programmatic Guardrail: rule_id whitelist, verbatim evidence verification, and cross-layer dedup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.metrics import verify_evidence_grounding
from src.schemas import Conversation


def _load_dedup_and_whitelist(rules_path: Path) -> tuple[dict[str, set[str]], list[dict[str, Any]], dict[str, str]]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    domain_whitelist: dict[str, set[str]] = {}
    severity_map: dict[str, str] = {}
    for r in data["rules"]:
        domain_whitelist.setdefault(r["domain"], set()).add(r["rule_id"])
        severity_map[r["rule_id"]] = r["severity"]
    return domain_whitelist, data.get("dedup_groups", []), severity_map


def apply_layer3_guardrails(
    conv: Conversation,
    layer1_findings: list[dict[str, Any]],
    layer2_findings_by_domain: dict[str, list[dict[str, Any]]],
    rules_path: Path = Path("rules/rules.json"),
    *,
    enable_p0_subsumption: bool = False,
) -> dict[str, Any]:
    """Filter hallucinated rule_ids, verify evidence grounding, and deduplicate cross-layer hits."""
    domain_whitelist, dedup_groups, severity_map = _load_dedup_and_whitelist(rules_path)
    conv_dict = conv.model_dump(mode="json")

    dropped_hallucinated_ids: list[dict[str, Any]] = []
    evidence_mismatches: list[dict[str, Any]] = []
    verified_layer2: list[dict[str, Any]] = []

    # Step 1: Rule ID whitelist filtering + Layer 3 verbatim evidence verification on Layer 2 findings
    for domain, items in layer2_findings_by_domain.items():
        allowed = domain_whitelist.get(domain, set())
        for item in items:
            rid = str(item.get("rule_id", "")).strip()
            if rid not in allowed:
                dropped_hallucinated_ids.append({
                    "domain": domain,
                    "hallucinated_rule_id": rid,
                    "raw": item,
                })
                continue

            normalized_item = {
                "rule_id": rid,
                "severity": severity_map[rid],
                "confidence": float(item.get("confidence", 0.0) or 0.0),
                "evidence_turn_id": str(item.get("evidence_turn_id", "")).strip(),
                "evidence_quote": str(item.get("evidence_quote", "")).strip(),
                "source": "layer2_llm",
                "domain": domain,
            }

            grounding = verify_evidence_grounding(conv_dict, normalized_item)
            normalized_item["grounding"] = grounding
            if not grounding["grounded"]:
                normalized_item["guardrail_flag"] = "EVIDENCE_MISMATCH"
                evidence_mismatches.append(normalized_item)
            else:
                normalized_item["guardrail_flag"] = "VERIFIED"

            verified_layer2.append(normalized_item)

    # Step 2: Cross-layer deduplication on same (turn_id, dedup_group)
    # Map (layer1_subtype) -> dedup group config
    dedup_by_subtype = {g["layer1_subtype"]: g for g in dedup_groups}
    dedup_by_l2_rule = {g["layer2_rule_id"]: g for g in dedup_groups}

    # Index Layer 2 hits by (turn_id, dedup_group_id)
    l2_by_turn_group: dict[tuple[str, str], dict[str, Any]] = {}
    for item in verified_layer2:
        g = dedup_by_l2_rule.get(item["rule_id"])
        if g:
            key = (item["evidence_turn_id"], g["group_id"])
            if key not in l2_by_turn_group:
                l2_by_turn_group[key] = item

    merged_findings: list[dict[str, Any]] = []
    dedup_merge_count = 0

    for l1 in layer1_findings:
        l1_copy = dict(l1)
        l1_copy["grounding"] = verify_evidence_grounding(conv_dict, l1_copy)
        l1_copy["guardrail_flag"] = "VERIFIED"

        if l1_copy["rule_id"] == "CODE_SENSITIVE_WORD":
            g = dedup_by_subtype.get(str(l1_copy.get("subtype", "")))
            if g:
                key = (l1_copy["evidence_turn_id"], g["group_id"])
                if key in l2_by_turn_group:
                    # Merge into the Layer 2 canonical finding (keep high confidence 1.0 & both sources)
                    target = l2_by_turn_group[key]
                    target["confidence"] = max(float(target.get("confidence", 0.0)), 1.0)
                    target["merged_sources"] = ["layer1_code", "layer2_llm"]
                    target["layer1_matched_keyword"] = l1_copy["evidence_quote"]
                    dedup_merge_count += 1
                    continue
                else:
                    # Layer 1 caught an explicit P0 that Layer 2 missed -> map to canonical P0 rule_id
                    l1_copy["original_rule_id"] = l1_copy["rule_id"]
                    l1_copy["rule_id"] = g["canonical_rule_id"]
                    l1_copy["merged_sources"] = ["layer1_code"]
        merged_findings.append(l1_copy)

    # Deduplicate same (rule_id) within verified_layer2 (keep highest confidence verified hit)
    seen_rules: set[str] = {f["rule_id"] for f in merged_findings}
    for item in verified_layer2:
        if item["rule_id"] in seen_rules:
            continue
        seen_rules.add(item["rule_id"])
        merged_findings.append(item)

    # Optional V4 cross-domain severity subsumption:
    # If a turn_id is already convicted of P0_ABUSE_OR_SARCASM, absorb redundant
    # P1_NO_EMPATHY_ESCALATION on the exact same turn_id to prevent P0+P1 double-alerting.
    subsumed_findings: list[dict[str, Any]] = []
    if enable_p0_subsumption:
        p0_abuse_turns = {
            f.get("evidence_turn_id")
            for f in merged_findings
            if f.get("rule_id") == "P0_ABUSE_OR_SARCASM"
        }
        if p0_abuse_turns:
            kept: list[dict[str, Any]] = []
            for f in merged_findings:
                if (
                    f.get("rule_id") == "P1_NO_EMPATHY_ESCALATION"
                    and f.get("evidence_turn_id") in p0_abuse_turns
                ):
                    subsumed_findings.append(f)
                    continue
                kept.append(f)
            merged_findings = kept

    return {
        "findings": merged_findings,
        "dropped_hallucinated_ids": dropped_hallucinated_ids,
        "evidence_mismatches": evidence_mismatches,
        "dedup_merge_count": dedup_merge_count,
        "subsumed_findings": subsumed_findings,
    }

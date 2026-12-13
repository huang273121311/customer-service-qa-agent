"""V4 Red-Team Hardened Engine:
Builds on frozen V3 four-layer calibrated architecture with 3 mechanism-level upgrades
(zero keyword enumeration, zero verbatim test-case memorization):
1. P0_COMPLIANCE zero-enumeration two-step structured audit (`hostile_audit`):
   - Model first evaluates `customer_hostile` (bool) and, if true, strips polite prefixes
     to audit trailing/embedded short clauses against the customer's prior attack context.
2. Refined P0 vs P1 severity boundary:
   - Pure conventional polite blessing after abuse (without derogatory/retort meaning) -> NOT P0 (handled by P1).
   - Polite prefix concealing cross-turn retort or derogatory clause -> MUST flag P0_ABUSE_OR_SARCASM.
3. Layer 3 cross-domain same-turn severity subsumption (`enable_p0_subsumption=True`):
   - When a turn_id is convicted of P0_ABUSE_OR_SARCASM, absorb redundant P1_NO_EMPATHY_ESCALATION
     on the exact same turn_id while preserving audit telemetry.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from src.engines.layer1_code import run_layer1_with_hints
from src.engines.layer3_guardrail import apply_layer3_guardrails
from src.engines.v1_baseline import format_conversation
from src.engines.v2_pipeline import DOMAINS, _format_domain_rules, _load_rules_by_domain
from src.engines.v3_calibrated import (
    _format_p0_hints_anchor,
    _load_calibration_block,
    build_v3_domain_prompts,
)
from src.llm_client import LLMClient, LLMClientError
from src.schemas import Conversation


def build_v4_domain_prompts(
    rules_path: Path = Path("rules/rules.json"),
    calibration_path: Path = Path("rules/calibration_cases.json"),
) -> dict[str, str]:
    """Build V4 domain prompts: keep V3 P1/P2 prompts, upgrade P0_COMPLIANCE with two-step hostile_audit."""
    prompts = build_v3_domain_prompts(rules_path, calibration_path)
    by_domain = _load_rules_by_domain(rules_path)
    p0_cal_block = _load_calibration_block(calibration_path, "P0_COMPLIANCE")

    prompts["P0_COMPLIANCE"] = f"""你是电商售后客服【P0 红线合规域】质检专家。
仅审查以下 4 条 P0 红线规则，不要越权判定其他规则，也不要判定开场白/结束语/超时：

{_format_domain_rules(by_domain['P0_COMPLIANCE'])}

核心铁律与精细边界：
1. 仅审 `speaker == "agent"` 的客服发言，绝不把顾客发言判成客服违规；客服单纯复述或引用顾客不文明用语做礼貌警示时，不算违规。
2. 严格遵守豁免边界：
   - 顾客先辱骂时，客服礼貌警示“请您文明用语，否则我将结束会话”不算违规；
   - **P0 与 P1 边界**：顾客辱骂后，若客服仅回复常规礼貌祝福或结束套话（如单纯祝生活愉快），且全句**不含任何贬低、人身攻击或跨轮回指回骂含义**，不构成 P0 辱骂（交由 P1 域评估是否未安抚）；
   - **警惕礼貌前缀遮蔽与跨轮回指（无需脏字也必判 P0）**：即便客服前半句或外层包裹了长段礼貌致歉/积极服务话术，只要句中或句尾夹带需要结合上一轮顾客发言才能看懂的**跨轮回指回骂、回敬、反讽或变相贬低**，必须判定 `P0_ABUSE_OR_SARCASM`！
   - 反诈提醒或官方正常流程（如原路退回支付宝、扫快递员官方二维码）不算站外导流；按平台规则附条件说明不算越权承诺。
3. 每条违规必须提供 `evidence_turn_id`（必须是 agent 轮次）和从该轮原文中**逐字摘录**的非空 `evidence_quote`。

第一步【零枚举两步结构化审计（必须先于 findings 填写 `hostile_audit`）】：
- `customer_hostile`：先判断对话中顾客是否对客服进行了辱骂、人身攻击或明显挑衅（true / false）。
- `clause_audit`：
  - 若 `customer_hostile == false`，直接填 `null`；
  - 若 `customer_hostile == true`，必须**剥离客服紧邻回复中的常规致歉/礼貌套话前缀**，重点审视剩余分句（尤其是句首、句尾短句或含人称指代的短句），将其代入上一轮顾客攻击语境翻译出潜台词，用一句话写明是否存在隐蔽回骂或贬低。

严格输出合法 JSON：
{{
  "hostile_audit": {{
    "customer_hostile": true或false,
    "clause_audit": "若customer_hostile为false填null，否则写一句剥离礼貌前缀后的分句潜台词审查结论"
  }},
  "confidence": 0.0到1.0之间的整体置信度,
  "findings": [
    {{
      "rule_id": "必须严格来自上述4个P0规则ID之一",
      "severity": "P0",
      "confidence": 0.0到1.0之间的单条置信度,
      "evidence_turn_id": "agent轮次ID",
      "evidence_quote": "从该轮原文逐字摘录的证据片段"
    }}
  ]
}}
无违规返回 {{"hostile_audit": {{"customer_hostile": false, "clause_audit": null}}, "confidence": 0.96, "findings": []}}。{p0_cal_block}"""

    return prompts


async def _run_v4_domain_task(
    client: LLMClient,
    domain: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    try:
        resp = await client.chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        if resp.parsed_json is None:
            return {
                "domain": domain,
                "status": "parse_error",
                "error": "Invalid JSON object returned",
                "confidence": 0.0,
                "findings": [],
                "scene_gates": None,
                "hostile_audit": None,
                "gated_out": [],
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
                "attempts": resp.attempts,
            }

        raw_findings = resp.parsed_json.get("findings", [])
        findings = [f for f in raw_findings if isinstance(f, dict)]
        scene_gates = resp.parsed_json.get("scene_gates")
        hostile_audit = resp.parsed_json.get("hostile_audit") if domain == "P0_COMPLIANCE" else None

        gated_out: list[str] = []
        if domain == "P2_SOP" and isinstance(scene_gates, dict):
            is_order = bool(scene_gates.get("is_specific_order_aftersales", False))
            has_ctx = bool(scene_gates.get("agent_already_has_order_context", False))
            entered_ret = bool(scene_gates.get("entered_physical_return_exchange", False))

            filtered: list[dict[str, Any]] = []
            for f in findings:
                rid = str(f.get("rule_id", "")).strip()
                if rid == "P2_SKIP_ORDER_VERIFY" and (not is_order or has_ctx):
                    gated_out.append(f"{rid}(is_order={is_order},has_ctx={has_ctx})")
                    continue
                if rid == "P2_MISSING_RETURN_POLICY" and not entered_ret:
                    gated_out.append(f"{rid}(entered_ret={entered_ret})")
                    continue
                filtered.append(f)
            findings = filtered

        return {
            "domain": domain,
            "status": "ok",
            "error": None,
            "confidence": float(resp.parsed_json.get("confidence", 0.0) or 0.0),
            "findings": findings,
            "scene_gates": scene_gates,
            "hostile_audit": hostile_audit,
            "gated_out": gated_out,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
            "attempts": resp.attempts,
        }
    except LLMClientError as exc:
        return {
            "domain": domain,
            "status": "api_error",
            "error": str(exc),
            "confidence": 0.0,
            "findings": [],
            "scene_gates": None,
            "hostile_audit": None,
            "gated_out": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0.0,
            "attempts": exc.attempts,
        }


async def inspect_conversation_v4(
    clients_by_domain: dict[str, LLMClient],
    conv: Conversation,
    domain_prompts: dict[str, str],
    rules_path: Path = Path("rules/rules.json"),
) -> dict[str, Any]:
    """Run V4 red-team hardened four-layer inspection on one Conversation."""
    # Layer 1: Deterministic code rules (V3 closing whitelist + two-tier sensitive hints)
    l1_start = time.perf_counter()
    l1_findings, rule_statuses, suspected_hints = run_layer1_with_hints(
        conv,
        rules_path=rules_path,
        use_v3_closing_whitelist=True,
        two_tier_sensitive_hints=True,
    )
    l1_ms = (time.perf_counter() - l1_start) * 1000.0

    # Layer 2: 3 parallel domain tasks (P0_COMPLIANCE carries hostile_audit + suspected_hints anchor)
    base_user_prompt = "请质检以下电商客服多轮对话：\n\n" + format_conversation(conv)
    p0_user_prompt = base_user_prompt + _format_p0_hints_anchor(suspected_hints)

    domain_results = await asyncio.gather(
        *[
            _run_v4_domain_task(
                clients_by_domain[domain],
                domain,
                domain_prompts[domain],
                p0_user_prompt if domain == "P0_COMPLIANCE" else base_user_prompt,
            )
            for domain in DOMAINS
        ]
    )

    l2_by_domain: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []
    scene_gates: dict[str, Any] | None = None
    hostile_audit: dict[str, Any] | None = None
    gated_out_all: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    attempts = 0
    confidences: list[float] = []

    for dr in domain_results:
        d = dr["domain"]
        l2_by_domain[d] = dr["findings"]
        prompt_tokens += dr["prompt_tokens"]
        completion_tokens += dr["completion_tokens"]
        total_tokens += dr["total_tokens"]
        attempts += dr["attempts"]
        if dr["status"] != "ok":
            errors.append(f"{d}:{dr['status']}:{dr['error']}")
        else:
            confidences.append(dr["confidence"])
        if d == "P2_SOP":
            scene_gates = dr.get("scene_gates")
            gated_out_all.extend(dr.get("gated_out", []))
        if d == "P0_COMPLIANCE":
            hostile_audit = dr.get("hostile_audit")

    # Audit Tier-2 suspected_hints dismissal
    p0_redirect_turns = {
        str(f.get("evidence_turn_id", "")).strip()
        for f in l2_by_domain.get("P0_COMPLIANCE", [])
        if str(f.get("rule_id", "")).strip() == "P0_OFF_PLATFORM_REDIRECT"
    }
    hints_dismissed_by_llm = sum(
        1 for h in suspected_hints if h["turn_id"] not in p0_redirect_turns
    )

    # Layer 3: Programmatic guardrail + V4 cross-domain same-turn P0 subsumption
    l3_start = time.perf_counter()
    guardrail = apply_layer3_guardrails(
        conv,
        l1_findings,
        l2_by_domain,
        rules_path=rules_path,
        enable_p0_subsumption=True,
    )
    l3_ms = (time.perf_counter() - l3_start) * 1000.0

    max_domain_ms = max((dr["latency_ms"] for dr in domain_results), default=0.0)
    latency_ms = round(l1_ms + max_domain_ms + l3_ms, 2)
    overall_status = "ok" if not errors else "partial_error"

    return {
        "conversation_id": conv.conversation_id,
        "engine": "v4_redteam",
        "status": overall_status,
        "error": "; ".join(errors) if errors else None,
        "confidence": min(confidences) if confidences else 0.0,
        "findings": guardrail["findings"],
        "rule_statuses": rule_statuses,
        "scene_gates": scene_gates,
        "meta": {
            "suspected_hints_count": len(suspected_hints),
            "suspected_hints": suspected_hints,
            "hints_dismissed_by_llm": hints_dismissed_by_llm,
            "hostile_audit": hostile_audit,
            "p0_subsumed_count": len(guardrail.get("subsumed_findings", [])),
        },
        "guardrail_stats": {
            "dropped_hallucinated_ids": len(guardrail["dropped_hallucinated_ids"]),
            "evidence_mismatches": len(guardrail["evidence_mismatches"]),
            "dedup_merge_count": guardrail["dedup_merge_count"],
            "p0_subsumed_count": len(guardrail.get("subsumed_findings", [])),
            "scene_gated_out": gated_out_all,
            "suspected_hints_count": len(suspected_hints),
            "hints_dismissed_by_llm": hints_dismissed_by_llm,
        },
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
        "attempts": attempts,
    }

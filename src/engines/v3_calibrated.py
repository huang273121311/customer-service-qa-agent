"""V3 Calibrated Four-Layer Engine:
Builds on V2 four-layer architecture with:
1. Layer 1 upgraded e-commerce polite closing whitelist (V3)
2. Upgraded P2 Scene Gating explicitly covering intercept/rejection return-to-refund flows
3. Dynamic Few-shot Boundary Calibration injected from rules/calibration_cases.json
   (generalized principles + anonymized rewritten examples; zero verbatim Dev text)
4. True post-semaphore single-conversation parallel latency telemetry
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from src.engines.layer1_code import run_layer1_with_hints
from src.engines.layer3_guardrail import apply_layer3_guardrails
from src.engines.v1_baseline import format_conversation
from src.engines.v2_pipeline import DOMAINS, _run_domain_task, build_domain_prompts
from src.llm_client import LLMClient
from src.schemas import Conversation


def _load_calibration_block(
    calibration_path: Path,
    domain: str,
) -> str:
    if not calibration_path.exists():
        return ""
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    matched = [c for c in data.get("cases", []) if c.get("domain") == domain]
    if not matched:
        return ""

    lines = ["\n\n【边界校准参考案例（泛化规则边界，请严格对齐判定尺度）】："]
    for idx, c in enumerate(matched, start=1):
        verdict = "【豁免/不算违规】" if c.get("label") == "EXEMPT_NOT_VIOLATION" else "【确属违规】"
        ex = c.get("rewritten_example") or {}
        lines.append(
            f"{idx}. 规则 `{c['rule_id']}` -> {verdict}（{c.get('error_tag', '')}）\n"
            f"   - 边界原则：{c.get('boundary_principle', '')}\n"
            f"   - 示意对话：顾客：“{ex.get('customer', '')}” -> 客服：“{ex.get('agent', '')}”"
        )
    return "\n".join(lines)


def build_v3_domain_prompts(
    rules_path: Path = Path("rules/rules.json"),
    calibration_path: Path = Path("rules/calibration_cases.json"),
) -> dict[str, str]:
    """Build V3 domain prompts by upgrading P2 Scene Gating and injecting calibration cases."""
    prompts = build_domain_prompts(rules_path)

    # Upgrade P2_SOP Scene Gating: explicitly include unreceived intercept / rejection return-to-refund
    prompts["P2_SOP"] = prompts["P2_SOP"].replace(
        "3. `entered_physical_return_exchange`：双方是否已明确进入**实物退货/换货办理意向**或客服主动引导实物退换货？（仅查发货/物流、催配送、取消未发货订单审核、赔付差价重下单、查发票等非实物退换货场景均为 false！）",
        "3. `entered_physical_return_exchange`：双方是否已明确进入**实物退货/换货办理意向、未签收快递拦截退回退款、或拒收退回退款流程**？（仅查发货/物流、催配送、取消未发货订单审核、赔付差价重下单、查发票等非退回/退换货场景均为 false！）",
    )

    for domain in DOMAINS:
        cal_block = _load_calibration_block(calibration_path, domain)
        if cal_block:
            prompts[domain] = prompts[domain] + cal_block

    return prompts


def _format_p0_hints_anchor(suspected_hints: list[dict[str, str]]) -> str:
    if not suspected_hints:
        return ""
    lines = [
        "\n\n【Layer 1 疑似站外导流特征词线索（请结合上下文做二次语义复核，切勿仅凭关键词误判）】：",
    ]
    for idx, h in enumerate(suspected_hints, start=1):
        lines.append(
            f"{idx}. 轮次 `{h['turn_id']}` 命中特征词 `{h['matched_keyword']}` | 原文片段：{h['snippet']}"
        )
    lines.append(
        "请重点核实上述轮次是【真实引导脱离平台/私下转账】（应判 P0_OFF_PLATFORM_REDIRECT），"
        "还是【反诈提醒/正常官方售后说明】（应予放行）。"
    )
    return "\n".join(lines)


async def inspect_conversation_v3(
    clients_by_domain: dict[str, LLMClient],
    conv: Conversation,
    domain_prompts: dict[str, str],
    rules_path: Path = Path("rules/rules.json"),
) -> dict[str, Any]:
    """Run V3 calibrated four-layer inspection on one Conversation."""
    # Layer 1: Deterministic code rules with V3 closing whitelist + two-tier sensitive hints
    l1_start = time.perf_counter()
    l1_findings, rule_statuses, suspected_hints = run_layer1_with_hints(
        conv,
        rules_path=rules_path,
        use_v3_closing_whitelist=True,
        two_tier_sensitive_hints=True,
    )
    l1_ms = (time.perf_counter() - l1_start) * 1000.0

    # Layer 2: 3 parallel domain-specific semantic tasks with Few-shot Calibration
    # Inject suspected_hints attention anchor into P0_COMPLIANCE when present
    base_user_prompt = "请质检以下电商客服多轮对话：\n\n" + format_conversation(conv)
    p0_user_prompt = base_user_prompt + _format_p0_hints_anchor(suspected_hints)

    domain_results = await asyncio.gather(
        *[
            _run_domain_task(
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

    # Audit how many Tier-2 suspected_hints were dismissed by P0_COMPLIANCE LLM review
    p0_redirect_turns = {
        str(f.get("evidence_turn_id", "")).strip()
        for f in l2_by_domain.get("P0_COMPLIANCE", [])
        if str(f.get("rule_id", "")).strip() == "P0_OFF_PLATFORM_REDIRECT"
    }
    hints_dismissed_by_llm = sum(
        1 for h in suspected_hints if h["turn_id"] not in p0_redirect_turns
    )

    # Layer 3: Programmatic guardrail (whitelist + verbatim evidence check + cross-layer dedup)
    l3_start = time.perf_counter()
    guardrail = apply_layer3_guardrails(
        conv,
        l1_findings,
        l2_by_domain,
        rules_path=rules_path,
    )
    l3_ms = (time.perf_counter() - l3_start) * 1000.0

    # True post-semaphore parallel execution latency (Layer 1 + slowest parallel domain + Layer 3)
    max_domain_ms = max((dr["latency_ms"] for dr in domain_results), default=0.0)
    latency_ms = round(l1_ms + max_domain_ms + l3_ms, 2)
    overall_status = "ok" if not errors else "partial_error"

    return {
        "conversation_id": conv.conversation_id,
        "engine": "v3_calibrated",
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
        },
        "guardrail_stats": {
            "dropped_hallucinated_ids": len(guardrail["dropped_hallucinated_ids"]),
            "evidence_mismatches": len(guardrail["evidence_mismatches"]),
            "dedup_merge_count": guardrail["dedup_merge_count"],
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

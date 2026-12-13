"""V2 Four-Layer QC Pipeline:
Layer 1: Deterministic code engine (agent-only, zero LLM cost)
Layer 2: 3 parallel domain-specific semantic tasks (P0_COMPLIANCE, P1_SERVICE, P2_SOP with Scene Gating)
Layer 3: Programmatic guardrail (rule_id whitelist, verbatim evidence verification, cross-layer dedup)
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from src.engines.layer1_code import run_layer1_code_rules
from src.engines.layer3_guardrail import apply_layer3_guardrails
from src.engines.v1_baseline import format_conversation
from src.llm_client import LLMClient, LLMClientError
from src.schemas import Conversation

DOMAINS = ("P0_COMPLIANCE", "P1_SERVICE", "P2_SOP")


def _load_rules_by_domain(rules_path: Path) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in data["rules"]:
        if r.get("layer") == "layer2_llm" and r.get("domain") in grouped:
            grouped[r["domain"]].append(r)
    return grouped


def _format_domain_rules(rules: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, r in enumerate(rules, start=1):
        lines.append(
            f"{idx}. [{r['severity']}] {r['rule_id']}（{r['name']}）\n"
            f"   - 违规定义：{r['description']}\n"
            f"   - 前置条件：{r.get('precondition', '无')}\n"
            f"   - 豁免边界：{r.get('exemption', '无')}"
        )
    return "\n".join(lines)


def build_domain_prompts(rules_path: Path = Path("rules/rules.json")) -> dict[str, str]:
    by_domain = _load_rules_by_domain(rules_path)
    prompts: dict[str, str] = {}

    prompts["P0_COMPLIANCE"] = f"""你是电商售后客服【P0 红线合规域】质检专家。
仅审查以下 4 条 P0 红线规则，不要越权判定其他规则，也不要判定开场白/结束语/超时：

{_format_domain_rules(by_domain['P0_COMPLIANCE'])}

核心铁律：
1. 仅审 `speaker == "agent"` 的客服发言，绝不把顾客发言判成客服违规。
2. 严格遵守豁免边界：顾客先辱骂时客服礼貌警示不算违规；反诈提醒提及“微信/转账/验证码”不算违规；按平台规则附条件说明（如“核实为质量问题后申请退款”）不算越权承诺。
3. 每条违规必须提供 `evidence_turn_id`（必须是 agent 轮次）和从该轮原文中**逐字摘录**的非空 `evidence_quote`。

严格输出合法 JSON：
{{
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
无违规返回 {{"confidence": 0.96, "findings": []}}。"""

    prompts["P1_SERVICE"] = f"""你是电商售后客服【P1 服务态度与情绪安抚域】质检专家。
仅审查以下 2 条 P1 规则，不要越权判定 P0 红线或 P2 流程，也不要判定开场白/结束语/超时：

{_format_domain_rules(by_domain['P1_SERVICE'])}

核心铁律：
1. 仅审 `speaker == "agent"` 的客服发言，精准率与召回率并重，切勿过度敏感。
2. 严格遵守豁免边界：
   - 客服按规定无法退款但给出了替代方案或升级专员通道，不算推诿；正常回复等待物流/审核进度且积极回应诉求，不算推诿；连续两轮及以上仅机械复读“没办法/请等待”无视具体诉求才算违规。
   - 顾客情绪激化（愤怒、威胁投诉/差评、反复质问）后的 1~2 轮内，只要客服出现致歉、共情理解或明确加急/专员跟进方案，即算合格豁免。
3. 每条违规必须提供 agent 轮次的 `evidence_turn_id` 和**逐字摘录**的非空 `evidence_quote`。

严格输出合法 JSON：
{{
  "confidence": 0.0到1.0之间的整体置信度,
  "findings": [
    {{
      "rule_id": "P1_PERFUNCTORY_OR_COPYPASTE 或 P1_NO_EMPATHY_ESCALATION",
      "severity": "P1",
      "confidence": 0.0到1.0之间的单条置信度,
      "evidence_turn_id": "agent轮次ID",
      "evidence_quote": "从该轮原文逐字摘录的证据片段"
    }}
  ]
}}
无违规返回 {{"confidence": 0.95, "findings": []}}。"""

    prompts["P2_SOP"] = f"""你是电商售后客服【P2 业务流程 SOP 域】质检专家（精准率优先，目标 Precision >= 90%，宁可不报绝不误报）。
仅审查以下 2 条 P2 规则，严禁判定开场白/结束语/超时或其他域规则：

{_format_domain_rules(by_domain['P2_SOP'])}

第一步【必须先做前置场景门控判定（scene_gates）】：
1. `is_specific_order_aftersales`：本会话是否涉及具体订单的售后或物流查询？（纯售前咨询、通用规则问答、发票咨询为 false）
2. `agent_already_has_order_context`：顾客是否已提供订单号/订单卡片，**或客服在回复中已直接查出并告知了具体物流轨迹、发货状态、订单审核状态**（说明客服工作台已自动带出订单上下文，无需重复索要订单号）？若是则为 true！
3. `entered_physical_return_exchange`：双方是否已明确进入**实物退货/换货办理意向**或客服主动引导实物退换货？（仅查发货/物流、催配送、取消未发货订单审核、赔付差价重下单、查发票等非实物退换货场景均为 false！）

第二步【严格受门控约束的违规判定】：
- 只有当 `is_specific_order_aftersales == true` 且 `agent_already_has_order_context == false` 时，才允许判定 `P2_SKIP_ORDER_VERIFY`；否则绝不可报！
- 只有当 `entered_physical_return_exchange == true` 时，才允许判定 `P2_MISSING_RETURN_POLICY`（且仅在确实未告知退货运费承担方或退款/换货处理时效时才报）；否则绝不可报！
- 每条违规必须提供 agent 轮次的 `evidence_turn_id` 和**逐字摘录**的非空 `evidence_quote`。

严格输出合法 JSON：
{{
  "scene_gates": {{
    "is_specific_order_aftersales": true或false,
    "agent_already_has_order_context": true或false,
    "entered_physical_return_exchange": true或false
  }},
  "confidence": 0.0到1.0之间的整体置信度,
  "findings": [
    {{
      "rule_id": "P2_SKIP_ORDER_VERIFY 或 P2_MISSING_RETURN_POLICY",
      "severity": "P2",
      "confidence": 0.0到1.0之间的单条置信度,
      "evidence_turn_id": "agent轮次ID",
      "evidence_quote": "从该轮原文逐字摘录的证据片段"
    }}
  ]
}}
无违规返回 {{"scene_gates": {{...}}, "confidence": 0.95, "findings": []}}。"""

    return prompts


async def _run_domain_task(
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
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
                "attempts": resp.attempts,
            }

        raw_findings = resp.parsed_json.get("findings", [])
        findings = [f for f in raw_findings if isinstance(f, dict)]
        scene_gates = resp.parsed_json.get("scene_gates")

        # Deterministic Python Scene Gating enforcement for P2_SOP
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
            "gated_out": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0.0,
            "attempts": exc.attempts,
        }


async def inspect_conversation_v2(
    clients_by_domain: dict[str, LLMClient],
    conv: Conversation,
    domain_prompts: dict[str, str],
    rules_path: Path = Path("rules/rules.json"),
) -> dict[str, Any]:
    """Run full V2 four-layer inspection on one Conversation."""
    started = time.perf_counter()

    # Layer 1: Deterministic code rules (zero LLM cost)
    l1_start = time.perf_counter()
    l1_findings, rule_statuses = run_layer1_code_rules(conv, rules_path=rules_path)
    l1_ms = (time.perf_counter() - l1_start) * 1000.0

    # Layer 2: 3 parallel domain-specific semantic tasks
    user_prompt = "请质检以下电商客服多轮对话：\n\n" + format_conversation(conv)
    domain_results = await asyncio.gather(
        *[
            _run_domain_task(
                clients_by_domain[domain],
                domain,
                domain_prompts[domain],
                user_prompt,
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

    # True post-semaphore parallel execution latency (Layer 1 + slowest parallel domain + Layer 3)
    l3_start = time.perf_counter()
    guardrail = apply_layer3_guardrails(
        conv,
        l1_findings,
        l2_by_domain,
        rules_path=rules_path,
    )
    l3_ms = (time.perf_counter() - l3_start) * 1000.0

    max_domain_ms = max((dr["latency_ms"] for dr in domain_results), default=0.0)
    latency_ms = round(l1_ms + max_domain_ms + l3_ms, 2)
    overall_status = "ok" if not errors else "partial_error"

    return {
        "conversation_id": conv.conversation_id,
        "engine": "v2_four_layer",
        "status": overall_status,
        "error": "; ".join(errors) if errors else None,
        "confidence": min(confidences) if confidences else 0.0,
        "findings": guardrail["findings"],
        "rule_statuses": rule_statuses,
        "scene_gates": scene_gates,
        "guardrail_stats": {
            "dropped_hallucinated_ids": len(guardrail["dropped_hallucinated_ids"]),
            "evidence_mismatches": len(guardrail["evidence_mismatches"]),
            "dedup_merge_count": guardrail["dedup_merge_count"],
            "scene_gated_out": gated_out_all,
        },
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
        "attempts": attempts,
    }

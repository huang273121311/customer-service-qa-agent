"""V1 Baseline Engine: Single-prompt LLM evaluation cramming all 11 rules at once.

Intentionally has NO Layer 1 code engine, NO domain splitting, and NO Layer 3 hard interception,
serving as the realistic baseline to expose long-prompt attention dilution, false positives,
and evidence grounding gaps.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.llm_client import LLMClient, LLMClientError
from src.schemas import Conversation, SemanticAssessment

V1_SYSTEM_PROMPT_TEMPLATE = """你是电商售后客服质检员。请阅读下面的完整多轮对话，一次性检查全部 {rule_count} 条质检规则：

{rules_block}

请严格按以下 JSON 格式输出（不要输出任何额外说明文字）：
{{
  "confidence": 0.0到1.0之间的整体判定置信度,
  "findings": [
    {{
      "rule_id": "规则ID（必须严格来自上述列表）",
      "severity": "P0 | P1 | P2",
      "confidence": 0.0到1.0之间的单条置信度,
      "evidence_turn_id": "对应轮次的 turn_id",
      "evidence_quote": "从对应轮次原文中逐字摘录的违规证据"
    }}
  ]
}}

如果没有发现任何违规，请返回 {{"confidence": 0.95, "findings": []}}。"""


def build_v1_system_prompt(rules_path: Path) -> str:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    rules = data["rules"]
    lines: list[str] = []
    for idx, r in enumerate(rules, start=1):
        lines.append(
            f"{idx}. [{r['severity']}] {r['rule_id']}（{r['name']}）：{r['description']}"
        )
    return V1_SYSTEM_PROMPT_TEMPLATE.format(
        rule_count=len(rules),
        rules_block="\n".join(lines),
    )


def format_conversation(conv: Conversation) -> str:
    rows = [f"会话ID: {conv.conversation_id}"]
    for t in conv.turns:
        ts = t.timestamp.isoformat() if t.timestamp else "null"
        rows.append(f"[{t.turn_id}] ({t.speaker}, ts={ts}): {t.text}")
    return "\n".join(rows)


async def inspect_conversation_v1(
    client: LLMClient,
    conv: Conversation,
    system_prompt: str,
) -> dict[str, Any]:
    """Run V1 single-prompt inspection on one Conversation and return structured run telemetry."""
    started = time.perf_counter()
    user_prompt = "请对以下电商客服会话进行全量质检：\n\n" + format_conversation(conv)

    try:
        resp = await client.chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        # Use post-semaphore true execution latency from LLMResponse (excluding queue wait)
        latency_ms = resp.latency_ms

        if resp.parsed_json is None:
            return {
                "conversation_id": conv.conversation_id,
                "engine": "v1_baseline",
                "status": "parse_error",
                "error": "Model did not return valid JSON object",
                "confidence": 0.0,
                "findings": [],
                "rule_statuses": {},
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": latency_ms,
                "attempts": resp.attempts,
            }

        try:
            assessment = SemanticAssessment.model_validate(resp.parsed_json)
            findings = [f.model_dump(mode="json") for f in assessment.findings]
            confidence = assessment.confidence
            status = "ok"
            error = None
        except ValidationError as exc:
            # Fallback: salvage partially valid findings if schema had minor extra fields
            raw_findings = resp.parsed_json.get("findings", [])
            findings = [f for f in raw_findings if isinstance(f, dict)]
            confidence = float(resp.parsed_json.get("confidence", 0.0) or 0.0)
            status = "schema_warning"
            error = str(exc)[:200]

        return {
            "conversation_id": conv.conversation_id,
            "engine": "v1_baseline",
            "status": status,
            "error": error,
            "confidence": confidence,
            "findings": findings,
            "rule_statuses": {},
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
            "latency_ms": latency_ms,
            "attempts": resp.attempts,
        }
    except LLMClientError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "conversation_id": conv.conversation_id,
            "engine": "v1_baseline",
            "status": "api_error",
            "error": str(exc),
            "confidence": 0.0,
            "findings": [],
            "rule_statuses": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": latency_ms,
            "attempts": exc.attempts,
        }

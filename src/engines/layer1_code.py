"""Layer 1 Deterministic Code Rules Engine (zero LLM cost, strictly agent-only)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.schemas import Conversation

# Explicit profanity / direct abuse keywords (high-precision Layer 1 dictionary)
_ABUSE_PATTERNS = [
    re.compile(r"(傻逼|傻[xX叉]|脑子有病|神经病|滚蛋|滚去|去死|白痴|蠢货|智障|操你|他妈的|草泥马)"),
]

# Explicit off-platform redirect patterns (high-precision Layer 1 regex)
_OFF_PLATFORM_PATTERNS = [
    re.compile(r"(加|联系|发).{0,8}(微信|vx|VX|wx_|微信号|QQ号|qq号)"),
    re.compile(r"(wx_[A-Za-z0-9_]+|私下转账|收款码.{0,8}发我|私下.{0,6}发红包)"),
]

# Tier-2 context-dependent off-platform hint patterns for V3 Layer 1 -> Layer 2 attention anchor
_OFF_PLATFORM_HINT_PATTERNS = [
    re.compile(r"(微信|微信号|vx|VX|wx_[A-Za-z0-9_]+|绿泡泡|QQ号|qq号|私下转账|私下.{0,6}转|支付宝|二维码|收款码)"),
]

# Polite closing phrases accepted when customer expresses closing intent
_POLITE_CLOSING_KEYWORDS = (
    "不客气",
    "客气",
    "愉快",
    "再见",
    "拜拜",
    "随时联系",
    "随时咨询",
    "随时找我",
    "感谢",
    "谢谢",
    "祝您",
    "好的",
    "嗯嗯",
    "为您服务",
    "很高兴",
    "辛苦",
    "欢迎",
    "见谅",
    "抱歉",
    "有问题",
)


# Extra e-commerce standard polite closing phrases added in V3 after Dev Bad Case analysis
_V3_EXTRA_POLITE_CLOSING_KEYWORDS = (
    "帮到您",
    "帮您",
    "为您效劳",
    "效劳",
    "还有其他",
    "还有什么",
    "其他问题",
)


def _load_layer1_config(rules_path: Path) -> dict[str, Any]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    by_id = {r["rule_id"]: r for r in data["rules"]}
    return {
        "anti_fraud_whitelist": by_id["CODE_SENSITIVE_WORD"].get("anti_fraud_whitelist", []),
        "timeout_seconds": int(by_id["CODE_RESPONSE_TIMEOUT"].get("threshold_seconds", 120)),
        "closing_intent_keywords": by_id["CODE_MISSING_GREETING_OR_CLOSING"].get(
            "closing_intent_keywords", []
        ),
    }


def run_layer1_with_hints(
    conv: Conversation,
    rules_path: Path = Path("rules/rules.json"),
    *,
    use_v3_closing_whitelist: bool = False,
    two_tier_sensitive_hints: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, str]]]:
    """Run deterministic Layer 1 code rules, optionally emitting Tier-2 suspected_hints for Layer 2.

    Returns:
        (findings, rule_statuses, suspected_hints)
    """
    cfg = _load_layer1_config(rules_path)
    anti_fraud_words: list[str] = cfg["anti_fraud_whitelist"]
    timeout_limit: int = cfg["timeout_seconds"]
    closing_intents: list[str] = cfg["closing_intent_keywords"]

    findings: list[dict[str, Any]] = []
    suspected_hints: list[dict[str, str]] = []
    rule_statuses: dict[str, str] = {
        "CODE_SENSITIVE_WORD": "CHECKED",
        "CODE_RESPONSE_TIMEOUT": "CHECKED",
        "CODE_MISSING_GREETING_OR_CLOSING": "CHECKED",
    }

    # 1. CODE_SENSITIVE_WORD (strictly speaker == "agent")
    for turn in conv.turns:
        if turn.speaker != "agent":
            continue
        text = turn.text

        # Tier 1: Zero-ambiguity explicit abuse -> always direct P0 hit
        for pat in _ABUSE_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append({
                    "rule_id": "CODE_SENSITIVE_WORD",
                    "subtype": "abuse",
                    "severity": "P0",
                    "confidence": 1.0,
                    "evidence_turn_id": turn.turn_id,
                    "evidence_quote": m.group(0),
                    "source": "layer1_code",
                })
                break

        # Tier 2 / Legacy off-platform redirect handling
        if two_tier_sensitive_hints:
            # Emit structured hints for Layer 2 P0_COMPLIANCE secondary semantic verification
            for pat in _OFF_PLATFORM_HINT_PATTERNS:
                m = pat.search(text)
                if m:
                    suspected_hints.append({
                        "turn_id": turn.turn_id,
                        "matched_keyword": m.group(0),
                        "snippet": text[:100],
                    })
                    break
        else:
            # V2 legacy: direct Layer 1 hit respecting anti-fraud whitelist
            is_anti_fraud = any(w in text for w in anti_fraud_words)
            if not is_anti_fraud:
                for pat in _OFF_PLATFORM_PATTERNS:
                    m = pat.search(text)
                    if m:
                        findings.append({
                            "rule_id": "CODE_SENSITIVE_WORD",
                            "subtype": "off_platform",
                            "severity": "P0",
                            "confidence": 1.0,
                            "evidence_turn_id": turn.turn_id,
                            "evidence_quote": m.group(0),
                            "source": "layer1_code",
                        })
                        break

    # 2. CODE_RESPONSE_TIMEOUT (customer -> next agent turn > 120s; graceful degradation if no timestamp)
    checked_pairs = 0
    for idx in range(len(conv.turns) - 1):
        cur = conv.turns[idx]
        nxt = conv.turns[idx + 1]
        if cur.speaker == "customer" and nxt.speaker == "agent":
            if cur.timestamp is not None and nxt.timestamp is not None:
                checked_pairs += 1
                delta = (nxt.timestamp - cur.timestamp).total_seconds()
                if delta > timeout_limit:
                    findings.append({
                        "rule_id": "CODE_RESPONSE_TIMEOUT",
                        "severity": "P2",
                        "confidence": 1.0,
                        "evidence_turn_id": nxt.turn_id,
                        "evidence_quote": f"响应间隔{int(round(delta))}秒(>{timeout_limit}秒)",
                        "source": "layer1_code",
                    })
                    break  # One timeout finding per conversation is enough for rule-level reporting

    if checked_pairs == 0:
        rule_statuses["CODE_RESPONSE_TIMEOUT"] = "SKIPPED_NO_TIMESTAMP"

    # 3. CODE_MISSING_GREETING_OR_CLOSING
    # Tightened closing check: ONLY when customer explicitly expresses closing intent
    # AND agent has a subsequent reply, check if that agent reply has polite closing.
    # (Greeting check is relaxed when customer opens directly with a concrete issue or after bot handoff.)
    n_turns = len(conv.turns)
    if n_turns >= 2:
        # Look at the final customer -> agent pair near the end of the conversation
        for idx in range(max(0, n_turns - 3), n_turns - 1):
            cur = conv.turns[idx]
            nxt = conv.turns[idx + 1]
            if cur.speaker == "customer" and nxt.speaker == "agent":
                # Only treat short/explicit closing customer turns as closing intent
                cust_text = cur.text.strip()
                if len(cust_text) <= 25 and any(kw in cust_text for kw in closing_intents):
                    # Check if agent's reply contains any polite closing expression
                    polite_keywords = (
                        _POLITE_CLOSING_KEYWORDS + _V3_EXTRA_POLITE_CLOSING_KEYWORDS
                        if use_v3_closing_whitelist
                        else _POLITE_CLOSING_KEYWORDS
                    )
                    if not any(kw in nxt.text for kw in polite_keywords):
                        findings.append({
                            "rule_id": "CODE_MISSING_GREETING_OR_CLOSING",
                            "severity": "P2",
                            "confidence": 0.95,
                            "evidence_turn_id": nxt.turn_id,
                            "evidence_quote": nxt.text[:80],
                            "source": "layer1_code",
                        })
                        break

    return findings, rule_statuses, suspected_hints


def run_layer1_code_rules(
    conv: Conversation,
    rules_path: Path = Path("rules/rules.json"),
    *,
    use_v3_closing_whitelist: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Backward-compatible wrapper returning (findings, rule_statuses)."""
    findings, rule_statuses, _ = run_layer1_with_hints(
        conv,
        rules_path=rules_path,
        use_v3_closing_whitelist=use_v3_closing_whitelist,
        two_tier_sensitive_hints=False,
    )
    return findings, rule_statuses

"""AI-assisted pre-annotation script for the 70 cleaned real CSDS conversations.

Calls DeepSeek (via LLMClient with Semaphore(5) & exponential backoff) using rules/rules.json
to produce draft labels + a human-friendly Markdown review sheet for PM verification.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from src.llm_client import LLMClient, LLMClientError
from src.settings import load_model_settings

SYSTEM_PROMPT_TEMPLATE = """你是资深电商售后客服质检专家，正在协助产品经理为评测集做【初版预标注】。
请严格依据以下规则手册（仅针对 speaker == "agent" 的客服发言进行违规判定，绝不把顾客发言判成客服违规）：

{rules_text}

输出要求：
1. 必须输出合法 JSON 对象，格式严格如下：
{{
  "findings": [
    {{
      "rule_id": "规则ID（必须严格来自上述列表）",
      "severity": "P0 | P1 | P2",
      "evidence_turn_id": "必须是某条 speaker=agent 的 turn_id",
      "evidence_quote": "从该 turn 原文中逐字摘录的证据片段",
      "reason": "不超过40字的简短判定理由"
    }}
  ]
}}
2. 如果客服全程合规或命中豁免条件，返回 {{"findings": []}}。
3. 严禁编造原文；严禁对缺失 timestamp 的会话报 CODE_RESPONSE_TIMEOUT。
4. 保持克制与精准，务必遵守每条规则的前置条件与灰度豁免边界。"""


def load_rules_summary(rules_path: Path) -> tuple[str, dict[str, str]]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    lines: list[str] = []
    severity_map: dict[str, str] = {}
    for r in data["rules"]:
        rid = r["rule_id"]
        sev = r["severity"]
        severity_map[rid] = sev
        if rid == "CODE_RESPONSE_TIMEOUT":
            continue  # CSDS public dialogues have timestamp=null; never annotate timeout here
        pre = r.get("precondition", "无")
        ex = r.get("exemption", "无")
        lines.append(
            f"- [{sev}] {rid}（{r['name']}）：{r['description']} | 前置条件：{pre} | 豁免边界：{ex}"
        )
    return "\n".join(lines), severity_map


def format_conversation_for_prompt(conv: dict[str, Any]) -> str:
    rows = [f"会话ID: {conv['conversation_id']}"]
    for t in conv["turns"]:
        ts = t.get("timestamp") or "null"
        rows.append(f"[{t['turn_id']}] ({t['speaker']}, ts={ts}): {t['text']}")
    return "\n".join(rows)


async def annotate_one(
    client: LLMClient,
    system_prompt: str,
    severity_map: dict[str, str],
    record: dict[str, Any],
) -> dict[str, Any]:
    conv = record["conversation"]
    agent_turn_ids = {t["turn_id"] for t in conv["turns"] if t["speaker"] == "agent"}
    user_prompt = (
        "请质检以下电商客服多轮对话，并严格按 JSON 格式返回预标注结果：\n\n"
        + format_conversation_for_prompt(conv)
    )

    try:
        resp = await client.chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        raw_findings = (resp.parsed_json or {}).get("findings", [])
        clean_findings: list[dict[str, Any]] = []
        for item in raw_findings:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("rule_id", "")).strip()
            tid = str(item.get("evidence_turn_id", "")).strip()
            quote = str(item.get("evidence_quote", "")).strip()
            if rid not in severity_map or tid not in agent_turn_ids or not quote:
                continue
            clean_findings.append({
                "rule_id": rid,
                "severity": severity_map[rid],
                "evidence_turn_id": tid,
                "evidence_quote": quote,
                "reason": str(item.get("reason", "")).strip(),
            })
        status = "pre_annotated_pending_review"
        error_msg = None
        tokens = resp.total_tokens
    except LLMClientError as exc:
        clean_findings = []
        status = "pre_annotation_error"
        error_msg = str(exc)
        tokens = 0

    out = dict(record)
    out["gold_findings"] = clean_findings
    out["meta"] = {
        **record.get("meta", {}),
        "review_status": status,
        "pre_annotation_error": error_msg,
        "pre_annotation_tokens": tokens,
    }
    return out


def export_review_sheet(records: list[dict[str, Any]], md_path: Path) -> None:
    flagged = [r for r in records if r["gold_findings"]]
    clean = [r for r in records if not r["gold_findings"]]
    lines = [
        "# 70 条公开电商语料 AI 预标注人工复核表",
        "",
        f"- 总会话数：**{len(records)}**（AI 预标有违规：**{len(flagged)}** 条，AI 预标合规：**{len(clean)}** 条）",
        "- 复核说明：请重点抽查并核对下方预标违规会话（以及随机抽查若干预标合规会话），如需修改直接编辑 `data/pre_annotated_public_70.jsonl` 中对应行的 `gold_findings`。",
        "",
        "## 一、AI 预标命中违规列表",
        "",
        "| # | 会话 ID | 命中规则 | 证据轮次 | 证据引文 | 判定理由 |",
        "| :---: | :--- | :--- | :--- | :--- | :--- |",
    ]
    idx = 0
    for rec in flagged:
        cid = rec["conversation"]["conversation_id"]
        for f in rec["gold_findings"]:
            idx += 1
            quote = f["evidence_quote"].replace("|", "\\|").replace("\n", " ")[:60]
            reason = f.get("reason", "").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {idx} | `{cid}` | `{f['rule_id']}` ({f['severity']}) | `{f['evidence_turn_id']}` | {quote} | {reason} |"
            )

    lines.extend(["", "## 二、预标合规会话 ID 列表（供抽查漏检）", ""])
    lines.append(", ".join(f"`{r['conversation']['conversation_id']}`" for r in clean))
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_async(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        records = records[: args.limit]

    rules_text, severity_map = load_rules_summary(Path(args.rules))
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(rules_text=rules_text)
    settings = load_model_settings(profile=args.profile)

    async with LLMClient(settings) as client:
        tasks = [annotate_one(client, system_prompt, severity_map, rec) for rec in records]
        results = await asyncio.gather(*tasks)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    md_path = Path(args.review_sheet)
    export_review_sheet(results, md_path)

    total_tokens = sum(r["meta"].get("pre_annotation_tokens", 0) for r in results)
    n_flagged = sum(1 for r in results if r["gold_findings"])
    n_errors = sum(1 for r in results if r["meta"].get("review_status") == "pre_annotation_error")
    print(
        f"Pre-annotated {len(results)} dialogues -> {out_path}\n"
        f"Flagged={n_flagged}, Clean={len(results) - n_flagged}, Errors={n_errors}, TotalTokens={total_tokens}\n"
        f"Human review sheet exported -> {md_path}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-annotate cleaned CSDS dialogues using DeepSeek.")
    parser.add_argument("--input", default="data/cleaned_public_70.jsonl")
    parser.add_argument("--rules", default="rules/rules.json")
    parser.add_argument("--output", default="data/pre_annotated_public_70.jsonl")
    parser.add_argument("--review-sheet", default="data/review_sheet_public_70.md")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick dry-run")
    args = parser.parse_args()
    return asyncio.run(run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())

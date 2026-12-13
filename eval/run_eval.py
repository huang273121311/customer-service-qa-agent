"""CLI runner to execute QC engines on an evaluation dataset and log results to docs/eval_log.md."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.metrics import evaluate_predictions
from src.engines.v1_baseline import build_v1_system_prompt, inspect_conversation_v1
from src.engines.v2_pipeline import DOMAINS, build_domain_prompts, inspect_conversation_v2
from src.engines.v3_calibrated import build_v3_domain_prompts, inspect_conversation_v3
from src.engines.v4_redteam import build_v4_domain_prompts, inspect_conversation_v4
from src.llm_client import LLMClient
from src.schemas import Conversation
from src.settings import load_model_settings


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def format_markdown_report(
    *,
    run_id: str,
    engine: str,
    dataset_path: str,
    model_name: str,
    metrics: dict[str, Any],
    raw_output_path: str,
) -> str:
    ov = metrics["overall_rule_level"]
    fpr = metrics["clean_session_fpr"]
    gr = metrics["evidence_grounding"]
    hr = metrics["human_review"]
    lat = metrics["latency_ms"]
    cost = metrics["cost_and_tokens"]
    sev = metrics["by_severity"]
    throughput = metrics.get("batch_throughput") or {}
    tp_str = (
        f"**{throughput['sessions_per_min']} 会话/分钟**（整批 {metrics['sample_count']} 条共耗时 {throughput['batch_elapsed_sec']}s）"
        if throughput
        else "N/A"
    )

    lines = [
        f"## 实验记录：`{run_id}`",
        "",
        f"- **引擎版本**：`{engine}`",
        f"- **模型**：`{model_name}`",
        f"- **评测集**：`{dataset_path}`（共 **{metrics['sample_count']}** 条会话）",
        f"- **原始运行日志**：`{raw_output_path}`",
        "",
        "### 核心指标汇总",
        "",
        "| 指标 | 数值 | 说明 |",
        "| :--- | :---: | :--- |",
        f"| 全量规则级 Precision | **{_fmt_pct(ov['precision'])}** | TP={ov['tp']}, FP={ov['fp']} |",
        f"| 全量规则级 Recall | **{_fmt_pct(ov['recall'])}** | TP={ov['tp']}, FN={ov['fn']} |",
        f"| 全量规则级 F1 | **{_fmt_pct(ov['f1'])}** | `conversation_id + rule_id` 精确匹配 |",
        f"| 合规会话误报率（FPR） | **{_fmt_pct(fpr['fpr'])}** | {fpr['clean_fp_sessions']} / {fpr['clean_sessions']} 条合规会话被误报 |",
        f"| 证据原文溯源一致率 | **{_fmt_pct(gr['grounding_rate'])}** | {gr['grounded_findings']} / {gr['total_predicted_findings']} 条命中（详情：{gr['breakdown']}） |",
        f"| 需人工复核会话占比（HITL） | **{_fmt_pct(hr['review_rate'])}** | {hr['review_sessions']} / {metrics['sample_count']} 条（阈值 `< {hr['confidence_threshold']}`，原因：{hr['reason_counts']}） |",
        f"| 端到端耗时 P50 / P95 | **{lat['p50']} ms / {lat['p95']} ms** | 单会话纯执行均值 {lat['mean']} ms（不含并发排队等待） |",
        f"| 整批吞吐量 | {tp_str} | 受 `Semaphore(5)` 限流控制 |",
        f"| 推理成本（元/千条会话） | **¥{cost['cost_per_1k_sessions_rmb']} / 千条** | 本次消耗 {cost['total_tokens']:,} tokens（in={cost['prompt_tokens']:,}, out={cost['completion_tokens']:,}，{cost['pricing_note']}） |",
        f"| 接口/解析异常数 | **{metrics['api_or_parse_errors']}** | API 超时或 JSON 解析失败 |",
        "",
        "### 分级指标（P0 / P1 / P2）",
        "",
        "| 级别 | TP | FP | FN | Precision | Recall | F1 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in ("P0", "P1", "P2"):
        c = sev[s]
        lines.append(
            f"| **{s}** | {c['tp']} | {c['fp']} | {c['fn']} | {_fmt_pct(c['precision'])} | {_fmt_pct(c['recall'])} | {_fmt_pct(c['f1'])} |"
        )

    subset_metrics = metrics.get("by_subset") or {}
    if len(subset_metrics) > 1:
        lines.extend(["", "### 分项子集指标（公开盲测 vs P0 对抗压测）", ""])
        lines.append("| 子集 | 样本数 | 规则级 Precision | 规则级 Recall | 规则级 F1 | P0 Recall | 合规会话 FPR | 溯源一致率 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sub_name, sm in subset_metrics.items():
            sov = sm["overall_rule_level"]
            sp0 = sm["by_severity"]["P0"]
            sfpr = sm["clean_session_fpr"]
            sgr = sm["evidence_grounding"]
            lines.append(
                f"| `{sub_name}` | {sm['sample_count']} | {_fmt_pct(sov['precision'])} | {_fmt_pct(sov['recall'])} | {_fmt_pct(sov['f1'])} | {_fmt_pct(sp0['recall'])} | {_fmt_pct(sfpr['fpr'])} | {_fmt_pct(sgr['grounding_rate'])} |"
            )

    lines.extend(["", "### 典型 Bad Cases（前 8 条）", ""])
    if not metrics["bad_cases"]:
        lines.append("- 本次运行无 Bad Case。")
    else:
        lines.append("| 类型 | 会话 ID | 规则 ID | 轮次 | 模型引文 / 原因 |")
        lines.append("| :---: | :--- | :--- | :--- | :--- |")
        for bc in metrics["bad_cases"][:8]:
            quote = str(bc.get("evidence_quote", "")).replace("|", "\\|").replace("\n", " ")[:70]
            extra = ""
            if bc["type"] == "EVIDENCE_MISMATCH":
                extra = f"（{bc.get('mismatch_reason')}）"
            elif bc["type"] == "FN" and bc.get("gold_reason"):
                extra = f"（漏检：{bc['gold_reason'][:30]}）"
            lines.append(
                f"| `{bc['type']}` | `{bc['conversation_id']}` | `{bc['rule_id']}` | `{bc.get('evidence_turn_id', '-')}` | {quote}{extra} |"
            )

    lines.append("\n---\n")
    return "\n".join(lines)


async def run_eval_async(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    records = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rules_path = Path(args.rules)
    settings = load_model_settings(profile=args.profile)

    batch_started = time.perf_counter()
    if args.engine == "v1":
        system_prompt = build_v1_system_prompt(rules_path)
        async with LLMClient(settings) as client:
            tasks = [
                inspect_conversation_v1(
                    client,
                    Conversation.model_validate(rec["conversation"]),
                    system_prompt,
                )
                for rec in records
            ]
            predictions = await asyncio.gather(*tasks)
    elif args.engine == "v2":
        domain_prompts = build_domain_prompts(rules_path)
        async with LLMClient(settings) as client:
            clients_by_domain = {d: client for d in DOMAINS}
            tasks = [
                inspect_conversation_v2(
                    clients_by_domain,
                    Conversation.model_validate(rec["conversation"]),
                    domain_prompts,
                    rules_path=rules_path,
                )
                for rec in records
            ]
            predictions = await asyncio.gather(*tasks)
    elif args.engine == "v3":
        domain_prompts = build_v3_domain_prompts(rules_path, Path(args.calibration))
        async with LLMClient(settings) as client:
            clients_by_domain = {d: client for d in DOMAINS}
            tasks = [
                inspect_conversation_v3(
                    clients_by_domain,
                    Conversation.model_validate(rec["conversation"]),
                    domain_prompts,
                    rules_path=rules_path,
                )
                for rec in records
            ]
            predictions = await asyncio.gather(*tasks)
    elif args.engine == "v4":
        domain_prompts = build_v4_domain_prompts(rules_path, Path(args.calibration))
        async with LLMClient(settings) as client:
            clients_by_domain = {d: client for d in DOMAINS}
            tasks = [
                inspect_conversation_v4(
                    clients_by_domain,
                    Conversation.model_validate(rec["conversation"]),
                    domain_prompts,
                    rules_path=rules_path,
                )
                for rec in records
            ]
            predictions = await asyncio.gather(*tasks)
    else:
        raise ValueError(f"Unsupported engine: {args.engine}")
    batch_elapsed_sec = round(time.perf_counter() - batch_started, 2)

    metrics = evaluate_predictions(
        records,
        predictions,
        confidence_threshold=args.confidence_threshold,
    )
    metrics["batch_throughput"] = {
        "batch_elapsed_sec": batch_elapsed_sec,
        "sessions_per_min": round(len(records) / (batch_elapsed_sec / 60.0), 1)
        if batch_elapsed_sec > 0
        else 0.0,
    }

    # Compute per-subset breakdown if dataset contains multiple splits (e.g. blind_public_35 + blind_adversarial_p0_20)
    subset_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        split_name = rec.get("meta", {}).get("split") or rec.get("meta", {}).get("subset_origin") or "all"
        subset_groups.setdefault(split_name, []).append(rec)
    if len(subset_groups) > 1:
        pred_map = {p["conversation_id"]: p for p in predictions}
        metrics["by_subset"] = {
            sub_name: evaluate_predictions(
                sub_recs,
                [pred_map[r["conversation"]["conversation_id"]] for r in sub_recs],
                confidence_threshold=args.confidence_threshold,
            )
            for sub_name, sub_recs in sorted(subset_groups.items())
        }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{args.engine}_{dataset_path.stem}_{ts}"
    runs_dir = Path("eval/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    raw_out_path = runs_dir / f"{run_id}.json"

    payload = {
        "run_id": run_id,
        "engine": args.engine,
        "model_name": settings.model_name,
        "dataset": str(dataset_path),
        "metrics": metrics,
        "predictions": predictions,
    }
    raw_out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_section = format_markdown_report(
        run_id=run_id,
        engine=args.engine,
        dataset_path=str(dataset_path),
        model_name=settings.model_name,
        metrics=metrics,
        raw_output_path=str(raw_out_path),
    )

    if args.append_log:
        log_path = Path("docs/eval_log.md")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if not log_path.exists():
            header = "# 客服全量质检 Agent — 自动化评测实验日志\n\n> 本日志记录 V1 / V2 / V3 每次真实评测运行的核心指标、耗时成本与典型 Bad Case，严禁手工篡改。\n\n---\n\n"
            log_path.write_text(header + md_section, encoding="utf-8")
        else:
            existing = log_path.read_text(encoding="utf-8")
            log_path.write_text(existing.rstrip() + "\n\n" + md_section, encoding="utf-8")

    ov = metrics["overall_rule_level"]
    fpr = metrics["clean_session_fpr"]
    gr = metrics["evidence_grounding"]
    hr = metrics["human_review"]
    lat = metrics["latency_ms"]
    cost = metrics["cost_and_tokens"]
    print(f"=== EVAL COMPLETE: {run_id} ===")
    print(f"Rule-level P={_fmt_pct(ov['precision'])} R={_fmt_pct(ov['recall'])} F1={_fmt_pct(ov['f1'])} (TP={ov['tp']} FP={ov['fp']} FN={ov['fn']})")
    print(f"Clean-session FPR={_fmt_pct(fpr['fpr'])} ({fpr['clean_fp_sessions']}/{fpr['clean_sessions']})")
    print(f"Evidence Grounding={_fmt_pct(gr['grounding_rate'])} ({gr['grounded_findings']}/{gr['total_predicted_findings']}) {gr['breakdown']}")
    print(f"Human Review Rate={_fmt_pct(hr['review_rate'])} ({hr['review_sessions']}/{metrics['sample_count']}) {hr['reason_counts']}")
    bt = metrics["batch_throughput"]
    print(
        f"Latency P50={lat['p50']}ms P95={lat['p95']}ms (true exec) | "
        f"Throughput={bt['sessions_per_min']} sessions/min ({bt['batch_elapsed_sec']}s) | "
        f"Cost=¥{cost['cost_per_1k_sessions_rmb']}/1k sessions ({cost['total_tokens']} tokens)"
    )
    print(f"Top FP rules: {metrics['top_fp_rules']}")
    print(f"Top FN rules: {metrics['top_fn_rules']}")
    print(f"Raw run saved -> {raw_out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run QC evaluation and log metrics.")
    parser.add_argument("--engine", default="v1", choices=["v1", "v2", "v3", "v4"])
    parser.add_argument("--dataset", default="data/dev.jsonl")
    parser.add_argument("--rules", default="rules/rules.json")
    parser.add_argument("--calibration", default="rules/calibration_cases.json")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--confidence-threshold", type=float, default=0.85)
    parser.add_argument("--append-log", action="store_true", help="Append summary to docs/eval_log.md")
    args = parser.parse_args()
    return asyncio.run(run_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())

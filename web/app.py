"""FastAPI backend for the HITL Review Workbench (Tab 1) and Live V3 Demo (Tab 2).

Run locally:
    .\\.venv\\Scripts\\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from eval.metrics import DEFAULT_INPUT_PRICE_PER_1M, DEFAULT_OUTPUT_PRICE_PER_1M
from src.engines.v2_pipeline import DOMAINS
from src.engines.v4_redteam import build_v4_domain_prompts, inspect_conversation_v4
from src.llm_client import LLMClient
from src.schemas import Conversation, Turn
from src.settings import load_model_settings

ROOT_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
RULES_PATH = ROOT_DIR / "rules" / "rules.json"
CALIBRATION_PATH = ROOT_DIR / "rules" / "calibration_cases.json"
REVIEWS_PATH = ROOT_DIR / "data" / "hitl_reviews.json"
CANDIDATES_PATH = ROOT_DIR / "data" / "hitl_feedback_candidates.jsonl"

DEFAULT_CONFIDENCE_THRESHOLD = 0.85

app = FastAPI(title="人机协同客服全量质检 Agent — 人工复核工作台")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory cache of loaded V3 run & conversations
_WORKBENCH_CACHE: dict[str, Any] = {}


def _find_latest_v3_blind_run() -> Path:
    env_run = os.environ.get("QC_EVAL_RUN_PATH")
    if env_run and Path(env_run).exists():
        return Path(env_run)
    runs_dir = ROOT_DIR / "eval" / "runs"
    candidates = sorted(runs_dir.glob("v3_blind_test_*.json"), reverse=True)
    if not candidates:
        candidates = sorted(runs_dir.glob("v3_*.json"), reverse=True)
    if not candidates:
        raise FileNotFoundError("No V3 evaluation run JSON found under eval/runs/")
    return candidates[0]


def _highest_severity(findings: list[dict[str, Any]]) -> str:
    sevs = {str(f.get("severity", "")) for f in findings}
    for s in ("P0", "P1", "P2"):
        if s in sevs:
            return s
    return "CLEAN"


def _compute_needs_review(pred: dict[str, Any], threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if pred.get("status") != "ok":
        reasons.append(str(pred.get("status", "error")))
    for f in pred.get("findings", []):
        if f.get("severity") == "P0":
            reasons.append("P0强制复核")
        if f.get("guardrail_flag") == "EVIDENCE_MISMATCH" or (
            isinstance(f.get("grounding"), dict) and not f["grounding"].get("grounded", True)
        ):
            reasons.append("溯源异常拦截")
        conf = f.get("confidence")
        if conf is not None and float(conf) < threshold:
            reasons.append(f"低置信(<{threshold})")
    unique_reasons = list(dict.fromkeys(reasons))
    return (len(unique_reasons) > 0), unique_reasons


def _load_workbench_data() -> dict[str, Any]:
    if _WORKBENCH_CACHE:
        return _WORKBENCH_CACHE

    run_path = _find_latest_v3_blind_run()
    run_data = json.loads(run_path.read_text(encoding="utf-8"))
    dataset_path = Path(run_data["dataset"])
    if not dataset_path.is_absolute():
        dataset_path = ROOT_DIR / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file referenced by run not found: {dataset_path}")

    conv_by_id: dict[str, dict[str, Any]] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cid = rec["conversation"]["conversation_id"]
        conv_by_id[cid] = rec["conversation"]
        meta_by_id[cid] = rec.get("meta", {})

    sessions: list[dict[str, Any]] = []
    for pred in run_data.get("predictions", []):
        cid = pred["conversation_id"]
        findings = pred.get("findings", [])
        needs_review, review_reasons = _compute_needs_review(pred)
        pred_meta = pred.get("meta") or {}
        sessions.append({
            "conversation_id": cid,
            "split": meta_by_id.get(cid, {}).get("split", "unknown"),
            "highest_severity": _highest_severity(findings),
            "needs_review": needs_review,
            "review_reasons": review_reasons,
            "findings": findings,
            "findings_count": len(findings),
            "rule_statuses": pred.get("rule_statuses") or {},
            "scene_gates": pred.get("scene_gates"),
            "suspected_hints": pred_meta.get("suspected_hints") or [],
            "suspected_hints_count": int(pred_meta.get("suspected_hints_count", 0)),
            "hints_dismissed_by_llm": int(pred_meta.get("hints_dismissed_by_llm", 0)),
            "latency_ms": pred.get("latency_ms", 0.0),
            "total_tokens": pred.get("total_tokens", 0),
            "conversation": conv_by_id.get(cid, {"conversation_id": cid, "turns": []}),
        })

    # Sort: P0 first, then needs_review, then P1, P2, CLEAN
    sev_order = {"P0": 0, "P1": 1, "P2": 2, "CLEAN": 3}
    sessions.sort(key=lambda s: (0 if s["needs_review"] else 1, sev_order[s["highest_severity"]], s["conversation_id"]))

    _WORKBENCH_CACHE["run_id"] = run_data.get("run_id", run_path.stem)
    _WORKBENCH_CACHE["model_name"] = run_data.get("model_name", "deepseek-chat")
    _WORKBENCH_CACHE["sessions"] = sessions
    _WORKBENCH_CACHE["sessions_by_id"] = {s["conversation_id"]: s for s in sessions}
    return _WORKBENCH_CACHE


def _load_reviews() -> dict[str, dict[str, Any]]:
    if not REVIEWS_PATH.exists():
        return {}
    try:
        return json.loads(REVIEWS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_reviews(reviews: dict[str, dict[str, Any]]) -> None:
    REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REVIEWS_PATH.write_text(json.dumps(reviews, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_candidates() -> list[dict[str, Any]]:
    if not CANDIDATES_PATH.exists():
        return []
    by_cid: dict[str, dict[str, Any]] = {}
    for line in CANDIDATES_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        cid = str(item.get("conversation_id", "")).strip()
        if cid:
            by_cid[cid] = item
    items = list(by_cid.values())
    items.sort(key=lambda x: str(x.get("queued_at_utc", "")), reverse=True)
    return items


def _save_candidates(items: list[dict[str, Any]]) -> None:
    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CANDIDATES_PATH.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _upsert_feedback_candidate(entry: dict[str, Any]) -> None:
    items = [c for c in _load_candidates() if c.get("conversation_id") != entry["conversation_id"]]
    items.insert(0, entry)
    _save_candidates(items)


def _remove_feedback_candidate(conversation_id: str) -> None:
    if not CANDIDATES_PATH.exists():
        return
    items = [c for c in _load_candidates() if c.get("conversation_id") != conversation_id]
    _save_candidates(items)


class ReviewRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    decision: Literal["CONFIRMED", "REJECTED"]
    error_tag: Literal["规则边界误判", "语境豁免漏判", "溯源偏差", "其他"] | None = None
    note: str = ""


class LiveInspectRequest(BaseModel):
    dialogue_text: str = Field(min_length=1)


def _parse_dialogue_text(raw_text: str) -> Conversation:
    """Parse pasted dialogue lines ('顾客：...' / '客服：...' / '机器人：...') into a Conversation."""
    lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
    turns: list[Turn] = []
    prefix_re = re.compile(r"^(顾客|客户|买家|用户|customer|Q|客服|人工客服|坐席|agent|A|机器人|bot)\s*[:：]\s*(.+)$", re.IGNORECASE)

    for idx, line in enumerate(lines, start=1):
        m = prefix_re.match(line)
        if m:
            role_raw = m.group(1).lower()
            text = m.group(2).strip()
            if role_raw in ("顾客", "客户", "买家", "用户", "customer", "q"):
                speaker = "customer"
            elif role_raw in ("机器人", "bot"):
                speaker = "bot"
            else:
                speaker = "agent"
        else:
            speaker = "customer" if idx % 2 == 1 else "agent"
            text = line
        turns.append(
            Turn(
                turn_id=f"live:{idx}",
                speaker=speaker,  # type: ignore[arg-type]
                timestamp=None,
                text=text,
                source_turn_ids=[f"live:r{idx}"],
            )
        )

    if not turns:
        raise ValueError("对话内容为空，请输入至少一条对话轮次。")
    return Conversation(conversation_id="live_demo", turns=turns)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/sessions")
async def list_sessions(
    severity: str = "ALL",
    review_filter: str = "ALL",
    hints_only: bool = False,
    status_filter: str = "ALL",
) -> dict[str, Any]:
    data = _load_workbench_data()
    reviews = _load_reviews()

    all_sessions = data["sessions"]
    filtered: list[dict[str, Any]] = []

    confirmed_cnt = 0
    rejected_cnt = 0
    pending_review_cnt = 0
    hints_total = 0
    hints_dismissed = 0
    error_tag_counts: Counter[str] = Counter()

    for s in all_sessions:
        cid = s["conversation_id"]
        rev = reviews.get(cid)
        rev_status = rev["decision"] if rev else "PENDING"

        hints_total += s["suspected_hints_count"]
        hints_dismissed += s["hints_dismissed_by_llm"]
        if rev_status == "CONFIRMED":
            confirmed_cnt += 1
        elif rev_status == "REJECTED":
            rejected_cnt += 1
            if rev and rev.get("error_tag"):
                error_tag_counts[rev["error_tag"]] += 1
        elif s["needs_review"]:
            pending_review_cnt += 1

        if severity != "ALL" and s["highest_severity"] != severity:
            continue
        if review_filter == "REVIEW_ONLY" and not s["needs_review"]:
            continue
        if review_filter == "AUTO_PASSED" and s["needs_review"]:
            continue
        if hints_only and s["suspected_hints_count"] == 0:
            continue
        if status_filter != "ALL" and rev_status != status_filter:
            continue

        filtered.append({
            **s,
            "review_status": rev_status,
            "review_record": rev,
        })

    candidate_count = len(_load_candidates())

    return {
        "run_id": data["run_id"],
        "model_name": data["model_name"],
        "stats": {
            "total_sessions": len(all_sessions),
            "needs_review_total": sum(1 for s in all_sessions if s["needs_review"]),
            "pending_review": pending_review_cnt,
            "confirmed": confirmed_cnt,
            "rejected": rejected_cnt,
            "hints_total": hints_total,
            "hints_dismissed": hints_dismissed,
            "candidate_pool_count": candidate_count,
            "error_tag_counts": dict(error_tag_counts),
        },
        "sessions": filtered,
    }


@app.get("/api/candidates")
async def list_candidates() -> dict[str, Any]:
    candidates = _load_candidates()
    return {
        "count": len(candidates),
        "file_path": "data/hitl_feedback_candidates.jsonl",
        "target_calibration_path": "rules/calibration_cases.json",
        "candidates": candidates,
    }


@app.post("/api/review")
async def submit_review(req: ReviewRequest) -> dict[str, Any]:
    data = _load_workbench_data()
    session = data["sessions_by_id"].get(req.conversation_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {req.conversation_id}")

    if req.decision == "REJECTED" and not req.error_tag:
        raise HTTPException(status_code=400, detail="驳回误报时必须选择错因标签（error_tag）。")

    now = datetime.now(timezone.utc).isoformat()
    record = {
        "conversation_id": req.conversation_id,
        "decision": req.decision,
        "error_tag": req.error_tag,
        "note": req.note.strip(),
        "reviewed_at_utc": now,
    }

    reviews = _load_reviews()
    reviews[req.conversation_id] = record
    _save_reviews(reviews)

    candidate_queued = False
    if req.decision == "REJECTED":
        # Anti-poisoning: NEVER overwrite rules/calibration_cases.json directly;
        # upsert by conversation_id into data/hitl_feedback_candidates.jsonl for PM abstraction.
        _upsert_feedback_candidate({
            "conversation_id": req.conversation_id,
            "decision": "REJECTED_FALSE_POSITIVE",
            "error_tag": req.error_tag,
            "reviewer_note": req.note.strip(),
            "model_findings": session["findings"],
            "suspected_hints": session["suspected_hints"],
            "status": "pending_pm_abstraction",
            "queued_at_utc": now,
        })
        candidate_queued = True
    else:
        # If previously rejected and now confirmed, remove from candidate pool to keep counts consistent
        _remove_feedback_candidate(req.conversation_id)

    return {
        "ok": True,
        "review": record,
        "candidate_queued": candidate_queued,
        "message": (
            "已驳回误报并写入待审候选池（data/hitl_feedback_candidates.jsonl），待 PM 脱敏抽象后合入反例库。"
            if candidate_queued
            else "已确认违规并持久化保存复核状态。"
        ),
    }


@app.post("/api/inspect")
async def live_inspect(req: LiveInspectRequest) -> dict[str, Any]:
    try:
        conv = _parse_dialogue_text(req.dialogue_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings = load_model_settings(profile="default")
    domain_prompts = build_v4_domain_prompts(RULES_PATH, CALIBRATION_PATH)

    async with LLMClient(settings) as client:
        clients_by_domain = {d: client for d in DOMAINS}
        pred = await inspect_conversation_v4(
            clients_by_domain,
            conv,
            domain_prompts,
            rules_path=RULES_PATH,
        )

    needs_review, review_reasons = _compute_needs_review(pred)
    prompt_tokens = int(pred.get("prompt_tokens", 0))
    completion_tokens = int(pred.get("completion_tokens", 0))
    single_cost_rmb = (
        (prompt_tokens / 1_000_000.0) * DEFAULT_INPUT_PRICE_PER_1M
        + (completion_tokens / 1_000_000.0) * DEFAULT_OUTPUT_PRICE_PER_1M
    )

    return {
        "ok": True,
        "engine": "v4_redteam",
        "model_name": settings.model_name,
        "conversation": conv.model_dump(mode="json"),
        "highest_severity": _highest_severity(pred.get("findings", [])),
        "needs_review": needs_review,
        "review_reasons": review_reasons,
        "findings": pred.get("findings", []),
        "rule_statuses": pred.get("rule_statuses") or {},
        "scene_gates": pred.get("scene_gates"),
        "meta": pred.get("meta") or {},
        "latency_ms": pred.get("latency_ms", 0.0),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": pred.get("total_tokens", 0),
        "single_cost_rmb": round(single_cost_rmb, 5),
        "cost_per_1k_rmb": round(single_cost_rmb * 1000.0, 2),
    }

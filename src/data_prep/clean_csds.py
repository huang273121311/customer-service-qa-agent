"""Clean and sample 70 real Chinese e-commerce after-sales conversations from EMNLP 2021 CSDS.

Source:
- CSDS: A Fine-Grained Chinese Dataset for Customer Service Dialogue Summarization (EMNLP 2021)
- Derived from real JD (京东) customer service multi-turn dialogues (JDDC)
- Official repo: https://github.com/xiaolinAndy/CSDS
- Paper: https://aclanthology.org/2021.emnlp-main.365/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from src.schemas import Conversation, Turn

# Regex to collapse spaces introduced by Chinese word segmentation in CSDS
_CJK_OR_PUNCT = r"[\u4e00-\u9fff，。！？；：、“”‘’（）【】《》、…—～·]"
_SPACE_BETWEEN_CJK = re.compile(rf"(?<={_CJK_OR_PUNCT})\s+(?={_CJK_OR_PUNCT})")
_SPACE_CJK_ASCII_L = re.compile(rf"(?<={_CJK_OR_PUNCT})\s+(?=[A-Za-z0-9%])")
_SPACE_CJK_ASCII_R = re.compile(rf"(?<=[A-Za-z0-9%])\s+(?={_CJK_OR_PUNCT})")

# Pure bot/auto-welcome patterns to mark as bot and strip if non-substantive
_BOT_PATTERNS = (
    "机器人",
    "智能客服",
    "正在为您转接人工",
    "转人工",
    "京东客服为您服务，请问有什么可以帮您",
    "欢迎咨询京东",
)

# After-sales / return-exchange / complaint keywords for domain-focused sampling
_AFTERSALES_KEYWORDS = (
    "退货",
    "退款",
    "换货",
    "售后",
    "物流",
    "快递",
    "发货",
    "签收",
    "破损",
    "坏了",
    "少件",
    "漏发",
    "发错",
    "质量",
    "维修",
    "保修",
    "保价",
    "差价",
    "运费",
    "发票",
    "投诉",
    "赔偿",
    "赔付",
    "订单",
    "取消",
)


def restore_chinese_text(text: str) -> str:
    """Remove word-segmentation spaces between Chinese characters and Chinese punctuation."""
    cleaned = text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Apply twice to catch overlapping single-char tokens
    for _ in range(2):
        cleaned = _SPACE_BETWEEN_CJK.sub("", cleaned)
        cleaned = _SPACE_CJK_ASCII_L.sub("", cleaned)
        cleaned = _SPACE_CJK_ASCII_R.sub("", cleaned)
    return cleaned.strip()


def is_bot_welcome(speaker: str, text: str, turn_index: int) -> bool:
    if speaker != "agent" or turn_index > 1:
        return False
    return any(pat in text for pat in _BOT_PATTERNS)


def clean_single_dialogue(raw_item: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one raw CSDS record into a cleaned Conversation with merged fragmented turns."""
    raw_id = str(raw_item.get("DialogueID", raw_item.get("Session_id", ""))).strip()
    conv_id = f"csds_{raw_id}"
    raw_dialogue = raw_item.get("Dialogue") or []
    if not raw_dialogue:
        return None

    # Step 1: Normalize speaker & text, assign raw turn_ids
    raw_turns: list[dict[str, Any]] = []
    for idx, utt in enumerate(raw_dialogue, start=1):
        raw_speaker = str(utt.get("speaker", "")).strip().upper()
        speaker = "customer" if raw_speaker == "Q" else "agent" if raw_speaker == "A" else None
        if speaker is None:
            continue
        text = restore_chinese_text(str(utt.get("utterance", "")))
        if not text:
            continue
        if is_bot_welcome(speaker, text, idx):
            speaker = "bot"
        raw_turns.append({
            "raw_turn_id": f"{conv_id}:r{idx}",
            "speaker": speaker,
            "text": text,
        })

    if not raw_turns:
        return None

    # Step 2: Strip leading bot auto-welcome only if followed by real conversation,
    # keeping track of whether the session had a bot handoff (useful for greeting exemption)
    had_bot_handoff = any(t["speaker"] == "bot" for t in raw_turns)

    # Step 3: Merge consecutive fragmented messages from the same speaker
    merged_turns: list[Turn] = []
    buffer_speaker: str | None = None
    buffer_texts: list[str] = []
    buffer_source_ids: list[str] = []

    def flush_buffer() -> None:
        nonlocal buffer_speaker, buffer_texts, buffer_source_ids
        if not buffer_speaker or not buffer_texts:
            return
        turn_seq = len(merged_turns) + 1
        merged_turns.append(
            Turn(
                turn_id=f"{conv_id}:{turn_seq}",
                speaker=buffer_speaker,  # type: ignore[arg-type]
                timestamp=None,  # CSDS has no timestamps; never synthesize fake timestamps
                text="\n".join(buffer_texts),
                source_turn_ids=list(buffer_source_ids),
            )
        )
        buffer_speaker = None
        buffer_texts = []
        buffer_source_ids = []

    for item in raw_turns:
        if item["speaker"] == buffer_speaker:
            buffer_texts.append(item["text"])
            buffer_source_ids.append(item["raw_turn_id"])
        else:
            flush_buffer()
            buffer_speaker = item["speaker"]
            buffer_texts = [item["text"]]
            buffer_source_ids = [item["raw_turn_id"]]
    flush_buffer()

    # Validate against strict Pydantic Conversation schema
    conv = Conversation(conversation_id=conv_id, turns=merged_turns)

    # Compute filtering metadata
    non_bot_turns = [t for t in conv.turns if t.speaker != "bot"]
    has_customer = any(t.speaker == "customer" for t in non_bot_turns)
    has_agent = any(t.speaker == "agent" for t in non_bot_turns)
    if len(non_bot_turns) < 3 or not (has_customer and has_agent):
        return None

    full_text = "\n".join(t.text for t in non_bot_turns)
    matched_keywords = sorted({kw for kw in _AFTERSALES_KEYWORDS if kw in full_text})

    return {
        "conversation": conv.model_dump(mode="json"),
        "meta": {
            "source": "CSDS (EMNLP 2021 / JDDC real JD e-commerce customer service)",
            "source_url": "https://github.com/xiaolinAndy/CSDS",
            "raw_dialogue_id": raw_id,
            "raw_turn_count": len(raw_turns),
            "merged_turn_count": len(conv.turns),
            "had_bot_handoff": had_bot_handoff,
            "aftersales_keywords": matched_keywords,
            "keyword_hits": len(matched_keywords),
            "subset_origin": "public_csds",
        },
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean and sample real CSDS dialogues.")
    parser.add_argument("--input", default="data/raw/csds_test.json", help="Path to raw CSDS JSON file")
    parser.add_argument("--output", default="data/cleaned_public_70.jsonl", help="Output JSONL path")
    parser.add_argument("--sample-size", type=int, default=70, help="Number of dialogues to sample")
    parser.add_argument("--min-turns", type=int, default=6, help="Minimum merged turns")
    parser.add_argument("--max-turns", type=int, default=25, help="Maximum merged turns")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Raw corpus file not found: {input_path}")

    raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    cleaned_records: list[dict[str, Any]] = []
    for item in raw_data:
        rec = clean_single_dialogue(item)
        if rec is None:
            continue
        n_turns = rec["meta"]["merged_turn_count"]
        if args.min_turns <= n_turns <= args.max_turns and rec["meta"]["keyword_hits"] >= 2:
            cleaned_records.append(rec)

    if len(cleaned_records) < args.sample_size:
        raise RuntimeError(
            f"Only {len(cleaned_records)} eligible dialogues found, fewer than requested {args.sample_size}"
        )

    rng = random.Random(args.seed)
    sampled = rng.sample(cleaned_records, args.sample_size)
    sampled.sort(key=lambda r: r["conversation"]["conversation_id"])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in sampled:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    avg_turns = sum(r["meta"]["merged_turn_count"] for r in sampled) / len(sampled)
    avg_raw_turns = sum(r["meta"]["raw_turn_count"] for r in sampled) / len(sampled)
    print(
        f"Cleaned {len(raw_data)} raw CSDS dialogues -> {len(cleaned_records)} eligible "
        f"(6-25 merged turns, >=2 after-sales keywords) -> sampled {len(sampled)} to {output_path}"
    )
    print(
        f"Stats: avg_raw_turns={avg_raw_turns:.1f}, avg_merged_turns={avg_turns:.1f}, "
        f"raw_sha256={sha256_file(input_path)[:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

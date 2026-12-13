"""Stratified split (35 Dev + 55 Blind) and SHA-256 external sealing to prevent data leakage.

Default layout (90 total):
- Dev Set (inside workspace): data/dev.jsonl -> 35 public CSDS dialogues
- Blind Test Set (OUTSIDE workspace): E:\\客服质检agent_blind_test\\blind_test.jsonl
    -> 35 public CSDS dialogues + 20 controlled P0 adversarial/gray-area dialogues = 55 total
- Manifest (inside workspace, NO dialogue text): docs/blind_set_manifest.json
    -> SHA-256 digest, sample counts, subset & severity summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_BLIND_PATH = Path(r"E:\客服质检agent_blind_test\blind_test.jsonl")
DEFAULT_MANIFEST_PATH = Path("docs/blind_set_manifest.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _highest_severity(rec: dict[str, Any]) -> str:
    sevs = {f.get("severity") for f in rec.get("gold_findings", [])}
    for s in ("P0", "P1", "P2"):
        if s in sevs:
            return s
    return "CLEAN"


def stratified_split(
    public_records: list[dict[str, Any]],
    dev_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split public records into dev and blind subsets preserving severity distribution."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in public_records:
        key = _highest_severity(rec)
        buckets.setdefault(key, []).append(rec)

    dev: list[dict[str, Any]] = []
    blind: list[dict[str, Any]] = []
    ratio = dev_size / len(public_records)

    for key in sorted(buckets):
        items = list(buckets[key])
        rng.shuffle(items)
        n_dev = round(len(items) * ratio)
        dev.extend(items[:n_dev])
        blind.extend(items[n_dev:])

    # Adjust rounding drift to hit exact dev_size
    while len(dev) > dev_size:
        blind.append(dev.pop())
    while len(dev) < dev_size and blind:
        dev.append(blind.pop())

    dev.sort(key=lambda r: r["conversation"]["conversation_id"])
    blind.sort(key=lambda r: r["conversation"]["conversation_id"])
    return dev, blind


def verify_sealed_blind_set(blind_path: Path, manifest_path: Path) -> int:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not blind_path.exists():
        raise FileNotFoundError(f"Blind set file not found: {blind_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["sha256"]
    actual = sha256_file(blind_path)
    if actual != expected:
        print(f"SHA-256 MISMATCH!\n  expected: {expected}\n  actual:   {actual}")
        return 1
    print(f"SHA-256 VERIFIED OK ({actual[:16]}...) for {blind_path} ({manifest['total_blind_samples']} samples)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Split 90 labeled dialogues and seal blind set with SHA-256.")
    parser.add_argument("--public-input", default="data/pre_annotated_public_70.jsonl")
    parser.add_argument("--adversarial-input", default="data/adversarial_20_draft.jsonl")
    parser.add_argument("--dev-output", default="data/dev.jsonl")
    parser.add_argument("--blind-output", default=str(DEFAULT_BLIND_PATH))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--dev-size", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--confirm-reviewed",
        action="store_true",
        help="Confirm PM has reviewed labels before sealing the blind set.",
    )
    parser.add_argument("--verify", action="store_true", help="Verify sealed blind set SHA-256 against manifest.")
    args = parser.parse_args()

    blind_path = Path(args.blind_output)
    manifest_path = Path(args.manifest)

    if args.verify:
        return verify_sealed_blind_set(blind_path, manifest_path)

    if not args.confirm_reviewed:
        parser.exit(
            2,
            "Refusing to seal unreviewed drafts. After PM review, re-run with --confirm-reviewed.\n",
        )

    public_records = load_jsonl(Path(args.public_input))
    adv_records = load_jsonl(Path(args.adversarial_input))

    dev_records, blind_public = stratified_split(public_records, dev_size=args.dev_size, seed=args.seed)
    for rec in dev_records:
        rec["meta"] = {**rec.get("meta", {}), "split": "dev_public_35"}
    for rec in blind_public:
        rec["meta"] = {**rec.get("meta", {}), "split": "blind_public_35"}
    for rec in adv_records:
        rec["meta"] = {**rec.get("meta", {}), "split": "blind_adversarial_p0_20"}

    blind_all = blind_public + adv_records

    dev_path = Path(args.dev_output)
    write_jsonl(dev_path, dev_records)
    write_jsonl(blind_path, blind_all)

    blind_hash = sha256_file(blind_path)
    dev_hash = sha256_file(dev_path)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "blind_file_path": str(blind_path),
        "sha256": blind_hash,
        "dev_file_path": str(dev_path),
        "dev_sha256": dev_hash,
        "total_samples": len(dev_records) + len(blind_all),
        "total_dev_samples": len(dev_records),
        "total_blind_samples": len(blind_all),
        "blind_subset_breakdown": {
            "blind_public_35": len(blind_public),
            "blind_adversarial_p0_20": len(adv_records),
        },
        "dev_severity_distribution": dict(Counter(_highest_severity(r) for r in dev_records)),
        "blind_severity_distribution": dict(Counter(_highest_severity(r) for r in blind_all)),
        "note": "No raw dialogue text is stored in this manifest. Keep blind_file_path sealed until Step 4 final exam.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Split complete: Dev={len(dev_records)} -> {dev_path}")
    print(f"Blind set SEALED outside workspace: Blind={len(blind_all)} -> {blind_path}")
    print(f"Blind SHA-256: {blind_hash}")
    print(f"Manifest saved -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Rescore saved final answers against annotations without loading a model.

Inputs are never overwritten. Stored correctness flags and category names are
not trusted; references, options and categories come from the dataset adapter.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.factory import build_dataset
from evaluation.metrics import build_scorer
from gazeearth.config import load_config
from gazeearth.json_utils import clean_short_answer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_predictions(config, predictions_path, *, allow_subset=False):
    dataset_config = config["dataset"]
    samples = list(build_dataset(dataset_config["name"], dataset_config["annotation_path"], dataset_config["root"]))
    if not samples:
        raise ValueError("Empty annotation dataset")
    scorer, protocol = build_scorer(dataset_config["name"])
    rows = read_rows(predictions_path)
    if not rows:
        raise ValueError("Empty predictions")
    positions_by_id = defaultdict(list)
    for pos, sample in enumerate(samples):
        positions_by_id[sample.sample_id].append(pos)
    seen = set()
    counts = defaultdict(Counter)
    spatial_counts = defaultdict(Counter)
    details = []
    diagnostics = Counter()
    for row in rows:
        sid = str(row["sample_id"]) if "sample_id" in row else None
        if "dataset_position" in row:
            pos = row["dataset_position"]
            if isinstance(pos, bool) or not isinstance(pos, int) or not 0 <= pos < len(samples):
                raise ValueError(f"Invalid original dataset_position for {sid}")
        else:
            if sid is None:
                raise ValueError("Prediction requires sample_id or original dataset_position")
            matches = positions_by_id[sid]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous sample_id: {sid}")
            pos = matches[0]
        sample = samples[pos]
        if (sid is not None and sid != sample.sample_id) or pos in seen:
            raise ValueError(f"Duplicate or misaligned prediction: {sid}, position={pos}")
        sid = sample.sample_id
        seen.add(pos)
        for key, expected in (("question", sample.question), ("prompt_question", sample.prompt_question),
                              ("gt", sample.answer), ("options", sample.options)):
            if key in row and row[key] != expected:
                raise ValueError(f"Prediction/annotation mismatch for {sid}: {key}")
        if "question" not in row and "prompt_question" not in row:
            raise ValueError(f"Prediction requires question or prompt_question for alignment: {sid}")
        answer = row.get("answer")
        if not isinstance(answer, str):
            raise ValueError(f"Missing final answer string: {sid}; empty strings must be explicit")
        raw = row.get("raw_answer")
        if raw is not None:
            if not isinstance(raw, str) or clean_short_answer(raw) != answer:
                raise ValueError(f"Stored final answer differs from raw extraction: {sid}")
            diagnostics["raw_answer_checked"] += 1
            diagnostics["missing_closed_answer_tag"] += int(not re.search(r"</answer>", raw, re.I))
        else:
            diagnostics["raw_answer_unavailable"] += 1
        diagnostics["empty_final_answer"] += int(not answer.strip())
        correct, method = scorer(answer, sample)
        for group in {"all", sample.category}:
            counts[group].update(correct=int(correct), total=1)
        level = sample.metadata.get("spatial_level")
        if level:
            spatial_counts[level].update(correct=int(correct), total=1)
        details.append({"sample_id": sid, "dataset_position": pos, "category": sample.category,
                        "answer": answer, "correct": bool(correct), "match_method": method})
    if not allow_subset and len(seen) != len(samples):
        raise ValueError(f"Expected all {len(samples)} questions, received {len(seen)}; use --allow-subset explicitly")

    def scores(groups):
        return {key: dict(value, accuracy_percent=100*value["correct"]/value["total"])
                for key, value in groups.items()}

    return {
        "dataset": dataset_config["name"], "scoring_protocol": protocol,
        "aggregation": "question_micro", "input_field": "answer",
        "dataset_size": len(samples), "n_evaluated": len(rows),
        "is_subset": len(rows) != len(samples), "n_missing": len(samples)-len(rows),
        "scores": scores(counts), "acc_by_spatial_level": scores(spatial_counts),
        "diagnostics": dict(diagnostics),
        "annotation_sha256": sha(dataset_config["annotation_path"]),
        "predictions_sha256": sha(predictions_path),
        "scorer_source_sha256": {name: sha(ROOT/"evaluation"/name) for name in ("metrics.py", "mme_official.py")},
        "per_question": sorted(details, key=lambda row: row["dataset_position"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Existing dataset configuration; model is not loaded")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True, help="New JSON report; existing files are never replaced")
    parser.add_argument("--allow-subset", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("--output already exists; choose a new report path")
    result = score_predictions(load_config(args.config), args.predictions, allow_subset=args.allow_subset)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "per_question"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

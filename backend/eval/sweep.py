#!/usr/bin/env python3
"""
Fit the attention thresholds against per-frame ground-truth labels.

    python eval/sweep.py eval/out/lesson1.jsonl annotations/lesson1.csv \
        --out eval/configs/tuned.yaml

Replays the extract cache through every candidate threshold set and keeps the
one with the best binary F1 (attentive vs off-task) from eval/metrics.Scorer —
the same headline number run_eval.py reports.

This is the finer of the two fitters. tune_from_feedback.py is the coarse
teacher-rating version; they share the search grid in eval/tuning.py.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                                   # noqa: E402
from app.pipeline.engagement_engine import AttentionConfig        # noqa: E402
from eval.run_eval import Record, load_seat_references, score_records                   # noqa: E402
from eval.tuning import candidate_configs                       # noqa: E402

# Only these fields change a per-frame prediction. desk_work_weight and
# on_task_floor act on windowed ratios, which the per-frame Scorer never reads,
# so fitting them here would emit arbitrary values into the tuned config.
SCORE_FIELDS: tuple[str, ...] = ("yaw_enter_deg", "yaw_exit_deg", "desk_work_pitch_deg")


def _objective(report: dict, metric: str) -> float:
    """Higher is better; a metric the clip cannot compute scores worst."""
    value = report.get("overall", {}).get(metric)
    return value if value is not None else -1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jsonl", help="extract cache from run_eval.py")
    parser.add_argument("annotations", help="ground-truth annotations.csv (kept for provenance)")
    parser.add_argument("--calibrate", choices=("video-start", "oracle"), default="video-start")
    parser.add_argument("--references-from",
                        help="cache from another clip of the same session; takes per-seat "
                             "references from its on_board frames (overrides --calibrate)")
    parser.add_argument("--reference-label", default="on_board")
    parser.add_argument("--metric", choices=("mcc", "balanced_accuracy", "binary_f1"),
                        default="mcc",
                        help="objective to maximise (default: mcc). binary_f1 only "
                             "scores the attentive class, so on a clip with few off-task "
                             "rows it rewards a model that never flags anyone")
    parser.add_argument("--out", help="write the winning fields here as YAML")
    parser.add_argument("--report", help="write the full before/after JSON here")
    args = parser.parse_args()

    records = [Record.from_json(line) for line in open(args.jsonl, encoding="utf-8")]
    if not records:
        raise SystemExit(f"empty cache: {args.jsonl}")

    seat_references = None
    if args.references_from:
        seat_references = load_seat_references(args.references_from, args.reference_label)
        if not seat_references:
            raise SystemExit(f"no {args.reference_label!r} samples in {args.references_from}")
    calibration = "shared-references" if seat_references else args.calibrate

    base = AttentionConfig.from_settings(settings)
    base_report = score_records(records, base, args.calibrate, base.calibration_seconds, seat_references)
    base_f1 = _objective(base_report, args.metric)

    best_config, best_report, best_f1 = base, base_report, base_f1
    considered = 1
    for candidate in candidate_configs(base, fields=SCORE_FIELDS):
        considered += 1
        report = score_records(records, candidate, args.calibrate, candidate.calibration_seconds, seat_references)
        f1 = _objective(report, args.metric)
        if f1 > best_f1:
            best_config, best_report, best_f1 = candidate, report, f1

    overrides = {f: getattr(best_config, f) for f in SCORE_FIELDS}
    summary = {
        "considered_configs": considered,
        "calibration": calibration,
        "annotations": args.annotations,
        "metric": args.metric,
        "baseline": {
            "binary_f1": base_report["overall"].get("binary_f1"),
            "balanced_accuracy": base_report["overall"].get("balanced_accuracy"),
            "mcc": base_report["overall"].get("mcc"),
            "accuracy": base_report["overall"].get("accuracy"),
        },
        "tuned": {
            "binary_f1": best_report["overall"].get("binary_f1"),
            "balanced_accuracy": best_report["overall"].get("balanced_accuracy"),
            "mcc": best_report["overall"].get("mcc"),
            "accuracy": best_report["overall"].get("accuracy"),
        },
        "overrides": overrides,
        "unchanged": best_config == base,
    }

    print(json.dumps(summary, indent=2))
    if summary["unchanged"]:
        print(f"\n[sweep] no grid config beat the baseline {args.metric} — thresholds left as they are")

    if args.out:
        import yaml
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# Generated by eval/sweep.py — per-frame ground-truth labels.\n")
            fh.write(f"# baseline {args.metric} {base_f1:.4f} -> tuned {best_f1:.4f}\n")
            yaml.safe_dump(overrides, fh, sort_keys=True)
        print(f"[sweep] overrides -> {args.out}")
    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({**summary, "baseline_full": base_report, "tuned_full": best_report}, fh, indent=2)
        print(f"[sweep] report -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

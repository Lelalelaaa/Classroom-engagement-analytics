from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine
from app.pipeline.head_pose import HeadPose
from eval.run_eval import (
    Record, _apply_seat_references, load_seat_references, score_records,
)


def _record(**overrides):
    values = dict(
        frame_idx=0, t=0.0, track_id=1, bbox=[0, 0, 10, 10], face_px=60,
        pose=[0.0, 0.0, 0.0], gaze=None, truth=None, student_id=None,
        row=None, detected=True,
    )
    values.update(overrides)
    return Record(**values)


def _write(path, records):
    path.write_text("\n".join(r.to_json() for r in records) + "\n", encoding="utf-8")


def test_seat_references_use_board_samples_per_seat(tmp_path):
    cache = tmp_path / "refs.jsonl"
    _write(cache, [
        _record(t=0.0, student_id="s1", truth="on_board", pose=[10, -5, 0]),
        _record(t=0.5, student_id="s1", truth="on_board", pose=[12, -7, 0]),
        _record(t=1.0, student_id="s1", truth="on_board", pose=[14, -9, 0]),
        _record(t=0.0, student_id="s2", truth="on_board", pose=[-4, 2, 0]),
        _record(t=0.5, student_id="s2", truth="on_board", pose=[-6, 4, 0]),
        _record(t=1.0, student_id="s2", truth="on_board", pose=[-8, 6, 0]),
        # desk work must never define "looking at the board"
        _record(t=0.0, student_id="s3", truth="desk_work", pose=[0, 40, 0]),
        _record(t=0.5, student_id="s3", truth="desk_work", pose=[0, 42, 0]),
        _record(t=1.0, student_id="s3", truth="desk_work", pose=[0, 44, 0]),
        # fewer than three samples is not a reference
        _record(t=0.0, student_id="s4", truth="on_board", pose=[1, 1, 0]),
        # an undetected row carries the annotation but no pose
        _record(t=0.0, student_id="s5", truth="on_board", pose=None, detected=False),
    ])

    references = load_seat_references(str(cache))

    assert set(references) == {"s1", "s2"}
    assert references["s1"] == HeadPose(yaw=12, pitch=-7, roll=0)
    assert references["s2"] == HeadPose(yaw=-6, pitch=4, roll=0)


def test_seat_references_attach_by_majority_seat():
    records = [
        _record(track_id=7, student_id="s2"),
        _record(track_id=7, student_id="s2"),
        _record(track_id=7, student_id="s1"),   # one noisy match
        _record(track_id=8, student_id="s9"),   # seat has no reference
    ]
    references = {"s1": HeadPose(1, 2, 0), "s2": HeadPose(3, 4, 0)}
    engine = AttentionEngine(AttentionConfig())

    _apply_seat_references(engine, records, references)

    assert engine.students[7].reference == references["s2"]
    assert 8 not in engine.students


def test_score_records_reports_shared_reference_mode():
    records = [
        _record(frame_idx=0, t=0.0, track_id=1, student_id="s1",
                truth="on_board", pose=[0, 0, 0]),
        _record(frame_idx=1, t=0.5, track_id=1, student_id="s1",
                truth="on_board", pose=[1, 1, 0]),
    ]

    report = score_records(
        records, AttentionConfig(), "video-start", 5.0,
        {"s1": HeadPose(0, 0, 0)},
    )

    assert report["calibration"] == "shared-references"
    assert report["overall"]["n_scored"] == 2

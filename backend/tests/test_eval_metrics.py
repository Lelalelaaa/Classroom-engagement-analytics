from eval.metrics import Case, Scorer


def _report(pairs):
    scorer = Scorer()
    for truth, predicted in pairs:
        scorer.add(truth, predicted, size_px=80, row=1, detected=True)
    return scorer.report()["overall"]


def test_balanced_metrics_are_perfect_for_perfect_calls():
    report = _report([
        ("on_task", "on_task"),
        ("desk_work", "desk_work"),
        ("off_task", "off_task"),
    ])

    assert report["accuracy"] == 1.0
    assert report["balanced_accuracy"] == 1.0
    assert report["mcc"] == 1.0
    assert report["off_task_recall"] == 1.0


def test_always_attentive_scores_deceptive_f1_but_no_mcc():
    # 3 on-task to 1 off-task is the shape of IMG_6585: F1 stays high for a
    # model that never flags anyone, which is why MCC is reported alongside.
    report = _report([
        ("on_task", "on_task"),
        ("on_task", "on_task"),
        ("desk_work", "on_task"),
        ("off_task", "on_task"),
    ])

    assert report["binary_f1"] > 0.85
    assert report["off_task_recall"] == 0.0
    assert report["balanced_accuracy"] == 0.5
    assert report["mcc"] is None   # predicted no negatives at all


def test_off_task_precision_and_recall_are_reported():
    # truth: two attentive, two off-task; calls: one of each right, one of each wrong
    report = _report([
        ("on_task", "on_task"),
        ("on_task", "off_task"),
        ("off_task", "on_task"),
        ("off_task", "off_task"),
    ])

    assert report["off_task_precision"] == 0.5
    assert report["off_task_recall"] == 0.5
    assert report["balanced_accuracy"] == 0.5
    assert report["mcc"] == 0.0
    assert report["confusion"] == {
        "on_task": {"on_task": 1, "off_task": 1},
        "off_task": {"on_task": 1, "off_task": 1},
    }


def test_undetected_students_do_not_enter_the_classification():
    scorer = Scorer()
    scorer.add("on_task", None, size_px=10, row=1, detected=False)
    scorer.add("off_task", "off_task", size_px=80, row=1, detected=True)

    report = scorer.report()

    assert report["detection_recall"] == 0.5
    assert report["overall"]["n_scored"] == 1
    assert report["overall"]["accuracy"] == 1.0

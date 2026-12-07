import pytest

from eval.metrics import Scorer


def test_per_label_metrics_and_full_confusion():
    scorer = Scorer()
    # on_task: 2 correct, 1 predicted desk_work
    scorer.add("on_task", "on_task", 50, 1, True)
    scorer.add("on_task", "on_task", 50, 1, True)
    scorer.add("on_task", "desk_work", 50, 1, True)
    # desk_work: 1 correct, 1 predicted on_task, 1 unknown
    scorer.add("desk_work", "desk_work", 50, 1, True)
    scorer.add("desk_work", "on_task", 50, 1, True)
    scorer.add("desk_work", "unknown", 50, 1, True)
    # off_task: 1 correct, 1 predicted on_task, 1 undetected
    scorer.add("off_task", "off_task", 50, 1, True)
    scorer.add("off_task", "on_task", 50, 1, True)
    scorer.add("off_task", None, 50, 1, False)

    overall = scorer.report()["overall"]
    assert overall["n_total"] == 9
    assert overall["n_scored"] == 7
    assert overall["n_unknown"] == 1
    assert overall["n_undetected"] == 1
    assert overall["accuracy"] == pytest.approx(4 / 7, abs=1e-4)
    assert overall["accuracy_all"] == pytest.approx(4 / 9, abs=1e-4)

    on_task = overall["per_label"]["on_task"]
    assert on_task["support"] == 3
    assert on_task["tp"] == 2
    assert on_task["fp"] == 2
    assert on_task["precision"] == pytest.approx(0.5, abs=1e-4)
    assert on_task["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert on_task["recall_all"] == pytest.approx(2 / 3, abs=1e-4)
    assert on_task["dropout_rate"] == 0.0

    desk_work = overall["per_label"]["desk_work"]
    assert desk_work["support"] == 3
    assert desk_work["scored"] == 2
    assert desk_work["unknown_count"] == 1
    assert desk_work["dropout_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert desk_work["precision"] == pytest.approx(0.5, abs=1e-4)
    assert desk_work["recall"] == pytest.approx(0.5, abs=1e-4)
    assert desk_work["recall_all"] == pytest.approx(1 / 3, abs=1e-4)
    assert desk_work["f1"] == pytest.approx(0.5, abs=1e-4)
    assert desk_work["f1_all"] == pytest.approx(0.4, abs=1e-4)

    off_task = overall["per_label"]["off_task"]
    assert off_task["undetected_count"] == 1
    assert off_task["dropout_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert off_task["precision"] == pytest.approx(1.0, abs=1e-4)
    assert off_task["recall"] == pytest.approx(0.5, abs=1e-4)
    assert off_task["recall_all"] == pytest.approx(1 / 3, abs=1e-4)

    # Binary attentive (on_task+desk_work) vs off_task:
    # scored attentive truth=5 (all 5 predicted attentive -> tp=5, fn=0)
    # scored off_task truth=2 (1 predicted off_task -> tn=1, 1 predicted on_task -> fp=1)
    assert overall["off_task_precision"] == pytest.approx(1.0, abs=1e-4)
    assert overall["off_task_recall"] == pytest.approx(0.5, abs=1e-4)
    assert overall["balanced_accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert overall["mcc"] == pytest.approx((5 * 1 - 1 * 0) / ((6 * 5 * 2 * 1) ** 0.5), abs=1e-4)

    assert overall["macro_f1"] == pytest.approx((on_task["f1"] + desk_work["f1"] + off_task["f1"]) / 3, abs=1e-3)
    assert overall["macro_f1_all"] == pytest.approx(
        (on_task["f1_all"] + desk_work["f1_all"] + off_task["f1_all"]) / 3, abs=1e-3
    )

    cf = overall["confusion_full"]
    assert cf["desk_work"]["unknown"] == 1
    assert cf["off_task"]["undetected"] == 1


def test_unpredicted_label_and_all_unknown_edge_cases():
    scorer = Scorer()
    scorer.add("on_task", "unknown", 40, 1, True)
    scorer.add("off_task", None, 40, 1, False)

    overall = scorer.report()["overall"]
    assert overall["n_scored"] == 0
    assert overall["accuracy"] is None
    assert overall["accuracy_all"] == 0.0
    assert overall["binary_f1"] is None
    assert overall["mcc"] is None
    assert overall["per_label"]["on_task"]["precision"] is None
    assert overall["per_label"]["on_task"]["f1"] is None
    assert overall["per_label"]["on_task"]["dropout_rate"] == 1.0

    # Add one scored case where off_task is never predicted
    scorer.add("on_task", "on_task", 50, 1, True)
    overall2 = scorer.report()["overall"]
    assert overall2["per_label"]["off_task"]["precision"] is None
    assert overall2["per_label"]["off_task"]["f1"] is None
    assert overall2["per_label"]["off_task"]["recall_all"] == 0.0
    assert "probabilistic" not in overall2


def test_cohen_kappa_and_probabilistic_metrics_perfect_and_uniform():
    scorer = Scorer()
    for lbl in ("on_task", "desk_work", "off_task", "on_task"):
        p = {c: (1.0 if c == lbl else 0.0) for c in ("on_task", "desk_work", "off_task")}
        scorer.add(lbl, lbl, 60, 1, True, probs=p)

    ov = scorer.report()["overall"]
    assert ov["cohen_kappa"] == 1.0
    prob = ov["probabilistic"]
    assert prob["log_loss"] == pytest.approx(0.0, abs=1e-6)
    assert prob["brier_score"] == pytest.approx(0.0, abs=1e-6)
    assert prob["ece"] == pytest.approx(0.0, abs=1e-6)
    assert prob["macro_roc_auc"] == pytest.approx(1.0, abs=1e-6)
    assert prob["macro_pr_auc"] == pytest.approx(1.0, abs=1e-6)
    assert prob["binary_roc_auc"] == pytest.approx(1.0, abs=1e-6)

    # Uniform probs (0.333 each) -> ROC-AUC with all ties = 0.5, high NLL = ln(3)
    scorer_u = Scorer()
    uni = {"on_task": 1 / 3, "desk_work": 1 / 3, "off_task": 1 / 3}
    for lbl in ("on_task", "desk_work", "off_task"):
        scorer_u.add(lbl, "on_task", 60, 1, True, probs=uni)
    ov_u = scorer_u.report()["overall"]
    assert ov_u["cohen_kappa"] == 0.0
    pu = ov_u["probabilistic"]
    assert pu["log_loss"] == pytest.approx(1.0986, abs=1e-3)
    assert pu["macro_roc_auc"] == pytest.approx(0.5, abs=1e-4)
    assert pu["binary_roc_auc"] == pytest.approx(0.5, abs=1e-4)


def test_miscalibrated_probs_ece():
    scorer = Scorer()
    # Confident 0.9 predictions that are wrong 50% of the time -> ECE ~ 0.40
    scorer.add("on_task", "on_task", 60, 1, True, probs={"on_task": 0.9, "desk_work": 0.05, "off_task": 0.05})
    scorer.add("desk_work", "on_task", 60, 1, True, probs={"on_task": 0.9, "desk_work": 0.05, "off_task": 0.05})
    scorer.add("off_task", "off_task", 60, 1, True, probs={"on_task": 0.05, "desk_work": 0.05, "off_task": 0.9})
    scorer.add("desk_work", "off_task", 60, 1, True, probs={"on_task": 0.05, "desk_work": 0.05, "off_task": 0.9})

    prob = scorer.report()["overall"]["probabilistic"]
    assert prob["ece"] == pytest.approx(0.4, abs=1e-4)
    assert prob["mce"] == pytest.approx(0.4, abs=1e-4)
    assert prob["brier_score"] > 0.4


def test_probabilistic_diagnostics_aurc_mce_and_nll_decomposition():
    # Perfect predictions: zero error NLL, zero AURC, zero MCE, worst_class_f1 == 1.0
    sc_perf = Scorer()
    for lbl in ("on_task", "desk_work", "off_task", "on_task", "desk_work"):
        p = {c: (1.0 if c == lbl else 0.0) for c in ("on_task", "desk_work", "off_task")}
        sc_perf.add(lbl, lbl, 60, 1, True, probs=p)
    ov_p = sc_perf.report()["overall"]
    pr_p = ov_p["probabilistic"]
    assert ov_p["worst_class_f1"] == 1.0
    assert pr_p["aurc"] == pytest.approx(0.0, abs=1e-6)
    assert pr_p["mce"] == pytest.approx(0.0, abs=1e-6)
    assert pr_p["acc_at_95_cov"] == pytest.approx(1.0, abs=1e-6)
    assert pr_p["acc_at_90_cov"] == pytest.approx(1.0, abs=1e-6)
    assert pr_p["nll_error"] == pytest.approx(0.0, abs=1e-6)
    assert pr_p["top5_nll_share"] == pytest.approx(0.0, abs=1e-6)

    # Mixed correct + miscalibrated error predictions
    sc_mix = Scorer()
    sc_mix.add("on_task", "on_task", 60, 1, True, probs={"on_task": 0.9, "desk_work": 0.05, "off_task": 0.05})
    sc_mix.add("desk_work", "on_task", 60, 1, True, probs={"on_task": 0.9, "desk_work": 0.05, "off_task": 0.05})
    sc_mix.add("off_task", "off_task", 60, 1, True, probs={"on_task": 0.05, "desk_work": 0.05, "off_task": 0.9})
    sc_mix.add("desk_work", "off_task", 60, 1, True, probs={"on_task": 0.05, "desk_work": 0.05, "off_task": 0.9})
    pr_m = sc_mix.report()["overall"]["probabilistic"]
    assert pr_m["mce"] == pytest.approx(0.4, abs=1e-4)
    assert pr_m["nll_error"] > pr_m["nll_correct"]
    assert pr_m["nll_correct"] + pr_m["nll_error"] == pytest.approx(pr_m["log_loss"], abs=1e-3)
    assert 0.0 <= pr_m["top5_nll_share"] <= 1.0
    assert pr_m["aurc"] > 0.0
    assert set(pr_m["per_class_brier"]) == {"on_task", "desk_work", "off_task"}


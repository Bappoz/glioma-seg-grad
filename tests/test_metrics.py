"""
Testes de métricas: Dice/IoU/HD95 de segmentação, ROC/AUC e calibração
(ECE/Brier/reliability) da graduação. CPU, rápido.
"""
import numpy as np
import torch

from src.metrics import (seg_scores, seg_scores_hd95, grade_roc_auc,
                         expected_calibration_error, brier_score, grade_report,
                         reliability_bins, aggregate_grade_by_patient,
                         grade_scores_by_patient)


def test_seg_scores_and_hd95():
    pred = torch.zeros(1, 16, 16, dtype=torch.long); pred[0, 4:10, 4:10] = 3
    tgt = torch.zeros(1, 16, 16, dtype=torch.long); tgt[0, 4:10, 4:10] = 3
    sc = seg_scores(pred, tgt)
    assert sc["dice_ET"] > 0.99 and sc["dice_WT"] > 0.99
    hd = seg_scores_hd95(pred, tgt)
    assert hd["hd95_ET"] < 1.0                             # bordas coincidem
    # HD95 nan quando GT vazio p/ a sub-região
    empty = torch.zeros(1, 16, 16, dtype=torch.long)
    assert np.isnan(seg_scores_hd95(pred, empty)["hd95_ET"])


def test_calibration_metrics():
    y = torch.randint(0, 2, (200,))
    logits = torch.stack([torch.where(y == 0, 3.0, -2.0),
                          torch.where(y == 1, 3.0, -2.0)], 1) + torch.randn(200, 2) * 0.5
    ece = expected_calibration_error(logits, y)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier_score(logits, y) <= 1.0
    rep = grade_report(logits, y)
    assert 0.0 <= rep["f1_macro"] <= 1.0 and len(rep["confusion"]) == 2
    b = reliability_bins(logits, y, n_bins=5)
    assert len(b["conf"]) == 5


def test_roc_auc_separable():
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    logits = torch.tensor([[3., -3.]] * 3 + [[-3., 3.]] * 3)
    roc = grade_roc_auc(logits, y)
    assert roc["auc"] > 0.99


def _slice_logits(pairs):
    """pairs: [(case_id, grau, p_HGG)] -> (logits, target, case_ids) por fatia."""
    ids = [c for c, _, _ in pairs]
    y = torch.tensor([g for _, g, _ in pairs])
    p = torch.tensor([q for _, _, q in pairs]).clamp(1e-6, 1 - 1e-6)
    logits = torch.stack([torch.log(1 - p), torch.log(p)], 1)
    return logits, y, ids


def test_aggregate_grade_by_patient_colapsa_fatias():
    # 3 fatias do paciente A (HGG) + 2 do B (LGG); A tem uma fatia discordante
    logits, y, ids = _slice_logits([("A", 1, 0.9), ("A", 1, 0.8), ("A", 1, 0.1),
                                    ("B", 0, 0.2), ("B", 0, 0.1)])
    lg, yp, cid = aggregate_grade_by_patient(logits, y, ids, reduce="mean")
    assert cid == ["A", "B"] and lg.shape == (2, 2)
    assert yp.tolist() == [1, 0]
    probs = torch.softmax(lg, 1)
    assert probs.sum(1).allclose(torch.ones(2), atol=1e-5)   # pseudo-logit = log p
    assert abs(probs[0, 1].item() - 0.6) < 1e-4              # média (0.9+0.8+0.1)/3
    # "max" olha a fatia mais convincente; "vote" conta maiorias (2 de 3 em A)
    assert abs(torch.softmax(aggregate_grade_by_patient(
        logits, y, ids, reduce="max")[0], 1)[0, 1].item() - 0.9 / (0.9 + 0.9)) < 1e-4
    assert abs(torch.softmax(aggregate_grade_by_patient(
        logits, y, ids, reduce="vote")[0], 1)[0, 1].item() - 2 / 3) < 1e-4


def test_aggregate_rejeita_grau_divergente_no_mesmo_paciente():
    logits, y, ids = _slice_logits([("A", 1, 0.9), ("A", 0, 0.8)])
    try:
        aggregate_grade_by_patient(logits, y, ids)
        assert False, "grau divergente dentro do paciente deve estourar"
    except ValueError as e:
        assert "A" in str(e)


def test_grade_scores_by_patient_expoe_n_efetivo():
    # 4 pacientes x 8 fatias: o n da graduação é 4, não 32
    pairs = []
    for i, (grade, p) in enumerate([(1, 0.9), (1, 0.8), (0, 0.2), (0, 0.1)]):
        pairs += [(f"P{i}", grade, p)] * 8
    logits, y, ids = _slice_logits(pairs)
    m = grade_scores_by_patient(logits, y, ids)
    assert m["n_slices"] == 32 and m["n_patients"] == 4
    assert m["grade_acc"] == 1.0 and m["grade_auc"] > 0.99
    assert 0.0 <= m["grade_ece"] <= 1.0 and 0.0 <= m["grade_brier"] <= 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("OK:", name)

"""
Testes do Trainer: wiring do peso de classe automático na graduação
(auto_grade_weight) e peso explícito via config. CPU, rápido.
"""
import torch
from torch.utils.data import DataLoader

from src.dataset import SyntheticBraTS
from src.train import Trainer, TrainConfig


def _cfg(**kw):
    base = dict(backbone="stub", epochs=1, batch_size=8, img_size=64, warmup_epochs=0,
                out_dir="/tmp/glioma_test_train")
    base.update(kw)
    return TrainConfig(**base)


def test_auto_grade_weight_injects_inverse_frequency():
    ds = SyntheticBraTS(60, img_size=64)
    labels = ds.grade_labels()
    tr = DataLoader(ds, batch_size=12)
    t = Trainer(_cfg(auto_grade_weight=True))
    assert t.criterion.grade.weight is None            # sem peso antes do fit
    t._maybe_auto_grade_weight(tr)
    w = t.criterion.grade.weight
    assert w is not None and w.numel() == 2
    # a classe minoritária no split recebe o maior peso
    minority = 0 if labels.count(0) < labels.count(1) else 1
    assert w[minority] == w.max()


def test_explicit_grade_class_weight_from_config():
    t = Trainer(_cfg(grade_class_weight=[2.0, 0.5]))
    assert t.criterion.grade.weight is not None
    assert torch.allclose(t.criterion.grade.weight.cpu(), torch.tensor([2.0, 0.5]))
    # explícito tem precedência: auto não sobrescreve
    tr = DataLoader(SyntheticBraTS(24, img_size=64), batch_size=8)
    t2 = Trainer(_cfg(grade_class_weight=[2.0, 0.5], auto_grade_weight=True))
    t2._maybe_auto_grade_weight(tr)
    assert torch.allclose(t2.criterion.grade.weight.cpu(), torch.tensor([2.0, 0.5]))


def test_weighted_loss_trains_one_epoch():
    tr = DataLoader(SyntheticBraTS(24, img_size=64), batch_size=8, shuffle=True)
    va = DataLoader(SyntheticBraTS(8, img_size=64), batch_size=8)
    hist = Trainer(_cfg(auto_grade_weight=True, region="tversky")).fit(tr, va)
    assert len(hist["val"]) == 1 and "grade_auc" in hist["val"][0]


def _scripted(tmp_path, epochs):
    """Trainer cujas épocas de validação devolvem métricas combinadas."""
    t = Trainer(_cfg(epochs=len(epochs), out_dir=str(tmp_path)))
    base = dict(loss=1.0, dice_WT=0.5, dice_TC=0.5, dice_ET=0.5, grade_acc=0.5)
    script = iter(epochs)
    t._run_epoch = lambda _, train: dict(base) if train else {**base, **next(script)}
    t.opt.step()
    t.fit(None, None)
    load = lambda n: torch.load(tmp_path / "checkpoints" / n, weights_only=False)["epoch"]
    return t, load


def test_keeps_the_best_grading_epoch_apart_from_the_best_dice(tmp_path):
    t, epoch_of = _scripted(tmp_path, [
        dict(dice_mean=0.5, grade_auc=0.80),
        dict(dice_mean=0.6, grade_auc=0.95),
        dict(dice_mean=0.8, grade_auc=0.85),
    ])
    assert (epoch_of("best.pt"), epoch_of("best_grade.pt")) == (3, 2)
    assert t.best_grade == 0.95


def test_patient_auc_decides_and_nan_is_ignored(tmp_path):
    _, epoch_of = _scripted(tmp_path, [
        dict(dice_mean=0.5, grade_auc=0.7, grade_auc_patient=0.9),
        dict(dice_mean=0.4, grade_auc=0.99, grade_auc_patient=0.8),
        dict(dice_mean=0.3, grade_auc=0.99, grade_auc_patient=float("nan")),
    ])
    assert epoch_of("best_grade.pt") == 1


def test_validation_reports_auc_by_patient_when_the_loader_knows_the_case():
    class WithCase(SyntheticBraTS):
        def __getitem__(self, i):
            return {**super().__getitem__(i), "case_id": f"caso{i}"}

    t = Trainer(_cfg())
    va = t._run_epoch(DataLoader(WithCase(16, img_size=64), batch_size=8), train=False)
    # uma fatia por paciente: as duas contas têm de coincidir
    assert va["grade_auc_patient"] == va["grade_auc"]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))

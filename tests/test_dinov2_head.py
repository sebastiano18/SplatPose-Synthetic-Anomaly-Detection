"""Task B6 on CPU: the learned head on DINOv2, with tiny fakes in place of the two backbones."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from test_detector import CLS, make_mad_and_run, make_synthetic, object_image  # noqa: E402

from common import io, paths  # noqa: E402
from detector import data as ddata  # noqa: E402
from detector import experiments, infer  # noqa: E402
from detector import model as dmodel  # noqa: E402
from detector import train as dtrain  # noqa: E402
from extensions.dinov2 import backbone as bb  # noqa: E402
from extensions.dinov2 import head, run, scorers  # noqa: E402

RUN = run.MAIN_RUNS[CLS]
FAST = ["--classes", CLS, "--dataset", "synth_t", "--epochs", "1", "--batch-size", "4", "--num-workers", "0"]


class FakeDino(nn.Module):
    """get_intermediate_layers of the DINOv2 hub models, on a fixed random patch embedding."""

    patch_size, embed_dim = 14, 8

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Conv2d(3, self.embed_dim, 14, stride=14)
        self.calls = []

    def get_intermediate_layers(self, x, n=1, reshape=False, norm=True):
        assert reshape and norm
        self.calls.append((tuple(x.shape[-2:]), list(n)))
        return tuple(self.embed(x) * (b + 1) for b in n)


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    real = dmodel.build_backbone
    monkeypatch.setattr(scorers, "load_dinov2", lambda *a, **k: FakeDino())
    monkeypatch.setattr(dtrain, "build_backbone", lambda name: real("tiny" if name == "effnet_b4" else name))


@pytest.fixture
def drive(tmp_path, monkeypatch):
    monkeypatch.setenv("SPLATPOSE_ROOT", str(tmp_path))
    make_synthetic(tmp_path)
    index = make_mad_and_run(tmp_path, run=RUN)
    for n in range(len(io.read_index(index))):
        io.save_image(paths.run_dir(run.PERTURB_RUN, CLS) / "refs" / f"{n:06d}.png", object_image(shift=1))
    monkeypatch.setattr(ddata, "test_index_path", lambda cls: index)
    monkeypatch.setattr(infer, "RESULTS", tmp_path / "results" / "p3")
    monkeypatch.setattr(head, "CSV", {k: tmp_path / "ext" / p.name for k, p in head.CSV.items()})
    monkeypatch.setattr(head, "PERTURBATIONS", ("none", "shift8"))
    return tmp_path


def d3_heads(*modes):
    """The EfficientNet heads, trained by Gabriele's own command."""
    experiments.main(["tab2", "--dataset", "synth_t", "--run", RUN, "--classes", CLS, "--epochs", "1",
                      "--num-workers", "0", "--batch-size", "4", "--modes", *modes])


def config(mode="two", backbone=head.DINO, epochs=1):
    return head.config(dtrain.TrainConfig(epochs=epochs, batch_size=4, num_workers=0), "synth_t", mode, CLS, backbone, 0)


# ---------------------------------------------------------------- backbone ----

@pytest.mark.parametrize("name,size", bb.BACKBONES.items())
def test_dino_backbone_in_the_detector(name, size):
    model = dmodel.Detector("two", dmodel.build_backbone(name)).train()
    x = torch.rand(2, 3, 224, 224)
    feats = model.features(x, x.clone())
    assert [f.shape for f in feats] == [(2, 3 * 8, size // 14, size // 14)] * 4
    assert all(not f[:, 16:].any() for f in feats)                    # same image: zero difference
    assert model.backbone.net.net.calls == [((size, size), [2, 5, 8, 11])]
    assert dmodel.count_parameters(model.backbone) == 0 and not model.backbone.net.training
    assert model(x, x).shape == (2, 1, 224, 224)


def test_every_backbone_gets_the_same_head():
    sizes = []
    for name in ("tiny", "dinov2_392", "dinov2_224"):                 # tiny has the strides of EfficientNet-B4
        model = dmodel.Detector("single", dmodel.build_backbone(name))
        model.head.fuse.register_forward_pre_hook(lambda m, x: sizes.append(tuple(x[0].shape[1:])))
        model(torch.rand(1, 3, 224, 224))
    assert sizes == [(128, 112, 112)] * 3
    with pytest.raises(ValueError):
        dmodel.build_backbone("dinov2_500")


# ---------------------------------------------------------------- training ----

def test_training_is_the_one_of_d3(drive):
    """Same data, order, augmentation and seed: with the same backbone the weights are identical."""
    d3_heads("single", "two")
    for mode in ("single", "two"):
        cfg = config(mode, head.EFFNET)
        theirs, why = head.find_head(cfg, CLS)
        assert why is None and theirs.name == f"synth_t_{mode}_{CLS}_s0"
        train_ds, val_ds = head.load_training_data(cfg)
        dtrain.fit(cfg, head.for_mode(train_ds, mode), head.for_mode(val_ds, mode), drive / mode)
        a, b = (torch.load(d / "checkpoint.pt", weights_only=False) for d in (theirs, drive / mode))
        assert a["config"] == b["config"] and all(torch.equal(a["head"][k], b["head"][k]) for k in a["head"])


def test_all_uses_d3_heads_and_is_resumable(drive, monkeypatch, capsys):
    d3_heads("single", "two")
    d3 = {p: p.read_bytes() for p in (drive / "detector").rglob("*") if p.is_file()}
    assert head.main(["all", *FAST]) == 0
    assert "same metrics as D3" in capsys.readouterr().out
    assert all(p.read_bytes() == content for p, content in d3.items())            # never modified
    assert (paths.detector_dir(f"synth_t_two_{CLS}_{head.DINO}_s0") / "checkpoint.pt").is_file()

    rows = {(r["setting"], r["value"]) for r in run._rows(head.CSV["head"])}
    assert rows == {(f"{m}/{b}", "synth_t") for m in head.MODES for b in head.BACKBONES}
    rows = run._rows(head.CSV["perturb"])
    assert {(r["setting"], r["value"]) for r in rows} == {(f"two/{b}", p) for b in head.BACKBONES for p in ("none", "shift8")}
    training = run._rows(head.CSV["training"])
    assert len(training) == 4 and all(0 <= float(r["val_pixel_auroc"]) <= 1 for r in training)
    maps = run.ext_root() / "heads" / f"synth_t_two_{CLS}_{head.DINO}_s0"
    assert io.load_maps(maps / RUN / CLS / "anomaly_maps.npy").shape == (8, 224, 224)
    assert (maps / "default_s0+shift8" / CLS / "meta.json").is_file()

    before = {k: p.read_text() for k, p in head.CSV.items()}                      # again: nothing to compute
    monkeypatch.setattr(dtrain, "fit", lambda *a, **k: pytest.fail("trained again"))
    monkeypatch.setattr(dtrain, "predict", lambda *a, **k: pytest.fail("computed again"))
    assert head.main(["all", *FAST]) == 0
    assert {k: sorted(p.read_text().split()) for k, p in head.CSV.items()} == {k: sorted(v.split()) for k, v in before.items()}

    monkeypatch.setattr(run, "CSV", {k: drive / "none.csv" for k in run.CSV})     # report without B5 rows
    monkeypatch.setitem(head.DATASETS, CLS, "synth_t")
    capsys.readouterr()
    assert head.main(["report", "--classes", CLS]) == 0
    out = capsys.readouterr().out
    assert f"two/{head.DINO}" in out and "->" in out and "Missing" in out


def test_missing_d3_heads_do_not_stop_dino(drive, capsys):
    assert head.main(["all", *FAST, "--modes", "two"]) == 1
    out = capsys.readouterr().out
    assert "task D3" in out and f"two/{head.EFFNET} s0" in out
    assert {r["setting"] for r in run._rows(head.CSV["head"])} == {f"two/{head.DINO}"}
    assert head.main(["status", *FAST]) == 0
    out = capsys.readouterr().out
    assert "ready, " in out and "not trained" in out
    assert head.main(["train", "--classes", CLS, "--dataset", "other"]) == 1
    assert "['synth_t']" in capsys.readouterr().out                               # says which datasets exist


def test_a_new_checkpoint_is_evaluated_again(drive):
    cfg = config()
    exp = paths.detector_dir(head.head_names("synth_t", "two", CLS, head.DINO, 0)[-1])
    train_ds, val_ds = head.load_training_data(cfg)
    dtrain.fit(cfg, train_ds, val_ds, exp)
    test = head.TestData(CLS)
    first = head.head_metrics(exp, "two", CLS, RUN, test)
    ckpt = torch.load(exp / "checkpoint.pt", weights_only=False)
    ckpt["head"]["logit.weight"] = -ckpt["head"]["logit.weight"]
    torch.save(ckpt, exp / "checkpoint.pt")
    second = head.head_metrics(exp, "two", CLS, RUN, test)
    assert first["pixel_auroc"] != second["pixel_auroc"]


def test_heads_that_cannot_be_used(drive):
    cfg = config()
    exp = paths.detector_dir(head.head_names("synth_t", "two", CLS, head.DINO, 0)[-1])
    assert head.problem(exp, cfg) == "not trained"
    exp.mkdir(parents=True)
    good = {"config": dtrain.asdict(cfg), "head": {}}
    (exp / "done.json").write_text("{}")
    torch.save(good, exp / "checkpoint.pt")
    assert head.problem(exp, cfg) is None
    other = copy.deepcopy(good)
    other["config"].update(epochs=20, num_workers=7)                              # workers do not matter
    torch.save(other, exp / "checkpoint.pt")
    assert head.problem(exp, cfg) == "trained differently: epochs 20 instead of 1"
    other = copy.deepcopy(good)
    other["config"]["data"]["n_train_views"] = 5                                  # dataset generated again
    torch.save(other, exp / "checkpoint.pt")
    assert "n_train_views 5" in head.problem(exp, cfg)
    (exp / "checkpoint.pt").write_bytes(b"cut")
    assert "not readable" in head.problem(exp, cfg)
    head.prepare_folder(exp, cfg)                                                 # moved, not deleted
    assert not exp.exists() and exp.with_name(exp.name + "_old1").is_dir()


def test_interrupted_training(drive):
    cfg = config()
    exp = drive / "detector" / "h"
    io.write_meta(exp, config=dtrain.asdict(cfg))
    torch.save({"epoch": 0}, exp / "last.pt")
    head.prepare_folder(exp, cfg)
    assert (exp / "last.pt").is_file()                                            # resumed by fit
    (exp / "last.pt").write_bytes(b"cut")
    head.prepare_folder(exp, cfg)
    assert exp.is_dir() and not (exp / "last.pt").exists()                        # starts again
    torch.save({"epoch": 0}, exp / "last.pt")
    head.prepare_folder(exp, config(epochs=9))                                    # another configuration
    assert not exp.exists() and exp.with_name("h_old1").is_dir()


# --------------------------------------------------------------- test data ----

def test_errors_change_only_the_references(drive):
    test = head.TestData(CLS)
    clean, moved = test.get(run.PERTURB_RUN), test.get(run.PERTURB_RUN, "shift8")
    assert test.get(run.PERTURB_RUN, "shift8") is moved
    for a, b in zip(clean.cache, moved.cache):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2]) and not np.array_equal(a[1], b[1])
    native = run._load_all(run.ref_paths(run.PERTURB_RUN, CLS, len(clean)))        # same path without an error:
    again = [ddata._to_u8(scorers.resize(r, 224)) for r in native]                # the refs D's dataset reads
    assert all(np.array_equal(a, c[1]) for a, c in zip(again, clean.cache))


def test_check_and_datasets(drive, capsys):
    args = SimpleNamespace(backbones=[head.EFFNET, head.DINO])
    base = dtrain.TrainConfig(epochs=1, batch_size=4, num_workers=0)
    assert head.check(CLS, "synth_t", base, args, n_views=4, steps=2, warmup=1)
    assert capsys.readouterr().out.count("min per head ok") == 2
    assert head.resolve_datasets("auto", [CLS]) == {CLS: "synth_unicorn_v3"}
    assert head.resolve_datasets("x", [CLS]) == {CLS: "x"}
    assert head.resolve_datasets(f"{CLS}=y,16Cat=z", [CLS]) == {CLS: "y"}
    with pytest.raises(SystemExit):
        head.resolve_datasets("16Cat=z", [CLS])
    assert json.dumps(sorted(head.DATASETS)) == json.dumps(sorted(paths.CLASSES))

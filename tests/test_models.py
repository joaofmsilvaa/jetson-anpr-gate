"""Model versions: package checks, ONNX preparation, local evaluation, activate/rollback."""
import os
import shutil
import sys
import zipfile

import cv2
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from anpr.common import onnx_wire  # noqa: E402
from anpr.inference.reader import DETECTOR_ONNX, OCR_CONFIG, OCR_ONNX  # noqa: E402
from anpr.models import manage  # noqa: E402
from anpr.models.manage import ModelError  # noqa: E402

DOWNLOAD = os.path.join(ROOT, "models", "download")
PREPARED = os.path.join(ROOT, "models", "prepared")
ORIG_ONNX = os.path.join(DOWNLOAD, "cct_s_v2_global.onnx")          # as published: uint8 input, opset 15
ORIG_CFG = os.path.join(DOWNLOAD, "cct_s_v2_global_plate_config.yaml")
needs_download = pytest.mark.skipif(not os.path.exists(ORIG_ONNX), reason="models/download not present")


def read(p):
    with open(p, "rb") as fh:
        return fh.read()


@needs_download
def test_prepare_matches_the_hand_prepared_model():
    out, rep = manage.prepare_ocr_onnx(read(ORIG_ONNX))
    assert out == read(os.path.join(PREPARED, OCR_ONNX))  # byte for byte what stage 2 produced
    assert rep["input_type_was"] == "uint8" and rep["opset_was"] == 15
    # an already prepared model passes unchanged
    again, rep2 = manage.prepare_ocr_onnx(out)
    assert again == out and rep2["input_type_was"] == "float" and rep2["opset_was"] == 13


@needs_download
def test_prepare_refuses_unknown_operators_and_old_opsets(monkeypatch):
    buf = read(ORIG_ONNX)
    monkeypatch.setattr(manage, "SAFE_OPS", manage.SAFE_OPS - {"Tanh"})
    with pytest.raises(ModelError, match="Tanh"):
        manage.prepare_ocr_onnx(buf)
    monkeypatch.undo()
    with pytest.raises(ModelError, match="too old"):
        manage.prepare_ocr_onnx(onnx_wire.set_opset(buf, 12))


@needs_download
def test_plate_config_must_match(tmp_path):
    manage.check_plate_config(ORIG_CFG, os.path.join(PREPARED, OCR_CONFIG))
    cfg = yaml.safe_load(open(ORIG_CFG))
    cfg["plate_regions"] = cfg["plate_regions"][:-1]
    cfg["img_width"] = 160
    bad = str(tmp_path / "bad.yaml")
    yaml.safe_dump(cfg, open(bad, "w"))
    with pytest.raises(ModelError, match="img_width, plate_regions"):
        manage.check_plate_config(bad, ORIG_CFG)


@needs_download
def test_unpack_zip_and_refusals(tmp_path):
    pkg = str(tmp_path / "pkg.zip")
    with zipfile.ZipFile(pkg, "w") as zf:
        zf.write(ORIG_ONNX, "export/best.onnx")
        zf.write(ORIG_CFG, "export/plate_config.yaml")
        zf.write(os.path.join(DOWNLOAD, "cct_s_v2_global_model_config.yaml"), "export/model_config.yaml")
        zf.writestr("export/results.json", '{"summary": {"val_plate_acc_after": 0.97}}')
    onnx, cfg, extra = manage.unpack(pkg, str(tmp_path / "w"))
    assert onnx.endswith("best.onnx") and cfg.endswith("plate_config.yaml")
    assert extra["summary"]["val_plate_acc_after"] == 0.97
    evil = str(tmp_path / "evil.zip")
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../../etc/x.onnx", b"x")
    with pytest.raises(ModelError, match="unsafe path"):
        manage.unpack(evil, str(tmp_path / "w2"))
    two = str(tmp_path / "two")
    os.makedirs(two)
    shutil.copy(ORIG_ONNX, two + "/a.onnx")
    shutil.copy(ORIG_ONNX, two + "/b.onnx")
    with pytest.raises(ModelError, match="exactly one .onnx"):
        manage.unpack(two, str(tmp_path / "w3"))


def test_evaluate_on_plate_crops():
    img = cv2.imread(os.path.join(ROOT, "tests", "assets", "cz_5AU5341_fastalpr.png"))
    crop = img[183:214, 298:395]
    d = os.path.join(ROOT, ".pytest_cache", "evalcrops")
    if not os.path.isdir(d):
        os.makedirs(d)
    p = os.path.join(d, "a.jpg")
    cv2.imwrite(p, crop)
    items = [(p, "5AU5341", "CZ"), (p, "5AU5347", "CZ"), (p, "5AU5341", "LT")]
    r = manage.evaluate(os.path.join(PREPARED, OCR_ONNX), os.path.join(PREPARED, OCR_CONFIG), items)
    assert r["n"] == 3 and abs(r["plate_acc"] - 2 / 3.0) < 1e-6 and abs(r["country_acc"] - 2 / 3.0) < 1e-6
    assert r["misses"] == [("a.jpg", "5AU5347", "5AU5341")]


def make_version(models, name):
    d = os.path.join(models, name)
    os.makedirs(d)
    for f in (DETECTOR_ONNX, DETECTOR_ONNX.replace(".onnx", ".engine"), OCR_ONNX, OCR_ONNX.replace(".onnx", ".engine"),
              OCR_CONFIG):
        open(os.path.join(d, f), "w").close()
    return d


def test_activate_and_rollback(tmp_path):
    models = str(tmp_path)
    make_version(models, "v1")
    make_version(models, "v2")
    os.makedirs(os.path.join(models, "broken"))
    assert manage.activate(models, "v1") is None
    assert manage.activate(models, "v2") == "v1"
    assert os.readlink(os.path.join(models, "current")) == "v2"
    assert os.readlink(os.path.join(models, "previous")) == "v1"
    with pytest.raises(ModelError, match="incomplete"):
        manage.activate(models, "broken")
    with pytest.raises(ModelError, match="does not exist"):
        manage.activate(models, "nope")
    assert manage.rollback(models) == "v1"
    assert os.readlink(os.path.join(models, "current")) == "v1"
    assert os.readlink(os.path.join(models, "previous")) == "v2"
    names = dict((v["name"], v) for v in manage.list_versions(models))
    assert names["v1"]["active"] and names["v2"]["previous"] and not names["broken"]["complete"]
    assert "current" not in names and "previous" not in names
    assert manage.read_meta(os.path.join(models, "v1"))["activated_at"] > 0


def test_new_version_name_is_unique(tmp_path):
    a = manage.new_version_name(str(tmp_path), "lt plates!")
    assert a.startswith("ocr-") and a.endswith("-ltplates")
    os.makedirs(os.path.join(str(tmp_path), a))
    assert manage.new_version_name(str(tmp_path), "lt plates!") == a + "-2"

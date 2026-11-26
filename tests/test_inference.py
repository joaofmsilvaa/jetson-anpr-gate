"""Inference layer tests. CPU tests always run; TensorRT tests need built engines."""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from anpr.inference import detector, ocr  # noqa: E402
from anpr.inference.reader import (DETECTOR_ONNX, OCR_CONFIG, OCR_ONNX,  # noqa: E402
                                   PlateReader, crop_box)
from anpr.inference.regions import REGION_ISO  # noqa: E402

MODELS = os.path.join(ROOT, "models", "prepared")
ENGINES = os.path.join(ROOT, "models", "engines")
ORIGINAL_OCR = os.path.join(ROOT, "models", "download", "cct_s_v2_global.onnx")
ASSETS = os.path.join(ROOT, "tests", "assets")


def asset(name):
    img = cv2.imread(os.path.join(ASSETS, name), cv2.IMREAD_COLOR)
    assert img is not None, name
    return img


def engines_built():
    return all(os.path.exists(os.path.join(ENGINES, f.replace(".onnx", ".engine")))
               for f in (DETECTOR_ONNX, OCR_ONNX))


@pytest.fixture(scope="module")
def cpu_reader():
    return PlateReader.from_models_dir(MODELS, ENGINES, prefer="cpu")


@pytest.fixture(scope="module")
def ocr_cfg():
    return ocr.PlateConfig(os.path.join(MODELS, OCR_CONFIG))


# ---- pure pre/post-processing -------------------------------------------------

def test_letterbox_matches_reference_geometry():
    img = np.zeros((331, 518, 3), np.uint8)
    out, r, (dw, dh) = detector.letterbox(img, 384)
    assert out.shape == (384, 384, 3)
    assert abs(r - 384.0 / 518) < 1e-9
    assert dw == 0 and abs(dh - (384 - round(331 * r)) / 2.0) < 1e-9
    assert out[0, 0].tolist() == [114, 114, 114]  # padding colour


def test_detector_preprocess_is_rgb_chw_unit_range():
    img = np.zeros((384, 384, 3), np.uint8)
    img[..., 0] = 255  # pure blue in BGR
    x, r, pad = detector.preprocess(img, 384)
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
    assert r == 1.0 and pad == (0.0, 0.0)
    assert x[0, 2].max() == 1.0 and x[0, 0].max() == 0.0  # blue ends up in channel 2 (RGB)


def test_detector_postprocess_unpads_rescales_and_filters():
    pred = np.array([[0, 10, 30, 110, 60, 0, 0.9],
                     [0, 0, 0, 5, 5, 0, 0.1]], np.float32)
    dets = detector.postprocess(pred, 0.5, (10.0, 20.0), 0.4, image_shape=(1000, 1000))
    assert len(dets) == 1
    assert dets[0].box == (0, 20, 200, 80)


def test_ocr_postprocess_strips_trailing_pad_only(ocr_cfg):
    n, a = ocr_cfg.max_plate_slots, ocr_cfg.alphabet
    logits = np.zeros((1, n, len(a)), np.float32)
    for i, ch in enumerate("AB_C______"):
        logits[0, i, a.index(ch)] = 0.9
    region = np.zeros((1, len(ocr_cfg.regions)), np.float32)
    region[0, ocr_cfg.regions.index("Lithuania")] = 0.8
    res = ocr.postprocess(logits, region, ocr_cfg)[0]
    assert res.text == "AB_C"
    assert res.country == "LT" and abs(res.region_prob - 0.8) < 1e-6
    assert abs(res.confidence - 0.9) < 1e-6


def test_every_model_region_has_iso_mapping(ocr_cfg):
    assert len(ocr_cfg.regions) == 66
    for name in ocr_cfg.regions:
        assert name in REGION_ISO, name


def test_crop_margin_is_clipped():
    img = np.zeros((100, 200, 3), np.uint8)
    d = detector.Detection(0, 10, 100, 30, 0.9)
    assert crop_box(img, d, 0.0).shape[:2] == (20, 100)
    assert crop_box(img, d, 0.1).shape[:2] == (24, 110)  # left side clipped at 0


# ---- models on CPU ----------------------------------------------------------------

def test_prepared_ocr_onnx_equals_original(ocr_cfg):
    """The float-input / opset-13 OCR must give the same raw outputs as the uint8 original."""
    from anpr.inference.backends import OrtBackend
    if not os.path.exists(ORIGINAL_OCR):
        pytest.skip("original model not downloaded")
    crops = [asset("crop_plate_1.png"), asset("crop_plate_2.png")]
    x = ocr.preprocess(crops, ocr_cfg)
    orig = OrtBackend(ORIGINAL_OCR).infer(x.astype(np.uint8))
    prep = OrtBackend(os.path.join(MODELS, OCR_ONNX)).infer(x)
    for k in ("plate", "region"):
        np.testing.assert_allclose(orig[k], prep[k], atol=1e-5)


def test_cpu_reader_full_image(cpu_reader):
    reads = cpu_reader.read(asset("cz_5AU5341_fastalpr.png"))
    assert len(reads) == 1
    r = reads[0]
    assert r.ocr.text == "5AU5341" and r.ocr.country == "CZ"
    assert r.ocr.confidence > 0.9 and r.det.score > 0.6
    x1, y1, x2, y2 = r.det.box
    assert 300 <= x1 <= 315 and 180 <= y1 <= 195 and 380 <= x2 <= 395 and 205 <= y2 <= 215


def test_cpu_ocr_on_crops(cpu_reader):
    res = cpu_reader.ocr.read([asset("crop_plate_1.png"), asset("crop_plate_2.png")])
    assert [r.text for r in res] == ["AD799KB", "KRW301"]


def test_no_plate_in_blank_image(cpu_reader):
    assert cpu_reader.read(np.full((480, 640, 3), 127, np.uint8)) == []


# ---- TensorRT vs CPU ----------------------------------------------------------------

@pytest.mark.skipif(not engines_built(), reason="TensorRT engines not built (tools/build_engines.sh)")
def test_tensorrt_matches_cpu(cpu_reader):
    trt_reader = PlateReader.from_models_dir(MODELS, ENGINES, prefer="tensorrt")
    assert trt_reader.backend_names == ("tensorrt", "tensorrt")
    img = asset("cz_5AU5341_fastalpr.png")
    a, b = cpu_reader.read(img), trt_reader.read(img)
    assert len(a) == len(b) == 1
    assert b[0].ocr.text == a[0].ocr.text and b[0].ocr.country == a[0].ocr.country
    assert abs(b[0].det.score - a[0].det.score) < 0.03
    assert max(abs(p - q) for p, q in zip(a[0].det.box, b[0].det.box)) <= 3
    assert abs(b[0].ocr.confidence - a[0].ocr.confidence) < 0.02
    # batched OCR on the engine (dynamic batch 1..4)
    crops = [asset("crop_plate_1.png"), asset("crop_plate_2.png")] * 3
    assert [r.text for r in trt_reader.ocr.read(crops)] == ["AD799KB", "KRW301"] * 3

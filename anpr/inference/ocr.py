"""Plate OCR: cct_s_v2_global ONNX from fast-plate-ocr.

Pre/post-processing reproduces fast_plate_ocr/core/process.py (commit 063d3e4) for the
settings in cct_s_v2_global_plate_config.yaml: RGB, 64x128, no aspect ratio, linear
interpolation; normalisation happens inside the model. Our prepared ONNX takes float32
0-255 instead of uint8 (TensorRT 8.2 has no uint8 inputs); the values are identical.
"""
import cv2
import numpy as np
import yaml

from anpr.inference.regions import to_iso

_INTERP = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos4": cv2.INTER_LANCZOS4,
}


class PlateConfig(object):
    def __init__(self, path):
        with open(path) as fh:
            cfg = yaml.safe_load(fh)
        self.max_plate_slots = int(cfg["max_plate_slots"])
        self.alphabet = cfg["alphabet"]
        self.pad_char = cfg["pad_char"]
        self.img_height = int(cfg["img_height"])
        self.img_width = int(cfg["img_width"])
        self.keep_aspect_ratio = bool(cfg.get("keep_aspect_ratio", False))
        self.interpolation = cfg.get("interpolation", "linear")
        self.color_mode = cfg.get("image_color_mode", "grayscale")
        self.regions = list(cfg.get("plate_regions") or [])
        if self.keep_aspect_ratio or self.color_mode != "rgb":
            raise ValueError("only rgb + keep_aspect_ratio=false configs are supported")


class OcrResult(object):
    __slots__ = ("text", "char_probs", "region", "region_prob", "country")

    def __init__(self, text, char_probs, region, region_prob):
        self.text = text
        self.char_probs = char_probs
        self.region = region
        self.region_prob = region_prob
        self.country = to_iso(region) if region else ""

    @property
    def confidence(self):
        """Minimum per-character probability over the decoded (non-pad) characters."""
        n = len(self.text)
        if n == 0:
            return 0.0
        return float(np.min(self.char_probs[:n]))

    def __repr__(self):
        return "OcrResult(%r conf=%.3f %s %.2f)" % (self.text, self.confidence, self.country, self.region_prob or 0)


def preprocess(crops_bgr, cfg):
    """List of BGR crops -> (N, H, W, 3) float32 RGB 0-255."""
    interp = _INTERP[cfg.interpolation]
    batch = np.empty((len(crops_bgr), cfg.img_height, cfg.img_width, 3), dtype=np.float32)
    for i, crop in enumerate(crops_bgr):
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        batch[i] = cv2.resize(rgb, (cfg.img_width, cfg.img_height), interpolation=interp)
    return batch


def postprocess(plate_out, region_out, cfg):
    """Decode like fast_plate_ocr.postprocess_output (with confidences and regions).

    Note: the reference strips only *trailing* pad characters; a pad in the middle of
    the slots is kept in the text and later rejected by the plate-text validation.
    """
    preds = np.asarray(plate_out).reshape((-1, cfg.max_plate_slots, len(cfg.alphabet)))
    idx = np.argmax(preds, axis=-1)
    probs = np.max(preds, axis=-1)
    results = []
    for i in range(preds.shape[0]):
        text = "".join(cfg.alphabet[j] for j in idx[i]).rstrip(cfg.pad_char)
        region, rprob = None, None
        if region_out is not None and cfg.regions:
            r = int(np.argmax(region_out[i]))
            region, rprob = cfg.regions[r], float(region_out[i][r])
        results.append(OcrResult(text, probs[i], region, rprob))
    return results


class PlateOcr(object):
    def __init__(self, backend, config, max_batch=4):
        self.backend = backend
        self.cfg = config
        self.max_batch = max_batch
        names = backend.output_names
        self.plate_name = "plate" if "plate" in names else names[0]
        self.region_name = "region" if "region" in names else None

    def read(self, crops_bgr):
        results = []
        for s in range(0, len(crops_bgr), self.max_batch):
            chunk = crops_bgr[s:s + self.max_batch]
            out = self.backend.infer(preprocess(chunk, self.cfg))
            region = out.get(self.region_name) if self.region_name else None
            results.extend(postprocess(out[self.plate_name], region, self.cfg))
        return results

"""PlateReader: detector + crop + OCR on one image, with timings."""
import os
import time

from anpr.inference.backends import make_backend
from anpr.inference.detector import PlateDetector
from anpr.inference.ocr import PlateConfig, PlateOcr

# Default model files, relative to a models root that contains one directory per model.
DETECTOR_SIZE = 512  # 384 missed plates ~170 px wide in 1280x720 frames; see docs/PLAN.md
DETECTOR_ONNX = "yolo-v9-t-%d-license-plates-end2end_op16.onnx" % DETECTOR_SIZE
OCR_ONNX = "cct_s_v2_global_f32in.onnx"
OCR_CONFIG = "cct_s_v2_global_plate_config.yaml"


class PlateRead(object):
    """One detected plate and its OCR result."""

    __slots__ = ("det", "ocr", "crop")

    def __init__(self, det, ocr, crop):
        self.det, self.ocr, self.crop = det, ocr, crop

    def as_dict(self):
        return {
            "box": list(self.det.box),
            "det_score": round(self.det.score, 4),
            "text": self.ocr.text,
            "ocr_conf": round(self.ocr.confidence, 4),
            "char_probs": [round(float(p), 4) for p in self.ocr.char_probs[:len(self.ocr.text)]],
            "region": self.ocr.region,
            "country": self.ocr.country,
            "country_prob": round(self.ocr.region_prob or 0.0, 4),
        }


def crop_box(img, det, margin=0.0):
    """Crop det from img, growing each side by margin * box size, clipped to the image."""
    h, w = img.shape[:2]
    mx = int(round((det.x2 - det.x1) * margin))
    my = int(round((det.y2 - det.y1) * margin))
    x1, y1 = max(0, det.x1 - mx), max(0, det.y1 - my)
    x2, y2 = min(w, det.x2 + mx), min(h, det.y2 + my)
    return img[y1:y2, x1:x2]


class PlateReader(object):
    def __init__(self, detector, ocr, crop_margin=0.0, max_plates=3, warnings=(), model_names=("", "")):
        self.detector = detector
        self.ocr = ocr
        self.model_names = tuple(model_names)  # (detector, ocr) file names, recorded with events
        self.crop_margin = float(crop_margin)
        self.max_plates = int(max_plates)
        self.warnings = list(w for w in warnings if w)
        self.last_timings = {}

    @classmethod
    def from_files(cls, det_onnx, det_engine, ocr_onnx, ocr_engine, ocr_config, prefer="auto",
                   det_size=DETECTOR_SIZE, det_threshold=0.4, crop_margin=0.08, max_plates=3):
        det_be, w1 = make_backend(det_onnx, det_engine, prefer)
        ocr_be, w2 = make_backend(ocr_onnx, ocr_engine, prefer)
        return cls(PlateDetector(det_be, det_size, det_threshold),
                   PlateOcr(ocr_be, PlateConfig(ocr_config)),
                   crop_margin, max_plates, (w1, w2),
                   (os.path.basename(det_onnx), os.path.basename(ocr_onnx)))

    @classmethod
    def from_models_dir(cls, models_dir, engines_dir=None, **kw):
        engines_dir = engines_dir or models_dir
        j = os.path.join
        return cls.from_files(
            j(models_dir, DETECTOR_ONNX), j(engines_dir, DETECTOR_ONNX.replace(".onnx", ".engine")),
            j(models_dir, OCR_ONNX), j(engines_dir, OCR_ONNX.replace(".onnx", ".engine")),
            j(models_dir, OCR_CONFIG), **kw)

    @property
    def backend_names(self):
        return (self.detector.backend.name, self.ocr.backend.name)

    def read(self, img_bgr):
        t0 = time.time()
        dets = self.detector.detect(img_bgr)[:self.max_plates]
        t1 = time.time()
        crops = [crop_box(img_bgr, d, self.crop_margin) for d in dets]
        ocrs = self.ocr.read(crops) if crops else []
        t2 = time.time()
        self.last_timings = {"detect_ms": (t1 - t0) * 1000.0, "ocr_ms": (t2 - t1) * 1000.0,
                             "total_ms": (t2 - t0) * 1000.0}
        return [PlateRead(d, o, c) for d, o, c in zip(dets, ocrs, crops)]

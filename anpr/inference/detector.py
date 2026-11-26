"""License plate detector: YOLOv9 end2end ONNX from open-image-models.

Pre/post-processing reproduces open_image_models/detection/core/yolo_v9/
{preprocess,postprocess}.py (commit f22000e). The model has NMS built in; its output
rows are [batch_idx, x1, y1, x2, y2, class_id, score] in letterboxed input pixels.
"""
import cv2
import numpy as np


class Detection(object):
    __slots__ = ("x1", "y1", "x2", "y2", "score")

    def __init__(self, x1, y1, x2, y2, score):
        self.x1, self.y1, self.x2, self.y2, self.score = x1, y1, x2, y2, score

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    def __repr__(self):
        return "Detection(%d,%d,%d,%d score=%.3f)" % (self.x1, self.y1, self.x2, self.y2, self.score)


def letterbox(im, new_shape, color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad to new_shape (h, w). Same as the reference."""
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(float(new_shape[0]) / shape[0], float(new_shape[1]) / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def preprocess(img_bgr, size):
    """BGR uint8 HxWx3 -> (1x3xSxS float32 RGB in [0,1], ratio, (dw, dh))."""
    im, r, pad = letterbox(img_bgr, size)
    im = im.transpose((2, 0, 1))[::-1]  # HWC->CHW, BGR->RGB
    im = np.ascontiguousarray(im, dtype=np.float32) / 255.0
    return im[np.newaxis].astype(np.float32), r, pad


def postprocess(pred, ratio, pad, score_threshold, image_shape=None):
    """Model output rows -> list of Detection in original image pixels, best first.

    Coordinates are truncated with int() as in the reference; when image_shape is
    given they are also clipped to the image.
    """
    dets = []
    for row in np.asarray(pred, dtype=np.float32).reshape(-1, 7):
        score = float(row[6])
        if score < score_threshold:
            continue
        x1 = int((row[1] - pad[0]) / ratio)
        y1 = int((row[2] - pad[1]) / ratio)
        x2 = int((row[3] - pad[0]) / ratio)
        y2 = int((row[4] - pad[1]) / ratio)
        if image_shape is not None:
            h, w = image_shape[:2]
            x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
            y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue
        dets.append(Detection(x1, y1, x2, y2, score))
    dets.sort(key=lambda d: -d.score)
    return dets


class PlateDetector(object):
    def __init__(self, backend, img_size=384, score_threshold=0.4):
        self.backend = backend
        self.img_size = int(img_size)
        self.score_threshold = float(score_threshold)

    def detect(self, img_bgr):
        x, r, pad = preprocess(img_bgr, self.img_size)
        out = self.backend.infer(x)
        pred = out[self.backend.output_names[0]]
        return postprocess(pred, r, pad, self.score_threshold, img_bgr.shape)

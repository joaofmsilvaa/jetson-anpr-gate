"""Cheap CPU motion detection on small greyscale frames (docs/DESIGN.md 7.1).

Background = running average; a pixel changed if |frame - background| > pixel_delta;
movement when the changed fraction exceeds `threshold`. The movement state is held for
`hold_s` seconds after the last moving frame. Times are capture timestamps (seconds).
"""
import cv2
import numpy as np

WIDTH, HEIGHT = 320, 180


class MotionDetector(object):
    def __init__(self, pixel_delta=25, threshold=0.01, hold_s=2.0, alpha=0.05):
        self.configure(pixel_delta, threshold, hold_s, alpha)
        self.background = None
        self.last_motion_ts = None
        self.last_fraction = 0.0

    def configure(self, pixel_delta, threshold, hold_s, alpha):
        self.pixel_delta = float(pixel_delta)
        self.threshold = float(threshold)
        self.hold_s = float(hold_s)
        self.alpha = float(alpha)

    def reset(self):
        self.background = None
        self.last_motion_ts = None
        self.last_fraction = 0.0

    def update(self, gray, ts):
        """Feed one small greyscale frame; returns the changed-pixel fraction."""
        g = gray.astype(np.float32)
        if self.background is None or self.background.shape != g.shape:
            self.background = g.copy()
            self.last_fraction = 0.0
            return 0.0
        diff = cv2.absdiff(g, self.background)
        frac = float(np.count_nonzero(diff > self.pixel_delta)) / diff.size
        cv2.accumulateWeighted(g, self.background, self.alpha)
        self.last_fraction = frac
        if frac >= self.threshold:
            self.last_motion_ts = ts
        return frac

    def moving(self, ts):
        return self.last_motion_ts is not None and ts - self.last_motion_ts <= self.hold_s

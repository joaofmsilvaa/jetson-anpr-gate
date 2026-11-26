#!/usr/bin/env python3
"""Evaluate the plate reader on a recorded session (tools/record_samples.py output).

Per label: frames, correct reads, wrong reads (with texts), no detection, plate widths,
and confidence of correct vs wrong reads. Labels '_NONE' count any read as a false positive.

    python3 tools/eval_samples.py samples/sessao1 [--label GMZ396] [--det-size 512] [--margin 0.08]
"""
import argparse
import collections
import csv
import os
import sys

import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from anpr.inference.reader import DETECTOR_SIZE, OCR_CONFIG, OCR_ONNX, PlateReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session")
    ap.add_argument("--label", action="append", help="only these labels (repeatable)")
    ap.add_argument("--det-size", type=int, default=DETECTOR_SIZE)
    ap.add_argument("--det-threshold", type=float, default=0.4)
    ap.add_argument("--margin", type=float, default=0.08)
    ap.add_argument("--backend", default="auto", choices=["auto", "tensorrt", "cpu"])
    args = ap.parse_args()

    models = os.path.join(ROOT, "models", "prepared")
    engines = os.path.join(ROOT, "models", "engines")
    det = "yolo-v9-t-%d-license-plates-end2end_op16" % args.det_size
    j = os.path.join
    reader = PlateReader.from_files(
        j(models, det + ".onnx"), j(engines, det + ".engine"),
        j(models, OCR_ONNX), j(engines, OCR_ONNX.replace(".onnx", ".engine")), j(models, OCR_CONFIG),
        prefer=args.backend, det_size=args.det_size, det_threshold=args.det_threshold,
        crop_margin=args.margin)
    print("detector %d (%s), ocr (%s), threshold %.2f, margin %.2f" % (
        args.det_size, reader.backend_names[0], reader.backend_names[1], args.det_threshold, args.margin))

    with open(j(args.session, "manifest.csv")) as fh:
        rows = list(csv.DictReader(fh))
    stats = collections.OrderedDict()
    for r in rows:
        lab = r["label"]
        if args.label and lab not in args.label:
            continue
        s = stats.setdefault(lab, {"n": 0, "ok": 0, "none": 0, "wrong": collections.Counter(),
                                   "w": [], "conf_ok": [], "conf_wrong": []})
        img = cv2.imread(j(args.session, r["file"]))
        s["n"] += 1
        reads = reader.read(img)
        if not reads:
            s["none"] += 1
            continue
        best = reads[0]
        s["w"].append(best.det.width)
        if best.ocr.text == lab:
            s["ok"] += 1
            s["conf_ok"].append(best.ocr.confidence)
        else:
            s["wrong"][best.ocr.text or "(empty)"] += 1
            s["conf_wrong"].append(best.ocr.confidence)

    fmt = "%-8s %4s %4s %5s %5s  %-11s %-11s %-11s %s"
    print(fmt % ("label", "n", "ok", "none", "wrong", "width px", "conf ok", "conf wrong", "wrong texts"))
    for lab, s in stats.items():
        rng = lambda v, f: (f % (min(v), max(v))) if v else "-"  # noqa: E731
        print(fmt % (lab, s["n"], s["ok"], s["none"], sum(s["wrong"].values()),
                     rng(s["w"], "%d-%d"), rng(s["conf_ok"], "%.2f-%.2f"), rng(s["conf_wrong"], "%.2f-%.2f"),
                     ", ".join("%s x%d" % kv for kv in s["wrong"].most_common(4))))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read license plates in one or more images and print boxes, text, country, confidences.

Usage:
    python3 tools/read_image.py [--backend auto|tensorrt|cpu] [--margin 0.08]
                                [--annotate out_dir] [--json] image [image ...]
"""
import argparse
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anpr.inference.reader import PlateReader  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def annotate(img, reads):
    out = img.copy()
    for r in reads:
        x1, y1, x2, y2 = r.det.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (36, 255, 12), 2)
        label = "%s %s %.2f" % (r.ocr.text, r.ocr.country, r.ocr.confidence)
        cv2.putText(out, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (36, 255, 12), 2)
    return out


def grab_frame(index, warmup=30):
    """One frame after letting auto-exposure/focus settle for `warmup` frames."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        frame = None
        for _ in range(warmup):
            ok, f = cap.read()
            if ok:
                frame = f
        return frame
    finally:
        cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="*")
    ap.add_argument("--camera", type=int, metavar="N", default=None,
                    help="instead of files, grab one 1280x720 MJPEG frame from /dev/videoN")
    ap.add_argument("--save-frame", metavar="PATH", help="with --camera: also save the frame")
    ap.add_argument("--delay", type=int, default=0, metavar="S",
                    help="with --camera: count down S seconds before grabbing the frame")
    ap.add_argument("--backend", default="auto", choices=["auto", "tensorrt", "cpu"])
    ap.add_argument("--models", default=os.path.join(ROOT, "models", "prepared"))
    ap.add_argument("--engines", default=os.path.join(ROOT, "models", "engines"))
    ap.add_argument("--margin", type=float, default=0.08, help="crop margin as fraction of box size")
    ap.add_argument("--det-threshold", type=float, default=0.4)
    ap.add_argument("--annotate", metavar="DIR", help="write annotated copies here")
    ap.add_argument("--json", action="store_true", help="one JSON object per image")
    ap.add_argument("--repeat", type=int, default=1, help="run N times and report timings of the last")
    args = ap.parse_args()

    reader = PlateReader.from_models_dir(args.models, args.engines, prefer=args.backend,
                                         det_threshold=args.det_threshold, crop_margin=args.margin)
    for w in reader.warnings:
        print("WARNING:", w, file=sys.stderr)
    if not args.json:
        print("backends: detector=%s ocr=%s" % reader.backend_names)

    sources = list(args.images)
    if args.camera is not None:
        sources = ["camera%d" % args.camera]
    elif not sources:
        ap.error("give image files or --camera N")

    for path in sources:
        if args.camera is not None:
            for s in range(args.delay, 0, -1):
                print("capturing in %d..." % s, flush=True)
                time.sleep(1)
            img = grab_frame(args.camera)
            if img is not None and args.save_frame:
                cv2.imwrite(args.save_frame, img)
        else:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print("%s: cannot read image" % path, file=sys.stderr)
            continue
        for _ in range(max(1, args.repeat)):
            reads = reader.read(img)
        t = reader.last_timings
        if args.json:
            print(json.dumps({"image": path, "size": [img.shape[1], img.shape[0]],
                              "timings": dict((k, round(v, 1)) for k, v in t.items()),
                              "plates": [r.as_dict() for r in reads]}))
        else:
            print("%s (%dx%d): %d plate(s)  detect %.0f ms, ocr %.0f ms, total %.0f ms" % (
                path, img.shape[1], img.shape[0], len(reads), t["detect_ms"], t["ocr_ms"], t["total_ms"]))
            for r in reads:
                d = r.as_dict()
                print("  box=%s w=%dpx det=%.3f  text=%-10s conf=%.3f  country=%s (%s, %.2f)" % (
                    d["box"], r.det.width, d["det_score"], d["text"], d["ocr_conf"],
                    d["country"] or "?", d["region"], d["country_prob"]))
                print("    char_probs=%s" % d["char_probs"])
        if args.annotate:
            if not os.path.isdir(args.annotate):
                os.makedirs(args.annotate)
            cv2.imwrite(os.path.join(args.annotate, os.path.basename(path)), annotate(img, reads))


if __name__ == "__main__":
    main()

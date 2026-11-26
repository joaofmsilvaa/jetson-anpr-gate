#!/usr/bin/env python3
"""Record labelled webcam frames while you show plates (e.g. phone photos) to the camera.

Interactive: type the plate you are about to show and press Enter; frames are saved for
--seconds at --fps into samples/<session>/<PLATE>/. While recording, move the phone
(near/far, tilted, rotated). Then type the next plate.

  KOO990        label only
  KOO990 LT     label + country (ISO 2 letters, optional)
  -             record a block with NO plate (negatives)
  (empty line)  finish

A manifest.csv per session records file, label, country and what the OCR read live.
Run it in its own terminal (it needs the keyboard):
    cd ~/anpr && . .venv/bin/activate && python tools/record_samples.py
"""
import argparse
import csv
import os
import re
import sys
import threading
import time

import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)


class Camera(object):
    """Keeps reading frames in a thread so we always save the latest one (no stale buffer)."""

    def __init__(self, index, width, height, fps):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise SystemExit("cannot open /dev/video%d" % index)
        self.frame, self.stamp = None, 0.0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop)
        self.thread.daemon = True
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.stamp = f, time.time()
            else:
                time.sleep(0.05)

    def latest(self):
        with self.lock:
            return self.frame, self.stamp

    def close(self):
        self.running = False
        self.thread.join(1.0)
        self.cap.release()


def parse_label(line):
    """'koo 990 lt' -> ('KOO990', 'LT'); '-' -> ('_NONE', ''). Returns None if invalid."""
    parts = line.strip().upper().split()
    if parts == ["-"]:
        return "_NONE", ""
    country = ""
    if len(parts) >= 2 and re.match(r"^[A-Z]{2}$", parts[-1]):
        country = parts.pop()
    plate = re.sub(r"[^A-Z0-9]", "", "".join(parts))
    if not 2 <= len(plate) <= 10:
        return None
    return plate, country


def load_reader(backend):
    try:
        from anpr.inference.reader import PlateReader
        r = PlateReader.from_models_dir(os.path.join(ROOT, "models", "prepared"),
                                        os.path.join(ROOT, "models", "engines"), prefer=backend)
        for w in r.warnings:
            print("WARNING:", w)
        return r
    except Exception as exc:
        print("live OCR disabled: %s" % exc)
        return None


def record_block(cam, reader, out_dir, label, country, seconds, fps, writer, session_dir):
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    period = 1.0 / fps
    t_end = time.time() + seconds
    n, hits, last_stamp = 0, 0, 0.0
    next_t = time.time()
    while time.time() < t_end:
        now = time.time()
        if now < next_t:
            time.sleep(min(0.01, next_t - now))
            continue
        next_t += period
        frame, stamp = cam.latest()
        if frame is None or stamp == last_stamp:
            continue
        last_stamp = stamp
        name = "%s_%03d.jpg" % (time.strftime("%Y%m%d-%H%M%S", time.localtime(stamp)), n)
        path = os.path.join(out_dir, name)
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        text, conf, ctry, width = "", "", "", ""
        if reader is not None:
            reads = reader.read(frame)
            if reads:
                r = reads[0]
                text, conf, ctry, width = r.ocr.text, "%.3f" % r.ocr.confidence, r.ocr.country, r.det.width
                if label != "_NONE" and text == label:
                    hits += 1
        writer.writerow([os.path.relpath(path, session_dir), label, country, text, conf, ctry, width])
        n += 1
        left = max(0, int(t_end - time.time()))
        seen = ("%s %s w=%spx" % (text, conf, width)) if text else "(no plate)"
        sys.stdout.write("\r  %2ds left | frames %3d | OCR: %-28s" % (left, n, seen))
        sys.stdout.flush()
    print()
    if reader is not None and label != "_NONE" and n:
        print("  %s: OCR matched the label in %d/%d frames" % (label, hits, n))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "samples"))
    ap.add_argument("--session", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--seconds", type=float, default=15.0, help="recording time per plate")
    ap.add_argument("--fps", type=float, default=3.0, help="frames saved per second")
    ap.add_argument("--countdown", type=int, default=3, help="seconds to get ready after Enter")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--backend", default="auto", choices=["auto", "tensorrt", "cpu"])
    ap.add_argument("--no-ocr", action="store_true", help="do not run live OCR feedback")
    ap.add_argument("--plate", metavar="LABEL",
                    help="non-interactive: record one block for this label (e.g. 'KOO990 LT') and exit")
    args = ap.parse_args()

    session_dir = os.path.join(args.out, args.session)
    if not os.path.isdir(session_dir):
        os.makedirs(session_dir)
    reader = None if args.no_ocr else load_reader(args.backend)
    cam = Camera(args.camera, args.width, args.height, 30)
    time.sleep(1.5)  # let exposure settle

    manifest = os.path.join(session_dir, "manifest.csv")
    new = not os.path.exists(manifest)
    total, blocks = 0, 0
    with open(manifest, "a") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(["file", "label", "country", "ocr_text", "ocr_conf", "ocr_country", "plate_width_px"])
        print("Saving to %s  (%.0f s per plate, %.0f fps)" % (session_dir, args.seconds, args.fps))
        try:
            queue = [args.plate] if args.plate else None
            while True:
                if queue is not None:  # non-interactive: one block per --plate, then exit
                    if not queue:
                        break
                    line = queue.pop(0)
                else:
                    try:
                        line = input("\nPlate to show (e.g. KOO990 LT; '-' = no plate; Enter = finish): ")
                    except EOFError:
                        break
                if not line.strip():
                    break
                parsed = parse_label(line)
                if parsed is None:
                    print("  invalid plate text, try again")
                    continue
                label, country = parsed
                for s in range(args.countdown, 0, -1):
                    sys.stdout.write("\r  get ready... %d " % s)
                    sys.stdout.flush()
                    time.sleep(1)
                print("\r  RECORDING %s %s - move the phone: near/far, tilt, rotate" % (label, country))
                out_dir = os.path.join(session_dir, label)
                total += record_block(cam, reader, out_dir, label, country, args.seconds, args.fps,
                                      writer, session_dir)
                fh.flush()
                blocks += 1
        except KeyboardInterrupt:
            print()
        finally:
            cam.close()
    print("\nDone: %d block(s), %d frames in %s" % (blocks, total, session_dir))


if __name__ == "__main__":
    main()

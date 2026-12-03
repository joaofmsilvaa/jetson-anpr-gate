"""Installed model versions on the Nano (docs/DESIGN.md 7.7).

Layout: <models>/<version>/ holds everything the recognizer loads (detector + OCR ONNX, plate
config, TensorRT engines) plus MODEL.json; <models>/current and <models>/previous are links.

Installing a fine-tuned OCR model (the ZIP made by the Colab notebook):
  1. unpack; find the .onnx and the plate config
  2. check the plate config matches the running one (alphabet, slots, image size, regions)
  3. check the ONNX (input/outputs shapes, only operators of the original model, no Reshape
     allowzero) and prepare it for TensorRT 8.2 like the original: uint8 -> float input, opset -> 13
  4. measure plate accuracy of the current and the new model on the local dataset (ONNX Runtime)
  5. new version folder = current detector (copied) + new OCR; build the OCR engine
  6. smoke test the new folder with TensorRT; switch `current` (old one kept as `previous`)
The caller (the CLI) stops the recognizer before the engine build and always starts it again.
"""
import json
import os
import shutil
import tempfile
import time
import zipfile

import yaml

from anpr.common import onnx_wire
from anpr.inference.reader import DETECTOR_ONNX, OCR_CONFIG, OCR_ONNX

OCR_ENGINE = OCR_ONNX.replace(".onnx", ".engine")
DET_ENGINE = DETECTOR_ONNX.replace(".onnx", ".engine")
TARGET_OPSET = 13
# Operators of the published cct_s_v2_global model. Lowering the opset to 13 was checked only for
# these (none changes meaning between opset 13 and 15 as used here); anything else is refused.
SAFE_OPS = {"Add", "Cast", "Concat", "Conv", "Expand", "Gather", "MatMul", "MaxPool", "Mul", "Reshape", "Shape",
            "Sigmoid", "Slice", "Softmax", "Squeeze", "Tanh", "Tile", "Transpose"}
CONFIG_KEYS = ("max_plate_slots", "alphabet", "pad_char", "img_height", "img_width", "keep_aspect_ratio",
               "image_color_mode", "plate_regions")


class ModelError(Exception):
    """A check failed; the message says what to do."""


# ---- versions -----------------------------------------------------------------------------------

def _link_target(models_dir, name):
    try:
        return os.readlink(os.path.join(models_dir, name))
    except OSError:
        return None


def read_meta(version_dir):
    try:
        with open(os.path.join(version_dir, "MODEL.json")) as fh:
            return json.load(fh)
    except (IOError, OSError, ValueError):
        return {}


def write_meta(version_dir, meta):
    tmp = os.path.join(version_dir, "MODEL.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    os.rename(tmp, os.path.join(version_dir, "MODEL.json"))


def list_versions(models_dir):
    active, previous = _link_target(models_dir, "current"), _link_target(models_dir, "previous")
    out = []
    try:
        names = sorted(os.listdir(models_dir))
    except OSError:
        names = []
    for n in names:
        p = os.path.join(models_dir, n)
        if n in ("current", "previous") or os.path.islink(p) or not os.path.isdir(p):
            continue
        out.append({"name": n, "active": n == active, "previous": n == previous, "meta": read_meta(p),
                    "complete": all(os.path.exists(os.path.join(p, f)) for f in
                                    (DETECTOR_ONNX, DET_ENGINE, OCR_ONNX, OCR_ENGINE, OCR_CONFIG))})
    return out


def _set_link(models_dir, name, target):
    tmp = os.path.join(models_dir, name + ".tmp")
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(target, tmp)
    os.rename(tmp, os.path.join(models_dir, name))  # atomic replace


def activate(models_dir, version):
    """Point `current` at version (must be complete); the old one becomes `previous`."""
    vdir = os.path.join(models_dir, version)
    v = [x for x in list_versions(models_dir) if x["name"] == version]
    if not v:
        raise ModelError("version %s does not exist (see: list)" % version)
    if not v[0]["complete"]:
        raise ModelError("version %s is incomplete (missing model or engine files)" % version)
    old = _link_target(models_dir, "current")
    if old == version:
        return old
    if old:
        _set_link(models_dir, "previous", old)
    _set_link(models_dir, "current", version)
    meta = read_meta(vdir)
    meta["activated_at"] = time.time()
    write_meta(vdir, meta)
    return old


def rollback(models_dir):
    prev = _link_target(models_dir, "previous")
    if not prev:
        raise ModelError("there is no previous version to go back to")
    activate(models_dir, prev)
    return prev


# ---- package checks -----------------------------------------------------------------------------

def unpack(package, workdir):
    """ZIP or folder -> (onnx_path, plate_config_path, extra dict)."""
    if os.path.isdir(package):
        root = package
    elif zipfile.is_zipfile(package):
        root = os.path.join(workdir, "pkg")
        with zipfile.ZipFile(package) as zf:
            for m in zf.namelist():
                target = os.path.normpath(os.path.join(root, m))
                if not target.startswith(root + os.sep):
                    raise ModelError("unsafe path inside the ZIP: %s" % m)
            zf.extractall(root)
    else:
        raise ModelError("%s is neither a ZIP file nor a folder" % package)
    onnx, configs, results = [], [], None
    for base, _dirs, files in os.walk(root):
        for f in files:
            p = os.path.join(base, f)
            if f.endswith(".onnx"):
                onnx.append(p)
            elif f.endswith((".yaml", ".yml")):  # the plate config has an alphabet; the model config not
                try:
                    with open(p) as fh:
                        doc = yaml.safe_load(fh)
                except yaml.YAMLError:
                    doc = None
                if isinstance(doc, dict) and "alphabet" in doc:
                    configs.append(p)
            elif f == "results.json":
                results = p
    if len(onnx) != 1:
        raise ModelError("the package must contain exactly one .onnx file (found %d)" % len(onnx))
    if len(configs) != 1:
        raise ModelError("the package must contain exactly one plate config .yaml (found %d)" % len(configs))
    extra = {}
    if results:
        with open(results) as fh:
            try:
                extra = json.load(fh)
            except ValueError:
                extra = {}
    return onnx[0], configs[0], extra


def check_plate_config(new_path, current_path):
    with open(new_path) as fh:
        new = yaml.safe_load(fh) or {}
    with open(current_path) as fh:
        cur = yaml.safe_load(fh) or {}
    diffs = [k for k in CONFIG_KEYS if new.get(k) != cur.get(k)]
    if diffs:
        raise ModelError("the plate config differs from the installed one in: %s. Fine-tune with the same "
                         "plate config (the notebook does)." % ", ".join(diffs))


def prepare_ocr_onnx(buf):
    """Validate an exported OCR model and patch it for TensorRT 8.2. Returns (bytes, report)."""
    g = onnx_wire.graph_summary(buf)
    if len(g["inputs"]) != 1:
        raise ModelError("the model must have one input (found %d)" % len(g["inputs"]))
    name, elem, _pos, dims = g["inputs"][0]
    if list(dims[1:]) != [64, 128, 3]:
        raise ModelError("input must be N x 64 x 128 x 3 (channels last), found %s; export with the "
                         "default --onnx-data-format" % dims)
    if onnx_wire.ELEM_TYPES.get(elem) not in ("uint8", "float"):
        raise ModelError("input type must be uint8 or float, found %s" % onnx_wire.ELEM_TYPES.get(elem, elem))
    outs = dict((o[0], list(o[3][1:])) for o in g["outputs"])
    if outs.get("plate") != [10, 37] or outs.get("region") != [66]:
        raise ModelError("outputs must be plate (10 x 37) and region (66), found %s" % outs)
    ops = set(n[0] for n in g["nodes"])
    unknown = sorted(ops - SAFE_OPS)
    if unknown:
        raise ModelError("the model uses operators not in the original model: %s; it cannot be lowered to "
                         "opset %d safely" % (", ".join(unknown), TARGET_OPSET))
    for op, _ins, _outs, attrs in g["nodes"]:
        if op == "Reshape" and ("allowzero", 1) in attrs:
            raise ModelError("a Reshape uses allowzero=1, which TensorRT 8.2 does not support")
    opset = dict(g["opsets"]).get("")
    if opset is None or opset < TARGET_OPSET:
        raise ModelError("ONNX opset %s is too old (need %d or newer)" % (opset, TARGET_OPSET))
    out = buf
    if onnx_wire.ELEM_TYPES[elem] == "uint8":
        first = g["nodes"][0] if g["nodes"] else None
        if not first or first[0] != "Cast" or name not in first[1]:
            raise ModelError("uint8 input is not followed by a Cast; cannot switch it to float safely")
        out = onnx_wire.set_input_type(out, name, onnx_wire.ELEM_CODES["float"])
    if opset != TARGET_OPSET:
        out = onnx_wire.set_opset(out, TARGET_OPSET)
    return out, {"input": name, "input_type_was": onnx_wire.ELEM_TYPES[elem], "opset_was": opset,
                 "nodes": len(g["nodes"])}


# ---- accuracy on the local dataset -----------------------------------------------------------------

def dataset_items(conn, data_dir):
    rows = conn.execute("SELECT crop_path, plate_text, country FROM dataset_items ORDER BY id").fetchall()
    return [(os.path.join(data_dir, r["crop_path"]), r["plate_text"], r["country"]) for r in rows
            if os.path.exists(os.path.join(data_dir, r["crop_path"]))]


def evaluate(ocr_onnx, plate_config, items, batch=16):
    """Exact-match plate accuracy (and country accuracy where labelled) with ONNX Runtime on CPU."""
    import cv2
    from anpr.inference.backends import OrtBackend
    from anpr.inference.ocr import PlateConfig, PlateOcr
    from anpr.inference.regions import to_iso
    ocr = PlateOcr(OrtBackend(ocr_onnx), PlateConfig(plate_config), max_batch=batch)
    ok = ok_country = n_country = 0
    misses = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        crops = [cv2.imread(p) for p, _, _ in chunk]
        results = ocr.read([c for c in crops if c is not None])
        it = iter(results)
        for (path, text, country), crop in zip(chunk, crops):
            if crop is None:
                misses.append((os.path.basename(path), text, "<unreadable>"))
                continue
            r = next(it)
            if r.text == text:
                ok += 1
            else:
                misses.append((os.path.basename(path), text, r.text))
            if country:
                n_country += 1
                ok_country += 1 if to_iso(r.region) == country else 0
    n = len(items)
    return {"n": n, "plate_acc": (float(ok) / n) if n else None,
            "country_acc": (float(ok_country) / n_country) if n_country else None, "misses": misses[:20]}


# ---- install ------------------------------------------------------------------------------------------

def new_version_name(models_dir, label=None):
    base = time.strftime("ocr-%Y%m%d-%H%M") + ("-" + "".join(c for c in label if c.isalnum() or c in "-_")
                                               if label else "")
    name, n = base, 2
    while os.path.exists(os.path.join(models_dir, name)):
        name, n = "%s-%d" % (base, n), n + 1
    return name


def stage_version(models_dir, current_dir, ocr_bytes, plate_config, meta, name):
    """Create <models>/<name>/ with the current detector (copied, mtimes kept) and the new OCR."""
    vdir = os.path.join(models_dir, name)
    os.makedirs(vdir)
    for f in (DETECTOR_ONNX, DET_ENGINE):
        shutil.copy2(os.path.join(current_dir, f), os.path.join(vdir, f))
    with open(os.path.join(vdir, OCR_ONNX), "wb") as fh:
        fh.write(ocr_bytes)
    shutil.copyfile(plate_config, os.path.join(vdir, OCR_CONFIG))
    write_meta(vdir, meta)
    return vdir


def smoke_test(vdir, image_path, prefer="tensorrt"):
    """Load the version with TensorRT and read one image; returns (backends, texts)."""
    import cv2
    from anpr.inference.reader import PlateReader
    reader = PlateReader.from_models_dir(vdir, vdir, prefer=prefer)
    try:
        img = cv2.imread(image_path)
        reads = reader.read(img)
        return list(reader.backend_names), [r.ocr.text for r in reads]
    finally:
        for b in (reader.detector.backend, reader.ocr.backend):
            try:
                b.close()
            except Exception:
                pass


def temp_workdir(models_dir):
    return tempfile.mkdtemp(prefix=".install-", dir=models_dir)

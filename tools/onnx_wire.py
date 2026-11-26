"""Minimal, dependency-free reader/patcher for ONNX files (protobuf wire format).

The `onnx` Python package has no wheels for Python 3.6 on aarch64, so this module
walks the protobuf wire format directly. It only understands the few ModelProto
fields needed to inspect a graph and to patch an input's element type in place.

Usage:
    python3 tools/onnx_wire.py info  model.onnx
    python3 tools/onnx_wire.py set-input-type model.onnx out.onnx <input_name> float
    python3 tools/onnx_wire.py set-opset model.onnx out.onnx 13
"""
import sys

WT_VARINT, WT_I64, WT_LEN, WT_I32 = 0, 1, 2, 5

ELEM_TYPES = {1: "float", 2: "uint8", 3: "int8", 6: "int32", 7: "int64", 9: "bool", 10: "float16", 11: "double"}
ELEM_CODES = dict((v, k) for k, v in ELEM_TYPES.items())


def read_varint(buf, pos):
    result, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def iter_fields(buf, start=0, end=None):
    """Yield (field_number, wire_type, value, value_start, value_end).

    For varints `value` is the int; for length-delimited fields it is None and the
    payload lives in buf[value_start:value_end].
    """
    pos = start
    end = len(buf) if end is None else end
    while pos < end:
        key, pos = read_varint(buf, pos)
        field, wt = key >> 3, key & 7
        if wt == WT_VARINT:
            vs = pos
            val, pos = read_varint(buf, pos)
            yield field, wt, val, vs, pos
        elif wt == WT_LEN:
            ln, pos = read_varint(buf, pos)
            yield field, wt, None, pos, pos + ln
            pos += ln
        elif wt == WT_I64:
            yield field, wt, None, pos, pos + 8
            pos += 8
        elif wt == WT_I32:
            yield field, wt, None, pos, pos + 4
            pos += 4
        else:
            raise ValueError("unsupported wire type %d at %d" % (wt, pos))


def _str(buf, s, e):
    return bytes(buf[s:e]).decode("utf-8", "replace")


def _find_graph(buf):
    for f, wt, _, s, e in iter_fields(buf):
        if f == 7 and wt == WT_LEN:  # ModelProto.graph
            return s, e
    raise ValueError("no graph in model")


def _value_info(buf, s, e):
    """Parse ValueInfoProto -> (name, elem_type, elem_type_pos, dims)."""
    name, elem, elem_pos, dims = None, None, None, []
    for f, wt, _, vs, ve in iter_fields(buf, s, e):
        if f == 1:
            name = _str(buf, vs, ve)
        elif f == 2:  # TypeProto
            for f2, _, _, s2, e2 in iter_fields(buf, vs, ve):
                if f2 != 1:  # tensor_type
                    continue
                for f3, wt3, v3, s3, e3 in iter_fields(buf, s2, e2):
                    if f3 == 1 and wt3 == WT_VARINT:
                        elem, elem_pos = v3, (s3, e3)
                    elif f3 == 2:  # shape
                        for _, _, _, s4, e4 in iter_fields(buf, s3, e3):
                            d = "?"
                            for f5, wt5, v5, s5, e5 in iter_fields(buf, s4, e4):
                                if f5 == 1 and wt5 == WT_VARINT:
                                    d = v5
                                elif f5 == 2:
                                    d = _str(buf, s5, e5)
                            dims.append(d)
    return name, elem, elem_pos, dims


def graph_summary(buf):
    gs, ge = _find_graph(buf)
    inputs, outputs, nodes, inits = [], [], [], set()
    for f, wt, _, s, e in iter_fields(buf, gs, ge):
        if f == 5:  # initializer TensorProto; name is field 8
            for f2, _, _, s2, e2 in iter_fields(buf, s, e):
                if f2 == 8:
                    inits.add(_str(buf, s2, e2))
        elif f == 11:
            inputs.append(_value_info(buf, s, e))
        elif f == 12:
            outputs.append(_value_info(buf, s, e))
        elif f == 1:
            op, ins, outs, attrs = None, [], [], []
            for f2, _, _, s2, e2 in iter_fields(buf, s, e):
                if f2 == 1:
                    ins.append(_str(buf, s2, e2))
                elif f2 == 2:
                    outs.append(_str(buf, s2, e2))
                elif f2 == 4:
                    op = _str(buf, s2, e2)
                elif f2 == 5:
                    attrs.append(_attr(buf, s2, e2))
            nodes.append((op, ins, outs, attrs))
    inputs = [i for i in inputs if i[0] not in inits]
    opsets = []
    for f, _, _, s, e in iter_fields(buf):
        if f == 8:
            dom, ver = "", None
            for f2, wt2, v2, s2, e2 in iter_fields(buf, s, e):
                if f2 == 1:
                    dom = _str(buf, s2, e2)
                elif f2 == 2:
                    ver = v2
            opsets.append((dom, ver))
    return {"inputs": inputs, "outputs": outputs, "nodes": nodes, "opsets": opsets}


def _attr(buf, s, e):
    name, val = None, None
    for f, wt, v, vs, ve in iter_fields(buf, s, e):
        if f == 1:
            name = _str(buf, vs, ve)
        elif f == 3 and wt == WT_VARINT:
            val = v
    return name, val


def set_input_type(buf, input_name, elem_code):
    """Return a patched copy of buf with graph input `input_name` set to elem_code.

    Only single-byte varint values (codes < 128) are supported, so the protobuf
    lengths of all enclosing messages stay unchanged.
    """
    for name, elem, pos, _ in graph_summary(buf)["inputs"]:
        if name != input_name:
            continue
        s, e = pos
        if e - s != 1 or elem_code >= 128:
            raise ValueError("cannot patch multi-byte varint")
        out = bytearray(buf)
        out[s] = elem_code
        return bytes(out)
    raise KeyError("input %r not found" % input_name)


def set_opset(buf, version, domain=""):
    """Return a copy of buf with the opset_import for `domain` set to `version`.

    Caller is responsible for checking the graph uses no op whose semantics changed
    between the two versions. Only single-byte varints are supported.
    """
    for f, _, _, s, e in iter_fields(buf):
        if f != 8:  # ModelProto.opset_import
            continue
        dom, vpos = "", None
        for f2, wt2, _, s2, e2 in iter_fields(buf, s, e):
            if f2 == 1:
                dom = _str(buf, s2, e2)
            elif f2 == 2 and wt2 == WT_VARINT:
                vpos = (s2, e2)
        if dom == domain and vpos is not None:
            if vpos[1] - vpos[0] != 1 or version >= 128:
                raise ValueError("cannot patch multi-byte varint")
            out = bytearray(buf)
            out[vpos[0]] = version
            return bytes(out)
    raise KeyError("opset for domain %r not found" % domain)


def _fmt_vi(vi):
    name, elem, _, dims = vi
    return "%s %s %s" % (name, ELEM_TYPES.get(elem, elem), dims)


def main(argv):
    cmd, path = argv[1], argv[2]
    with open(path, "rb") as fh:
        buf = fh.read()
    if cmd == "info":
        g = graph_summary(buf)
        print("opsets:", g["opsets"])
        for vi in g["inputs"]:
            print("input :", _fmt_vi(vi))
        for vi in g["outputs"]:
            print("output:", _fmt_vi(vi))
        counts = {}
        for op, _, _, _ in g["nodes"]:
            counts[op] = counts.get(op, 0) + 1
        print("nodes :", len(g["nodes"]), sorted(counts.items()))
        print("first nodes:")
        for n in g["nodes"][:8]:
            print("  ", n)
    elif cmd == "set-input-type":
        out_path, name, typ = argv[3], argv[4], argv[5]
        patched = set_input_type(buf, name, ELEM_CODES[typ])
        with open(out_path, "wb") as fh:
            fh.write(patched)
        print("wrote", out_path)
    elif cmd == "set-opset":
        out_path, ver = argv[3], int(argv[4])
        with open(out_path, "wb") as fh:
            fh.write(set_opset(buf, ver))
        print("wrote", out_path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)

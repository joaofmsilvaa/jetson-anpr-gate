"""Inference backends with one interface: `infer(x) -> {output_name: array}`.

* TrtBackend: TensorRT engine (.engine built on this Nano with trtexec). Main path.
* OrtBackend: ONNX Runtime on the CPU. Fallback when no engine exists or it fails
  to load, and the reference used to check TensorRT results.

Each model used here has exactly one input tensor.
"""
import logging
import os

import numpy as np

log = logging.getLogger(__name__)


class Backend(object):
    name = "base"
    input_name = None
    output_names = ()

    def infer(self, x):
        raise NotImplementedError

    def close(self):
        pass


class OrtBackend(Backend):
    name = "onnxruntime-cpu"

    def __init__(self, onnx_path, threads=None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if threads:
            opts.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.uint8 if "uint8" in inp.type else np.float32
        self.output_names = tuple(o.name for o in self.session.get_outputs())
        self.path = onnx_path

    def infer(self, x):
        x = np.ascontiguousarray(x, dtype=self.input_dtype)
        outs = self.session.run(list(self.output_names), {self.input_name: x})
        return dict(zip(self.output_names, outs))


class TrtBackend(Backend):
    name = "tensorrt"

    def __init__(self, engine_path):
        import tensorrt as trt

        from anpr.inference import cuda_rt

        self._trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as fh:
            self.engine = self.runtime.deserialize_cuda_engine(fh.read())
        if self.engine is None:
            raise RuntimeError("failed to deserialize %s" % engine_path)
        self.context = self.engine.create_execution_context()
        self.path = engine_path

        self.bindings = []  # (index, name, is_input, np dtype, max shape, buffer)
        outs = []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            is_input = self.engine.binding_is_input(i)
            dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(i)))
            shape = tuple(self.engine.get_binding_shape(i))
            if -1 in shape:
                if is_input:
                    shape = tuple(self.engine.get_profile_shape(0, i)[2])  # max of profile 0
                else:
                    shape = None  # resolved after the input max shape is set
            self.bindings.append([i, name, is_input, dtype, shape, None])
            if is_input:
                self.input_name = name
                self.input_dtype = dtype
            else:
                outs.append(name)
        self.output_names = tuple(outs)

        # Resolve output max shapes by setting the input to its max shape once.
        inp = self._input_binding()
        if self.engine.has_implicit_batch_dimension:
            raise RuntimeError("implicit-batch engines are not supported")
        self.context.set_binding_shape(inp[0], inp[4])
        for b in self.bindings:
            if b[4] is None:
                b[4] = tuple(self.context.get_binding_shape(b[0]))
            b[5] = cuda_rt.DeviceBuffer(int(np.prod(b[4])) * b[3].itemsize)
        self._ptrs = [b[5].ptr for b in self.bindings]

    def _input_binding(self):
        for b in self.bindings:
            if b[2]:
                return b
        raise RuntimeError("engine has no input")

    def infer(self, x):
        inp = self._input_binding()
        x = np.ascontiguousarray(x, dtype=inp[3])
        if x.ndim != len(inp[4]):
            raise ValueError("input rank %d, engine expects %d" % (x.ndim, len(inp[4])))
        if any(a > b for a, b in zip(x.shape, inp[4])):
            raise ValueError("input shape %s exceeds engine max %s" % (x.shape, inp[4]))
        if not self.context.set_binding_shape(inp[0], x.shape):
            raise ValueError("engine rejected input shape %s" % (x.shape,))
        inp[5].upload(x)
        if not self.context.execute_v2(self._ptrs):
            raise RuntimeError("TensorRT execution failed")
        result = {}
        for b in self.bindings:
            if b[2]:
                continue
            out = np.empty(tuple(self.context.get_binding_shape(b[0])), dtype=b[3])
            b[5].download(out)
            result[b[1]] = out
        return result

    def close(self):
        for b in self.bindings:
            if b[5] is not None:
                b[5].close()
        self.context = None
        self.engine = None


def make_backend(onnx_path, engine_path=None, prefer="auto"):
    """Pick a backend: TensorRT when the engine exists and loads, else ONNX Runtime CPU.

    prefer: "auto" | "tensorrt" | "cpu". Returns (backend, warning_or_None).
    """
    if prefer in ("auto", "tensorrt") and engine_path:
        if os.path.exists(engine_path):
            try:
                return TrtBackend(engine_path), None
            except Exception as exc:  # fall back below
                warning = "TensorRT engine %s failed to load (%s); using CPU" % (engine_path, exc)
                if prefer == "tensorrt":
                    raise
        else:
            warning = "TensorRT engine %s not found; using CPU" % engine_path
            if prefer == "tensorrt":
                raise IOError(warning)
        log.warning(warning)
        return OrtBackend(onnx_path), warning
    return OrtBackend(onnx_path), None

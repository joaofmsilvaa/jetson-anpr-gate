"""Command-line wrapper; the code lives in anpr/common/onnx_wire.py (also used by anpr.models).

    python3 tools/onnx_wire.py info  model.onnx
    python3 tools/onnx_wire.py set-input-type model.onnx out.onnx <input_name> float
    python3 tools/onnx_wire.py set-opset model.onnx out.onnx 13
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anpr.common.onnx_wire import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv)

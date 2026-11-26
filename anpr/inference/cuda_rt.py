"""Tiny ctypes binding to the CUDA runtime (only what TensorRT inference needs).

pycuda is not installed on the Nano and compiling it is slow, so the handful of
calls we need (malloc, free, synchronous copies) go straight to libcudart.
"""
import ctypes
import ctypes.util

_H2D = 1  # cudaMemcpyHostToDevice
_D2H = 2  # cudaMemcpyDeviceToHost

_CANDIDATES = [
    "libcudart.so",
    "/usr/local/cuda/lib64/libcudart.so",
    "/usr/local/cuda-10.2/targets/aarch64-linux/lib/libcudart.so.10.2",
]


class CudaError(RuntimeError):
    pass


def _load():
    names = list(_CANDIDATES)
    found = ctypes.util.find_library("cudart")
    if found:
        names.insert(0, found)
    last = None
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            last = exc
    raise CudaError("cannot load libcudart: %s" % last)


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _load()
        _lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        _lib.cudaFree.argtypes = [ctypes.c_void_p]
        _lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _lib.cudaGetErrorString.restype = ctypes.c_char_p
    return _lib


def _check(code, what):
    if code != 0:
        msg = lib().cudaGetErrorString(code)
        raise CudaError("%s failed: %s (%d)" % (what, msg.decode() if msg else "?", code))


class DeviceBuffer(object):
    """A block of GPU memory freed when the object is closed or collected."""

    def __init__(self, nbytes):
        self.nbytes = int(nbytes)
        ptr = ctypes.c_void_p()
        _check(lib().cudaMalloc(ctypes.byref(ptr), self.nbytes), "cudaMalloc")
        self.ptr = ptr.value

    def upload(self, array):
        """Copy a C-contiguous numpy array to the device."""
        if array.nbytes > self.nbytes:
            raise ValueError("array larger than device buffer")
        _check(lib().cudaMemcpy(self.ptr, array.ctypes.data, array.nbytes, _H2D), "cudaMemcpy H2D")

    def download(self, array):
        """Copy device memory into a preallocated C-contiguous numpy array."""
        if array.nbytes > self.nbytes:
            raise ValueError("array larger than device buffer")
        _check(lib().cudaMemcpy(array.ctypes.data, self.ptr, array.nbytes, _D2H), "cudaMemcpy D2H")

    def close(self):
        if self.ptr:
            lib().cudaFree(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown
            pass

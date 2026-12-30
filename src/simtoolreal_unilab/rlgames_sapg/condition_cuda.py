"""SAPG coefficient lookup. Forward is ordinary indexing, backward is an ordered gather.

One block handles eight columns. Each warp reads the IDs for 32 rows,
skips inactive halves and stores selected contributions in shared memory.
The consumer visits nonempty halves in order, preserving every FP32 sum.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache

import torch
from cuda.bindings import nvrtc

_SOURCE = rb"""
extern "C" __global__ void sapg_vjp(
    const long long* __restrict__ ids, const float* __restrict__ dy,
    float* __restrict__ dst, int n, int pitch, int width) {
    constexpr int rows = 512;
    constexpr int cols = 8;
    __shared__ float tile[rows][cols];
    __shared__ unsigned masks[rows / 32];
    const int group = blockIdx.x / 4;
    const int col_base = blockIdx.x % 4 * cols;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int col = col_base + lane % cols;
    float acc = 0.0f;
    for (int base = 0; base < n; base += rows) {
        const int start = 32 * warp;
        const int idx = base + start + lane;
        unsigned mask = __ballot_sync(0xffffffff, idx < n && ids[idx] == group);
        if (lane == 0) masks[warp] = mask;
        #pragma unroll
        for (int half = 0; half < 32; half += 16) {
            if (mask & (0xffffu << half)) {
                #pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    const int r = half + j + lane / cols;
                    float v = 0.0f;
                    if ((mask & (1u << r)) && col < width)
                        v = dy[(base + start + r) * pitch + col];
                    tile[start + r][lane % cols] = v;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            const bool used = masks[lane / 2] & (0xffffu << (16 * (lane % 2)));
            unsigned active = __ballot_sync(0xffffffff, used);
            if (lane < cols) {
                while (active) {
                    const int offset = 16 * (__ffs(active) - 1);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        acc = __fadd_rn(acc, tile[offset + j][lane]);
                    active &= active - 1;
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < cols && col < width) dst[group * width + col] = acc;
}
"""


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"SAPG condition kernel: {code!r}")
    if values:
        return values[0]


@lru_cache(maxsize=None)
def _cubin(major, minor):
    arch = f"--gpu-architecture=sm_{major}{minor}".encode()
    options = [arch, b"--std=c++17", b"--ftz=false"]
    program = _checked(nvrtc.nvrtcCreateProgram(_SOURCE, b"sapg_condition.cu", 0, [], []))
    try:
        (code,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(code):
            log = bytearray(_checked(nvrtc.nvrtcGetProgramLogSize(program)))
            _checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace"))
        binary = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(program)))
        _checked(nvrtc.nvrtcGetCUBIN(program, binary))
        return bytes(binary)
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(program))


def _check_driver(status):
    if status != 0:
        raise RuntimeError(f"SAPG CUDA driver error {status}")


@lru_cache(maxsize=None)
def _kernel(device):
    # The training process uses one PyTorch primary context per device.
    # Load just the three stable driver entry points needed here. The full
    # Python driver binding also probes APIs newer than the CUDA 13.0 host.
    cuda = ctypes.CDLL("libcuda.so.1")
    ptr = ctypes.c_void_p
    uint = ctypes.c_uint
    cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ptr), ptr]
    cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
    cuda.cuLaunchKernel.argtypes = [ptr, *([uint] * 7), ptr, ctypes.POINTER(ptr), ptr]
    module, kernel = ptr(), ptr()
    image = _cubin(*torch.cuda.get_device_capability(device))
    _check_driver(cuda.cuModuleLoadData(ctypes.byref(module), image))
    _check_driver(cuda.cuModuleGetFunction(ctypes.byref(kernel), module, b"sapg_vjp"))
    return cuda.cuLaunchKernel, module, kernel


class _Args(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.c_void_p),
        ("dy", ctypes.c_void_p),
        ("dst", ctypes.c_void_p),
        ("count", ctypes.c_int),
        ("pitch", ctypes.c_int),
        ("width", ctypes.c_int),
    ]


_OFFSETS = tuple(getattr(_Args, name).offset for name, _ in _Args._fields_)
_Pointers = ctypes.c_void_p * len(_OFFSETS)


def supports(ids, dy):
    n, width = dy.shape
    return (
        ids.shape == (n,)
        and ids.dtype == torch.int64
        and ids.is_contiguous()
        and not ids.is_neg()
        and ids.device == dy.device
        and dy.is_cuda
        and dy.dtype == torch.float32
        and not dy.is_neg()
        and 0 < n <= 262144
        and width in (29, 32)
        and dy.stride(1) == 1
        and width <= dy.stride(0) <= 256
    )


def backward(ids, dy):
    if not supports(ids, dy):
        raise ValueError("Expected CUDA SAPG IDs and an FP32 row slice")
    n, width = dy.shape
    with torch.cuda.device(dy.device):
        # A fresh autograd worker can inherit the stream but have no driver
        # context. The guard alone skips binding when the device is unchanged.
        torch.cuda.set_device(dy.device)
        launch, _, kernel = _kernel(dy.device)
        stream = torch.cuda.current_stream(dy.device)
        out = dy.new_empty(6, width)
        args = _Args(ids.data_ptr(), dy.data_ptr(), out.data_ptr(), n, dy.stride(0), width)
        base = ctypes.addressof(args)
        params = _Pointers(*(base + offset for offset in _OFFSETS))
        _check_driver(launch(kernel, 24, 1, 1, 512, 1, 1, 0, stream.cuda_stream, params, None))
    return out

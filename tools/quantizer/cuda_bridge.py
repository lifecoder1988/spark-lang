"""Zero-dependency ctypes bridge to GPU-accelerated libspark_quant.so (CUDA 13 sm_121a Viterbi EXL3)."""
from __future__ import annotations

import ctypes
import os

import numpy as np

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_SEARCHED: bool = False


def load_cuda_quant_lib(explicit_path: str | None = None) -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_SEARCHED
    if explicit_path:
        lib = ctypes.CDLL(explicit_path)
        _configure_sig(lib)
        return lib
    if _LIB_SEARCHED:
        return _LIB_CACHE
    _LIB_SEARCHED = True

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.environ.get("SPARK_QUANT_LIB", ""),
        os.path.join(repo_root, "engine", "build", "libspark_quant.so"),
        os.path.expanduser("~/spark-lang/engine/build/libspark_quant.so"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            try:
                lib = ctypes.CDLL(p)
                _configure_sig(lib)
                _LIB_CACHE = lib
                return lib
            except OSError:
                continue
    return None


def _configure_sig(lib: ctypes.CDLL) -> None:
    lib.spark_exl3_quantize_f32.argtypes = [
        ctypes.c_void_p,  # w_host_f32
        ctypes.c_void_p,  # h_diag_host_f32 (nullable)
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # bpw_x100
        ctypes.c_uint64,  # seed
        ctypes.c_void_p,  # out_tiles_packed
        ctypes.c_void_p,  # out_tile_scales_f16
        ctypes.c_void_p,  # out_su
        ctypes.c_void_p,  # out_sv
        ctypes.POINTER(ctypes.c_float),  # out_mse
        ctypes.POINTER(ctypes.c_float),  # out_cos
    ]
    lib.spark_exl3_quantize_f32.restype = ctypes.c_int
    if hasattr(lib, "spark_exl3_quantize_f32_ex"):
        lib.spark_exl3_quantize_f32_ex.argtypes = [
            ctypes.c_void_p,  # w_host_f32
            ctypes.c_void_p,  # h_diag_host_f32 (nullable)
            ctypes.c_int,     # N
            ctypes.c_int,     # K
            ctypes.c_int,     # bpw_x100
            ctypes.c_int,     # beam_width
            ctypes.c_uint64,  # seed
            ctypes.c_void_p,  # out_tiles_packed
            ctypes.c_void_p,  # out_tile_scales_f16
            ctypes.c_void_p,  # out_su
            ctypes.c_void_p,  # out_sv
            ctypes.POINTER(ctypes.c_float),  # out_mse
            ctypes.POINTER(ctypes.c_float),  # out_cos
        ]
        lib.spark_exl3_quantize_f32_ex.restype = ctypes.c_int
    if hasattr(lib, "spark_exl3_quantize_block_f32"):
        lib.spark_exl3_quantize_block_f32.argtypes = [
            ctypes.c_void_p,  # w_host_f32
            ctypes.c_void_p,  # h_diag_host_f32
            ctypes.c_void_p,  # su_host
            ctypes.c_void_p,  # sv_host
            ctypes.c_int,     # N
            ctypes.c_int,     # B
            ctypes.c_int,     # bpw_x100
            ctypes.c_int,     # beam_width
            ctypes.c_void_p,  # out_tiles_packed
            ctypes.c_void_p,  # out_tile_scales_f16
            ctypes.c_void_p,  # out_recon_f32
        ]
        lib.spark_exl3_quantize_block_f32.restype = ctypes.c_int


def quantize_matrix_exl3_cuda(
    weight_f32: np.ndarray,
    bpw_x100: int,
    hessian_diag: np.ndarray | None = None,
    seed: int = 1214,
    beam_width: int = 32,
) -> tuple[bytes, bytes, bytes, float, float] | None:
    """Run GPU-accelerated Viterbi EXL3 quantizer if libspark_quant.so is available; else return None."""
    lib = load_cuda_quant_lib()
    if lib is None:
        return None

    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    n, k = w.shape
    row_bits = (16 * bpw_x100) // 100
    tile_bytes = (16 * row_bits) // 8
    n_tiles = (n // 16) * (k // 16)

    out_tiles = np.empty(n_tiles * tile_bytes, dtype=np.uint8)
    out_scales = np.empty(n_tiles, dtype=np.uint16)
    out_su = np.empty(n, dtype=np.int8)
    out_sv = np.empty(k, dtype=np.int8)
    mse = ctypes.c_float(0.0)
    cos = ctypes.c_float(0.0)

    h_ptr = None
    h_arr = None
    if hessian_diag is not None:
        h_arr = np.ascontiguousarray(hessian_diag, dtype=np.float32)
        h_ptr = h_arr.ctypes.data

    if hasattr(lib, "spark_exl3_quantize_f32_ex"):
        rc = lib.spark_exl3_quantize_f32_ex(
            w.ctypes.data,
            h_ptr,
            int(n),
            int(k),
            int(bpw_x100),
            int(beam_width),
            ctypes.c_uint64(seed),
            out_tiles.ctypes.data,
            out_scales.ctypes.data,
            out_su.ctypes.data,
            out_sv.ctypes.data,
            ctypes.byref(mse),
            ctypes.byref(cos),
        )
    else:
        rc = lib.spark_exl3_quantize_f32(
            w.ctypes.data,
            h_ptr,
            int(n),
            int(k),
            int(bpw_x100),
            ctypes.c_uint64(seed),
            out_tiles.ctypes.data,
            out_scales.ctypes.data,
            out_su.ctypes.data,
            out_sv.ctypes.data,
            ctypes.byref(mse),
            ctypes.byref(cos),
        )
    if rc == -3:
        # Device unavailable or transient GPU OOM -> fall back cleanly to CPU Viterbi
        return None
    if rc != 0:
        raise RuntimeError(f"spark_exl3_quantize_f32 failed with code {rc}")

    return (
        out_tiles.tobytes(),
        out_scales.tobytes(),
        out_su.tobytes() + out_sv.tobytes(),
        float(mse.value),
        float(cos.value),
    )


def quantize_block_exl3_cuda(
    w_blk_f32: np.ndarray,
    su: np.ndarray,
    sv_blk: np.ndarray,
    bpw_x100: int,
    hessian_diag: np.ndarray | None = None,
    beam_width: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """GPU-accelerated [N, B] block quantizer for Block-LDL (LDLQ) error feedback."""
    lib = load_cuda_quant_lib()
    if lib is None or not hasattr(lib, "spark_exl3_quantize_block_f32"):
        return None
    w = np.ascontiguousarray(w_blk_f32, dtype=np.float32)
    su_c = np.ascontiguousarray(su, dtype=np.int8)
    sv_c = np.ascontiguousarray(sv_blk, dtype=np.int8)
    n, b = w.shape
    nt_n, nt_b = n // 16, b // 16
    row_bits = (16 * bpw_x100) // 100
    tile_bytes = (16 * row_bits) // 8
    out_tiles = np.empty((nt_n, nt_b, tile_bytes), dtype=np.uint8)
    out_scales = np.empty((nt_n, nt_b), dtype=np.float16)
    out_recon = np.empty((n, b), dtype=np.float32)

    h_ptr = None
    h_arr = None
    if hessian_diag is not None:
        h_arr = np.ascontiguousarray(hessian_diag, dtype=np.float32)
        h_ptr = h_arr.ctypes.data

    rc = lib.spark_exl3_quantize_block_f32(
        w.ctypes.data,
        h_ptr,
        su_c.ctypes.data,
        sv_c.ctypes.data,
        int(n),
        int(b),
        int(bpw_x100),
        int(beam_width),
        out_tiles.ctypes.data,
        out_scales.ctypes.data,
        out_recon.ctypes.data,
    )
    if rc == -3:
        return None
    if rc != 0:
        raise RuntimeError(f"spark_exl3_quantize_block_f32 failed with code {rc}")
    return out_tiles, out_scales, out_recon

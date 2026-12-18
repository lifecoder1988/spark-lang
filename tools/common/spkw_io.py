"""Binary I/O for .spkw v1, .spko v1, and .spke v1 formats.

Exact struct-for-struct binary compatibility with engine/include/spark/spkw_abi.hpp.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

SPKW_MAGIC = b"SPKW0001"
SPKO_MAGIC = b"SPKO0001"
SPKE_MAGIC = b"SPKE0001"
PAGE_ALIGN = 4096

# C++ struct layouts (#pragma pack(push, 1))
SPKW_HEADER_FMT = "<8sIIIIIIQQQQ"   # 64 bytes
SPKW_ENTRY_FMT  = "<80sII4qIIQQQQQQ" # 176 bytes
SPKO_HEADER_FMT = "<8sIIQQQQ2Q"      # 64 bytes
SPKE_HEADER_FMT = "<8sIIQIIIIQ2Q"    # 64 bytes

assert struct.calcsize(SPKW_HEADER_FMT) == 64
assert struct.calcsize(SPKW_ENTRY_FMT) == 176
assert struct.calcsize(SPKO_HEADER_FMT) == 64
assert struct.calcsize(SPKE_HEADER_FMT) == 64


class ParallelMode(IntEnum):
    SINGLE = 0
    TP_EP_2X = 1
    EP_3X = 2


class TensorDType(IntEnum):
    FP32 = 0
    BF16 = 1
    FP16 = 2
    MXFP8_UE8M0 = 3
    MXFP4_UE8M0 = 4
    EXL3_TRELLIS = 5
    UINT8 = 6
    INT32 = 7


def align4k(n: int) -> int:
    return (n + PAGE_ALIGN - 1) & ~(PAGE_ALIGN - 1)


@dataclass
class TensorRecord:
    name: str
    dtype: TensorDType
    shape: tuple[int, ...]
    data: bytes
    scale: bytes = b""
    aux: bytes = b""
    bpw_x100: int = 0
    flags: int = 0


def _pack_entry(
    rec: TensorRecord,
    data_off: int,
    scale_off: int,
    aux_off: int,
) -> bytes:
    name_b = rec.name.encode("utf-8")
    if len(name_b) >= 80:
        raise ValueError(f"Tensor name exceeds 79 bytes: {rec.name}")
    name_padded = name_b + b"\x00" * (80 - len(name_b))
    if len(rec.shape) > 4:
        raise ValueError(f"Tensor rank exceeds 4D ({len(rec.shape)}): {rec.name}")
    shape4 = list(rec.shape) + [0] * (4 - len(rec.shape))
    return struct.pack(
        SPKW_ENTRY_FMT,
        name_padded,
        int(rec.dtype),
        len(rec.shape),
        shape4[0], shape4[1], shape4[2], shape4[3],
        int(rec.bpw_x100),
        int(rec.flags),
        data_off,
        len(rec.data),
        scale_off,
        len(rec.scale),
        aux_off,
        len(rec.aux),
    )


def write_spkw(
    path: str,
    config: dict[str, Any],
    records: list[TensorRecord],
    world_size: int,
    rank: int,
    parallel_mode: ParallelMode,
) -> int:
    """Write a 4096B page-aligned .spkw v1 rank weight file. Returns total bytes written."""
    cfg_bytes = json.dumps(config, separators=(",", ":")).encode("utf-8")
    cfg_off = 64
    table_off = align4k(cfg_off + len(cfg_bytes))
    data_off = align4k(table_off + len(records) * 176)

    cur = data_off
    entries: list[bytes] = []
    layout: list[tuple[int, bytes]] = []
    for rec in records:
        d_off = cur
        layout.append((d_off, rec.data))
        cur = align4k(cur + len(rec.data))

        s_off = 0
        if rec.scale:
            s_off = cur
            layout.append((s_off, rec.scale))
            cur = align4k(cur + len(rec.scale))

        a_off = 0
        if rec.aux:
            a_off = cur
            layout.append((a_off, rec.aux))
            cur = align4k(cur + len(rec.aux))

        entries.append(_pack_entry(rec, d_off, s_off, a_off))

    header = struct.pack(
        SPKW_HEADER_FMT,
        SPKW_MAGIC,
        1,
        world_size,
        rank,
        int(parallel_mode),
        len(records),
        0,
        cfg_off,
        len(cfg_bytes),
        table_off,
        data_off,
    )

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(cfg_bytes)
        f.seek(table_off)
        for ent in entries:
            f.write(ent)
        for off, blob in layout:
            f.seek(off)
            f.write(blob)
        if cur > f.tell():
            f.truncate(cur)
    return cur


class StreamingSpkwWriter:
    """Zero-RAM-accumulation streaming .spkw v1 writer for multi-hundred-GB checkpoints.

    Pre-reserves a fixed-size tensor entry table at the front of the file (determined by
    `max_entries`) and streams each tensor's 4096B-aligned data/scale/aux blobs directly
    to NVMe so Python peak RAM stays under ~2 GiB even when packing 200+ GiB checkpoints.
    """

    def __init__(
        self,
        path: str,
        config: dict[str, Any],
        world_size: int,
        rank: int,
        parallel_mode: ParallelMode,
        max_entries: int,
    ) -> None:
        self.path = path
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.parallel_mode = parallel_mode
        self.max_entries = max(1, int(max_entries))

        self.cfg_bytes = json.dumps(config, separators=(",", ":")).encode("utf-8")
        self.cfg_off = 64
        self.table_off = align4k(self.cfg_off + len(self.cfg_bytes))
        self.data_off = align4k(self.table_off + self.max_entries * 176)
        self.cur = self.data_off
        self.entries: list[bytes] = []
        self._fadvise_done = 0
        self._fadvise_step = 256 * 1024 * 1024  # drop written page cache every 256 MiB on unified-RAM hosts

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._tmp_path = path + ".tmp"
        self._f = open(self._tmp_path, "wb")
        self._f.seek(self.cfg_off)
        self._f.write(self.cfg_bytes)
        self._f.seek(self.data_off)

    def _maybe_drop_page_cache(self, force: bool = False) -> None:
        if self._f is None:
            return
        if not force and (self.cur - self._fadvise_done) < self._fadvise_step:
            return
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            self._f.flush()
            fd = self._f.fileno()
            if hasattr(os, "fdatasync"):
                try:
                    os.fdatasync(fd)
                except OSError:
                    pass
            try:
                length = 0 if force else max(0, self.cur - self._fadvise_done)
                offset = 0 if force else self._fadvise_done
                os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            self._fadvise_done = self.cur

    def write_record(self, rec: TensorRecord) -> None:
        if len(self.entries) >= self.max_entries:
            raise RuntimeError(
                f"StreamingSpkwWriter exceeded max_entries={self.max_entries} on {self.path}"
            )
        d_off = self.cur
        self._f.seek(d_off)
        self._f.write(rec.data)
        self.cur = align4k(d_off + len(rec.data))

        s_off = 0
        if rec.scale:
            s_off = self.cur
            self._f.seek(s_off)
            self._f.write(rec.scale)
            self.cur = align4k(s_off + len(rec.scale))

        a_off = 0
        if rec.aux:
            a_off = self.cur
            self._f.seek(a_off)
            self._f.write(rec.aux)
            self.cur = align4k(a_off + len(rec.aux))

        self.entries.append(_pack_entry(rec, d_off, s_off, a_off))
        self._maybe_drop_page_cache(force=False)

    def close(self) -> int:
        if self._f is None:
            return self.cur
        if self.cur > self._f.tell():
            self._f.truncate(self.cur)
        header = struct.pack(
            SPKW_HEADER_FMT,
            SPKW_MAGIC,
            1,
            self.world_size,
            self.rank,
            int(self.parallel_mode),
            len(self.entries),
            0,
            self.cfg_off,
            len(self.cfg_bytes),
            self.table_off,
            self.data_off,
        )
        self._f.seek(0)
        self._f.write(header)
        self._f.seek(self.table_off)
        for ent in self.entries:
            self._f.write(ent)
        self._maybe_drop_page_cache(force=True)
        self._f.flush()
        self._f.close()
        self._f = None
        os.replace(self._tmp_path, self.path)
        return self.cur

    def abort(self) -> None:
        """Close and discard incomplete .tmp file without writing a valid SPKW header."""
        if self._f is not None:
            self._f.close()
            self._f = None
        if os.path.exists(self._tmp_path):
            try:
                os.remove(self._tmp_path)
            except OSError:
                pass


def write_spko(
    path: str,
    meta: dict[str, Any],
    records: list[TensorRecord],
) -> int:
    """Write a portable .spko v1 abliteration overlay file (2x & 3x Spark compatible)."""
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    meta_off = 64
    table_off = align4k(meta_off + len(meta_bytes))
    data_off = align4k(table_off + len(records) * 176)

    cur = data_off
    entries: list[bytes] = []
    layout: list[tuple[int, bytes]] = []
    for rec in records:
        d_off = cur
        layout.append((d_off, rec.data))
        cur = align4k(cur + len(rec.data))

        s_off = 0
        if rec.scale:
            s_off = cur
            layout.append((s_off, rec.scale))
            cur = align4k(cur + len(rec.scale))

        entries.append(_pack_entry(rec, d_off, s_off, 0))

    header = struct.pack(
        SPKO_HEADER_FMT,
        SPKO_MAGIC,
        1,
        len(records),
        meta_off,
        len(meta_bytes),
        table_off,
        data_off,
        0,
        0,
    )

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        f.seek(table_off)
        for ent in entries:
            f.write(ent)
        for off, blob in layout:
            f.seek(off)
            f.write(blob)
        if cur > f.tell():
            f.truncate(cur)
    return cur


def write_spke_header(
    f,
    layer_id: int,
    num_embeddings: int,
    head_dim: int = 256,
    block_size: int = 32,
) -> int:
    """Write 4096B-aligned .spke v1 NVMe Engram header; returns data_offset (4096)."""
    row_stride = head_dim + (head_dim // block_size)
    hdr = struct.pack(
        SPKE_HEADER_FMT,
        SPKE_MAGIC,
        1,
        layer_id,
        num_embeddings,
        head_dim,
        block_size,
        row_stride,
        0,
        4096,
        0,
        0,
    )
    f.seek(0)
    f.write(hdr)
    f.write(b"\x00" * (4096 - len(hdr)))
    return 4096

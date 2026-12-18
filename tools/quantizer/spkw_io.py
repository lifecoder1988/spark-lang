"""Backwards-compatible re-export of shared .spkw/.spko/.spke binary I/O.

Canonical implementation lives in `tools.common.spkw_io`.
"""
from tools.common.spkw_io import (  # noqa: F401
    PAGE_ALIGN,
    SPKE_HEADER_FMT,
    SPKE_MAGIC,
    SPKO_HEADER_FMT,
    SPKO_MAGIC,
    SPKW_ENTRY_FMT,
    SPKW_HEADER_FMT,
    SPKW_MAGIC,
    ParallelMode,
    SpkoContainer,
    SpkwContainer,
    StreamingSpkwWriter,
    TensorDType,
    TensorRecord,
    align4k,
    compute_header_crc32,
    read_spko,
    read_spkw,
    write_spke_header,
    write_spko,
    write_spkw,
)

import contextlib
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from itertools import cycle
from typing import Any

import torch
from safetensors.torch import _getdtype

from checkpoint_engine.data_types import H2DBucket, MemoryBuffer, ParameterMeta
from checkpoint_engine.device_utils import DeviceManager


_STREAMING_BUFFER_BYTES = 512 << 20
_STREAMING_SUBCHUNK_BYTES = 16 << 20
_STREAMING_READERS = 16
_DIRECT_ALIGN = 4096


def _align_down(n: int, align: int = _DIRECT_ALIGN) -> int:
    return n & ~(align - 1)


def _align_up(n: int, align: int = _DIRECT_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _fadvise(fd: int, offset: int, length: int, advice: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, advice)


def read_safetensors_lazy(
    files: list[str], rank: int | None = None
) -> tuple[list[MemoryBuffer], list[tuple[str, int]]]:
    buffers, locations = [], []
    for path in files:
        if not path.endswith(".safetensors"):
            raise ValueError(f"unsupported file format: {path}")
        with open(path, "rb", buffering=0) as f:
            header_size = int.from_bytes(f.read(8), "little")
            data_size = os.fstat(f.fileno()).st_size - 8 - header_size
            if data_size < 0:
                raise ValueError(f"truncated safetensors header in {path}")
            header = json.loads(f.read(header_size))
        header.pop("__metadata__", None)
        metas, offset = [], 0
        for name, meta in sorted(header.items(), key=lambda x: x[1]["data_offsets"]):
            lo, hi = meta["data_offsets"]
            if lo != offset or hi < lo:
                raise ValueError(f"invalid data offsets for {name} in {path}")
            dtype, shape = _getdtype(meta["dtype"]), torch.Size(meta["shape"])
            metas.append(ParameterMeta(name=name, dtype=dtype, shape=shape, aligned_size=hi - lo))
            offset = hi
        if offset != data_size:
            raise ValueError(f"[rank{rank}] data size mismatch in {path}: {offset} != {data_size}")
        if metas:
            empty = torch.empty(0, dtype=torch.uint8)
            buffers.append(MemoryBuffer(buffer=empty, size=data_size, metas=metas))
            locations.append((path, 8 + header_size))
    return buffers, locations


class _StreamFile:
    """Read-only file handle using O_DIRECT when supported, else buffered I/O with fadvise."""

    def __init__(self, path: str, allow_direct: bool) -> None:
        self.path, self.direct, self.fd = path, False, -1
        if allow_direct and hasattr(os, "O_DIRECT"):
            with contextlib.suppress(OSError):
                self.fd, self.direct = os.open(path, os.O_RDONLY | os.O_DIRECT), True
        if self.fd < 0:
            self.fd = os.open(path, os.O_RDONLY)
            _fadvise(self.fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)

    def read_into(self, offset: int, size: int, buf: torch.Tensor) -> torch.Tensor:
        lo = _align_down(offset) if self.direct else offset
        head = offset - lo
        read_len = _align_up(head + size) if self.direct else size
        view, got = memoryview(buf[:read_len].numpy()), 0
        while got < head + size:
            n = os.preadv(self.fd, [view[got:]], lo + got)
            if n == 0:
                raise EOFError(f"unexpected EOF in {self.path}")
            got += n
        if not self.direct:
            _fadvise(self.fd, offset, size, os.POSIX_FADV_DONTNEED)
        return buf[head : head + size]

    def close(self) -> None:
        os.close(self.fd)


def stream_bucket(
    lazy_files: list[tuple[str, int]],
    bucket: H2DBucket,
    dst: torch.Tensor,
    slots: list[tuple[torch.Tensor, Any]],
    pool: ThreadPoolExecutor,
) -> None:
    half = slots[0][0].nbytes
    chunk_cap = _align_down(min(half, _STREAMING_SUBCHUNK_BYTES)) or half
    aligned = all(buf.data_ptr() % _DIRECT_ALIGN == 0 for buf, _ in slots)
    can_direct = hasattr(os, "O_DIRECT") and chunk_cap >= _DIRECT_ALIGN and aligned
    wave_size = max(1, half // chunk_cap)

    with contextlib.ExitStack() as stack:
        opened: dict[str, _StreamFile] = {}
        chunks: list[tuple[_StreamFile, int, int, int]] = []
        dst_off = 0
        for r in bucket.ranges:
            assert dst_off + r.size <= bucket.size, f"bucket overflow: {dst_off + r.size}"
            path, data_offset = lazy_files[r.idx]
            sf = opened.get(path)
            if sf is None:
                sf = opened[path] = _StreamFile(path, can_direct)
                stack.callback(sf.close)
            file_off, rem = data_offset + r.offset, r.size
            while rem > 0:
                # Leave room for O_DIRECT leading alignment padding so aligned read fits chunk_cap.
                n = min(rem, chunk_cap - (file_off % _DIRECT_ALIGN) if sf.direct else chunk_cap)
                chunks.append((sf, file_off, dst_off, n))
                file_off, dst_off, rem = file_off + n, dst_off + n, rem - n
        assert dst_off == bucket.size, f"offset {dst_off} != bucket_size {bucket.size}"

        for (slot, event), i in zip(cycle(slots), range(0, len(chunks), wave_size)):
            for sf, file_off, _, size in chunks[i + wave_size : i + 2 * wave_size]:
                if not sf.direct:
                    _fadvise(sf.fd, file_off, size, os.POSIX_FADV_WILLNEED)
            event.synchronize()  # Wait for prior H2D copies from this half-slot.
            futs = {
                pool.submit(sf.read_into, foff, sz, slot[k * chunk_cap : (k + 1) * chunk_cap]): off
                for k, (sf, foff, off, sz) in enumerate(chunks[i : i + wave_size])
            }
            try:
                for fut in as_completed(futs):
                    src, off = fut.result(), futs[fut]
                    dst[off : off + src.nbytes].copy_(src, non_blocking=True)
            finally:
                wait(futs)
            event.record()


class BucketStreamer:
    """Streams safetensors buckets through a pinned double buffer and overlaps reads with broadcast."""

    def __init__(
        self,
        lazy_files: list[tuple[str, int]],
        bucket_size: int,
        device_manager: DeviceManager,
        local_rank: int,
        h2d_buffer: torch.Tensor | None,
    ) -> None:
        self._files, self._dm, self._dev = lazy_files, device_manager, device_manager.device_module
        self._rank, self._h2d = local_rank, h2d_buffer
        half = min(bucket_size, _STREAMING_BUFFER_BYTES // 2)
        self._buf: torch.Tensor | None = torch.empty(half * 2, dtype=torch.uint8, pin_memory=True)
        self._slots = [(s, self._dev.Event()) for s in (self._buf[:half], self._buf[half:])]
        self._pool = ThreadPoolExecutor(max_workers=_STREAMING_READERS)
        self._fut: Future[None] | None = None
        use_async = h2d_buffer is not None
        self._stream = self._dev.Stream() if use_async else None
        self._h2d_done = self._dev.Event() if use_async else None
        self._d2d_done = self._dev.Event() if use_async else None
        self._prefetch_pool = ThreadPoolExecutor(max_workers=1) if use_async else None

    def _prefetch(self, bucket: H2DBucket, wait_d2d: bool) -> None:
        self._dev.set_device(self._rank)
        with self._dev.stream(self._stream):
            if wait_d2d:
                self._stream.wait_event(self._d2d_done)
            stream_bucket(self._files, bucket, self._h2d, self._slots, self._pool)
            self._h2d_done.record(self._stream)

    def start(self, first_bucket: H2DBucket) -> None:
        if self._prefetch_pool is not None:
            self._fut = self._prefetch_pool.submit(self._prefetch, first_bucket, False)

    def load_next(self, bucket: H2DBucket, dst: torch.Tensor, next_b: H2DBucket | None) -> None:
        if self._fut is None:
            stream_bucket(self._files, bucket, dst, self._slots, self._pool)
            self._dev.synchronize()
            return
        self._fut.result()
        self._fut = None
        self._dev.current_stream().wait_event(self._h2d_done)
        dst.copy_(self._h2d[: bucket.size])
        if next_b is not None and self._prefetch_pool is not None:
            self._d2d_done.record()
            self._fut = self._prefetch_pool.submit(self._prefetch, next_b, True)

    def close(self) -> None:
        for pool in (self._prefetch_pool, self._pool):
            if pool is not None:
                pool.shutdown(wait=True)
        self._prefetch_pool = self._fut = None
        if self._stream is not None:
            self._stream.synchronize()
            self._stream = None
        self._slots = []
        if self._buf is not None:
            self._buf = None
            self._dm.host_empty_cache()

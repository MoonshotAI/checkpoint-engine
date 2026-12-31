import concurrent.futures
import contextlib
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import save_file

from checkpoint_engine.data_types import BucketRange, H2DBucket
from checkpoint_engine.ps import ParameterServer
from checkpoint_engine.streaming import (
    _DIRECT_ALIGN,
    _StreamFile,
    read_safetensors_lazy,
    stream_bucket,
)


@pytest.fixture
def ps(monkeypatch: pytest.MonkeyPatch) -> ParameterServer:
    monkeypatch.setenv("PS_NO_FULL_PIN", "1")
    with (
        patch("checkpoint_engine.ps.DeviceManager") as manager,
        patch("checkpoint_engine.ps.P2PStore") as store,
        patch("torch.distributed.TCPStore"),
    ):
        manager.return_value.device_type = "cpu"
        manager.return_value.device_module.device_count.return_value = 1
        ps = ParameterServer(rank=0, world_size=1, master_addr="localhost", master_port=12345)
        store.assert_not_called()
        assert ps._p2p_store is None
        return ps


def test_header_only_registration(ps: ParameterServer, tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(2, 3)}, path, metadata={"model": "test"})
    data = path.read_bytes()
    with path.open("rb", buffering=0) as f, patch("checkpoint_engine.streaming.open") as opened:
        opened.return_value.__enter__.return_value = f
        ps.register_checkpoint("ckpt", files=[str(path)])
        assert f.tell() == len(data) - 24
    assert ps._lazy_files["ckpt"] == [(str(path), len(data) - 24)]
    (pool,) = ps._get_memory_pool("ckpt")
    assert pool.size == 24 and pool.buffer.nbytes == 0 and not pool.manually_pinned
    (meta,) = pool.metas
    assert meta.name == "w" and meta.shape == (2, 3)
    assert meta.dtype == torch.float32 and meta.aligned_size == 24
    with patch("checkpoint_engine.ps.dist") as dist:
        dist.all_gather_object.side_effect = lambda out, obj: out.__setitem__(0, obj)
        ps.gather_metas("ckpt")
        assert ps.get_metas()[0].memory_buffer_metas_list[0].ptr == 0
    ps.unregister_checkpoint("ckpt")
    assert "ckpt" not in ps._memory_pool and "ckpt" not in ps._lazy_files
    assert path.read_bytes() == data


def test_streaming_restrictions(ps: ParameterServer) -> None:
    with pytest.raises(ValueError):
        ps.register_checkpoint("ckpt", use_shared_memory_pool=True)
    with pytest.raises(ValueError):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(1)})
    with pytest.raises(RuntimeError, match="P2P update is not supported"):
        ps._update_per_bucket("ckpt", MagicMock(), MagicMock(), None, ranks=[0])


def test_invalid_shard(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(1)}, path)
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        read_safetensors_lazy([str(path)])
    path.write_bytes(data.replace(b"[0,4]", b"[1,4]"))
    with pytest.raises(ValueError, match="data offsets"):
        read_safetensors_lazy([str(path)])


def test_streaming_across_files(ps: ParameterServer, tmp_path: Path) -> None:
    files = [str(tmp_path / f"{i}.safetensors") for i in range(3)]
    src = torch.arange(32, dtype=torch.uint8)
    save_file({"a": src}, files[0])
    save_file({}, files[1])
    save_file({"b": src.flip(0)}, files[2])
    ps.register_checkpoint("ckpt", files=files)
    bucket = H2DBucket(size=26, ranges=[BucketRange(0, 7, 19), BucketRange(1, 2, 7)], items=[])
    dst = torch.empty(bucket.size, dtype=torch.uint8)
    slots = [(torch.empty(8, dtype=torch.uint8), MagicMock()) for _ in range(2)]
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
        patch("os.posix_fadvise") as advise,
    ):
        stream_bucket(ps._lazy_files["ckpt"], bucket, dst, slots, pool)
    assert torch.equal(dst, torch.cat((src[7:26], src.flip(0)[2:9])))
    if hasattr(os, "posix_fadvise"):
        advices = [c.args[3] for c in advise.call_args_list]
        assert os.POSIX_FADV_SEQUENTIAL in advices
        assert os.POSIX_FADV_WILLNEED in advices
        assert os.POSIX_FADV_DONTNEED in advices
        for fd, _, _, _ in (c.args for c in advise.call_args_list):
            with pytest.raises(OSError):
                os.fstat(fd)
    for _, event in slots:
        assert event.synchronize.call_count == event.record.call_count == 2


def test_direct_alignment_slicing(tmp_path: Path) -> None:
    path = tmp_path / "aligned.bin"
    payload = bytes(i % 251 for i in range(_DIRECT_ALIGN * 3 + 777))
    path.write_bytes(payload)
    file_off = _DIRECT_ALIGN + 123
    length = _DIRECT_ALIGN + 500
    slot_chunk = torch.empty(_DIRECT_ALIGN * 3, dtype=torch.uint8)
    seen: list[tuple[int, int]] = []
    real_preadv = os.preadv

    def fake_preadv(fd: int, bufs: list, offset: int) -> int:
        buf_len = len(bufs[0])
        seen.append((offset, buf_len))
        return real_preadv(fd, bufs, offset)

    with contextlib.closing(_StreamFile(str(path), allow_direct=False)) as sf:
        sf.direct = True
        with patch("os.preadv", side_effect=fake_preadv):
            sliced = sf.read_into(file_off, length, slot_chunk)
    assert seen == [(_DIRECT_ALIGN, _DIRECT_ALIGN * 2)]
    assert bytes(sliced.tolist()) == payload[file_off : file_off + length]


def test_short_read_and_eof_close_fd(tmp_path: Path) -> None:
    path = tmp_path / "shard"
    path.write_bytes(b"abc")
    dst = torch.zeros(4, dtype=torch.uint8)
    bucket = H2DBucket(size=4, ranges=[BucketRange(0, 0, 4)], items=[])
    slots = [(torch.empty_like(dst), MagicMock()) for _ in range(2)]
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        patch("os.preadv", wraps=os.preadv) as read,
        pytest.raises(EOFError),
    ):
        stream_bucket([(str(path), 0)], bucket, dst, slots, pool)
    with pytest.raises(OSError):
        os.fstat(read.call_args.args[0])

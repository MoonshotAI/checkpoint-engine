"""CPU regression tests for the layout of tensors inside an update bucket.

In-place pinned safetensors buffers keep the packed file layout, so a file's
data section can end at an offset that is not a multiple of the next file's
largest dtype. When one bucket spans several such buffers, every tensor must
still land at a properly aligned offset of the device buffer, otherwise the
worker cannot view the bytes with the tensor dtype.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from checkpoint_engine.data_types import MemoryBufferMetaList, MemoryBufferMetas
from checkpoint_engine.pin_memory import _ALIGN_SIZE, _inplace_pin_memory
from checkpoint_engine.ps import ParameterServer, _gen_h2d_buckets, _to_named_tensor
from checkpoint_engine.worker import _extract_weights


@pytest.fixture
def fake_cuda_host_register(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real in-place pin path on a CPU-only host."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(
        torch.cuda,
        "cudart",
        lambda: SimpleNamespace(cudaHostRegister=lambda *_: 0, cudaGetErrorString=str),
    )


def _write_files(tmp_path: Path) -> tuple[list[str], dict[str, torch.Tensor]]:
    # Each file's data section ends at an offset that is not a multiple of 4,
    # and the following file starts with a float32 / int64 tensor.
    shards = [
        {
            "layer0.weight": torch.randn(4, 3, dtype=torch.float32),
            "layer0.mask": torch.tensor([1, 0, 1], dtype=torch.uint8),
        },
        {"layer1.scale": torch.randn(3).to(torch.bfloat16)},
        {
            "layer2.weight": torch.randn(2, 5, dtype=torch.float32),
            "layer2.index": torch.arange(3, dtype=torch.int64),
        },
    ]
    files, expected = [], {}
    for i, shard in enumerate(shards):
        path = str(tmp_path / f"model-{i:05d}.safetensors")
        save_file(shard, path)
        files.append(path)
        expected.update({k: v.clone() for k, v in shard.items()})
    return files, expected


def _bucket_round_trip(
    pool: list, bucket_size: int
) -> tuple[dict[str, torch.Tensor], list[dict], int]:
    global_metas = {
        0: MemoryBufferMetaList(
            p2p_store_addr=None,
            rdma_device="",
            memory_buffer_metas_list=[
                MemoryBufferMetas(metas=x.metas, ptr=x.buffer.data_ptr(), size=x.size) for x in pool
            ],
        )
    }
    buckets = _gen_h2d_buckets(global_metas, bucket_size, {}, {})
    fake_ps = SimpleNamespace(
        _get_memory_pool=lambda _: pool,
        device_manager=SimpleNamespace(device_module=SimpleNamespace(synchronize=lambda: None)),
    )
    buffer = torch.zeros(bucket_size * 2, dtype=torch.uint8)
    loaded: dict[str, torch.Tensor] = {}
    payloads: list[dict] = []
    for gidx, (_, _, bucket) in enumerate(buckets):
        start = gidx % 2 * bucket_size
        assert bucket.size <= bucket_size
        ParameterServer._copy_to_buffer(
            fake_ps, "ckpt", bucket, buffer[start : start + bucket.size]
        )
        payload = _to_named_tensor(bucket.items, start, bucket.item_offsets)
        payloads.extend(payload)
        loaded.update({name: t.clone() for name, t in _extract_weights(payload, buffer)})
    return loaded, payloads, len(buckets)


@pytest.mark.parametrize("bucket_size", [1 << 20, 3 * _ALIGN_SIZE])
def test_inplace_pinned_files_share_bucket_with_aligned_offsets(
    tmp_path: Path, fake_cuda_host_register: None, bucket_size: int
) -> None:
    files, expected = _write_files(tmp_path)
    pool = _inplace_pin_memory(files, rank=0)

    loaded, payloads, _ = _bucket_round_trip(pool, bucket_size)

    assert loaded.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(loaded[name], tensor), name
    for item in payloads:
        assert item["offset"] % item["dtype"].itemsize == 0, item


def test_aligned_buffers_keep_packed_layout(fake_cuda_host_register: None, tmp_path: Path) -> None:
    """Buffers that already end on a 256-byte boundary are not padded."""
    path = str(tmp_path / "aligned.safetensors")
    save_file({"a": torch.randn(64), "b": torch.randn(64)}, path)
    path2 = str(tmp_path / "aligned2.safetensors")
    save_file({"c": torch.randn(64)}, path2)
    pool = _inplace_pin_memory([path, path2], rank=0)

    _, payloads, num_buckets = _bucket_round_trip(pool, 1 << 20)

    assert num_buckets == 1
    assert [p["offset"] for p in payloads] == [0, 256, 512]


def test_detect_bucket_size_is_aligned(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second half of the double buffer starts at ``bucket_size``; keep it aligned."""
    import checkpoint_engine.ps as ps_module

    monkeypatch.setattr(ps_module.dist, "all_reduce", lambda *_, **__: None)
    monkeypatch.setenv("PS_MAX_BUCKET_SIZE_GB", "0.3")
    odd_meta = ps_module.ParameterMeta(
        name="w", dtype=torch.uint8, shape=torch.Size([1001]), aligned_size=1001
    )
    fake_ps = SimpleNamespace(
        device_manager=SimpleNamespace(
            device_type="cpu",
            device_module=SimpleNamespace(mem_get_info=lambda: (64 << 30, 80 << 30)),
        ),
        _mem_fraction=0.9,
        _zmq_addr_counter=0,
        _rank=0,
        _logger_rank0=lambda _: None,
        _current_global_parameter_metas={
            0: MemoryBufferMetaList(
                p2p_store_addr=None,
                rdma_device="",
                memory_buffer_metas_list=[MemoryBufferMetas(metas=[odd_meta], ptr=0, size=1001)],
            )
        },
    )

    bucket_size, _ = ParameterServer._detect_bucket_size(fake_ps, None)

    assert bucket_size % _ALIGN_SIZE == 0
    assert bucket_size >= odd_meta.aligned_size

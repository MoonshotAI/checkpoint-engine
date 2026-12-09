"""A checkpoint shard with no tensors must not break registration or updates.

An empty safetensors file is a valid shard for a rank that holds no
parameters. In-place pinning already skips it (#79); these tests cover the
normal pin path and update planning. CPU-only: nothing here is pinned.
"""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import checkpoint_engine.distributed as dist
from checkpoint_engine.data_types import (
    DataToGather,
    MemoryBuffer,
    MemoryBufferMetas,
    ParameterMeta,
)
from checkpoint_engine.pin_memory import _inplace_pin_memory, _register_checkpoint
from checkpoint_engine.ps import ParameterServer, _gen_h2d_buckets


def test_normal_pin_of_an_empty_shard_registers_nothing(tmp_path: Path):
    empty = tmp_path / "rank0.safetensors"
    save_file({}, str(empty))

    buffers = _register_checkpoint(files=[str(empty)], named_tensors={}, rank=0)

    assert buffers == []


def _ps_for_gather(memory_pool: list[MemoryBuffer]) -> ParameterServer:
    ps = ParameterServer.__new__(ParameterServer)
    ps._rank, ps._local_rank, ps._world_size, ps._gpu_count = 0, 0, 2, 2
    ps._auto_pg = False
    ps._memory_pool = {"ckpt": memory_pool, ParameterServer.shared_memory_pool_name: []}
    ps._current_shared_memory_pool_user = ""
    ps._p2p_store, ps._rdma_device, ps._device_uuid = None, None, "GPU-0"
    ps._all_hosts, ps._global_device_uuids = [], []
    ps._local_rdma_devices = defaultdict(set)
    return ps


def test_rank_holding_only_an_empty_shard_is_not_an_update_owner(tmp_path: Path):
    empty = tmp_path / "rank0.safetensors"
    save_file({}, str(empty))
    with patch("torch.cuda.current_device", return_value=0):
        empty_pool = _inplace_pin_memory([str(empty)], rank=0)
    ps = _ps_for_gather(empty_pool)
    rank1 = DataToGather(
        memory_buffer_metas_list=[
            MemoryBufferMetas(
                metas=[ParameterMeta(name="w", dtype=torch.float32, shape=[4], aligned_size=256)],
                ptr=0,
                size=256,
            )
        ],
        p2p_store_addr=None,
        host_ip="10.0.0.1",
        device_uuid="GPU-1",
        rdma_device="",
    )

    def all_gather_object(out: list, obj: DataToGather, group: object = None) -> None:
        out[0], out[1] = obj, rank1

    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "all_gather_object", side_effect=all_gather_object),
        patch("checkpoint_engine.ps.get_ip", return_value="10.0.0.1"),
    ):
        ps.gather_metas("ckpt")

    assert sorted(ps.get_metas()) == [1]
    buckets = _gen_h2d_buckets(
        ps.get_metas(), 1 << 20, ps._local_rdma_devices, ps._remote_rdma_devices
    )
    assert [(owner, bucket.size) for owner, _receiver, bucket in buckets] == [(1, 256)]

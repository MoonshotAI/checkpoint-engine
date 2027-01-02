"""CPU-only unit tests for ParameterServer error handling in update and registration.

Covers:
* Final-bucket and single-bucket worker error detection in ``_update_per_bucket``.
* ``register_checkpoint`` precondition checks and failure rollback without
  corrupting live checkpoints or masking the original exception.
"""

from __future__ import annotations

import os
import threading
import uuid
from collections import defaultdict
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import zmq

import checkpoint_engine.distributed as dist
from checkpoint_engine.data_types import (
    MemoryBuffer,
    MemoryBufferMetaList,
    MemoryBufferMetas,
    ParameterMeta,
)
from checkpoint_engine.ipc_handler import IPCHandler
from checkpoint_engine.p2p_store import P2PStore
from checkpoint_engine.pin_memory import _ALIGN_SIZE
from checkpoint_engine.ps import ParameterServer
from checkpoint_engine.worker import update_weights_from_ipc


class _CpuIPCHandler(IPCHandler):
    """In-process CPU IPC handler sharing a buffer tensor between PS and worker threads."""

    def __init__(self) -> None:
        self._buffers: dict[str, torch.Tensor] = {}

    def export(self, buffer: torch.Tensor) -> dict[str, str]:
        token = uuid.uuid4().hex
        self._buffers[token] = buffer
        return {"kind": "cpu_test", "token": token}

    def attach(self, handle: dict[str, str], device_id: int) -> torch.Tensor:
        _ = device_id
        return self._buffers[handle["token"]]

    def detach(self) -> None:
        pass


def _make_cpu_device_manager() -> SimpleNamespace:
    return SimpleNamespace(
        device_type="cpu",
        supports_device_ipc=lambda: True,
        supports_device_p2p=lambda: False,
        supports_inplace_pin=lambda: False,
        ipc_collect=lambda: None,
        host_empty_cache=MagicMock(),
        device_module=SimpleNamespace(
            mem_get_info=lambda: (1 << 30, 1 << 30),
            memory_allocated=lambda: 0,
            memory_reserved=lambda: 0,
            synchronize=lambda: None,
            empty_cache=lambda: None,
        ),
    )


def _make_memory_buffer(name: str, tensor: torch.Tensor) -> MemoryBuffer:
    aligned_size = (tensor.nbytes + _ALIGN_SIZE - 1) // _ALIGN_SIZE * _ALIGN_SIZE
    buf = torch.zeros(aligned_size, dtype=torch.uint8)
    buf[: tensor.nbytes] = tensor.contiguous().view(-1).view(torch.uint8)
    meta = ParameterMeta(
        name=name,
        dtype=tensor.dtype,
        shape=tensor.shape,
        aligned_size=aligned_size,
    )
    return MemoryBuffer(buffer=buf, size=aligned_size, metas=[meta], manually_pinned=False)


def _make_ps_for_update(
    *,
    rank: int,
    world_size: int,
    checkpoint_name: str,
    memory_pools_by_rank: dict[int, list[MemoryBuffer]],
    device_uuids: list[str],
) -> ParameterServer:
    ps = ParameterServer.__new__(ParameterServer)
    ps._rank = rank
    ps._local_rank = rank
    ps._world_size = world_size
    ps._gpu_count = world_size
    ps._auto_pg = False
    ps._mem_fraction = 0.9
    ps._zmq_ctx = zmq.Context()
    ps._zmq_addr_counter = 0
    ps._device_uuid = device_uuids[rank]
    ps._global_device_uuids = device_uuids
    ps._current_shared_memory_pool_user = ""
    ps._memory_pool = {
        ParameterServer.shared_memory_pool_name: [],
        checkpoint_name: memory_pools_by_rank.get(rank, []),
    }
    ps._p2p_store = None
    ps._local_rdma_devices = defaultdict(set, {"localhost": set(range(world_size))})
    ps._remote_rdma_devices = defaultdict(set, {"localhost": set(range(world_size))})
    ps.device_manager = _make_cpu_device_manager()
    ps._current_global_parameter_metas = {
        owner_rank: MemoryBufferMetaList(
            memory_buffer_metas_list=[
                MemoryBufferMetas(
                    metas=mb.metas,
                    ptr=mb.buffer.data_ptr(),
                    size=mb.size,
                )
                for mb in buffers
            ],
            p2p_store_addr=None,
            rdma_device="",
        )
        for owner_rank, buffers in memory_pools_by_rank.items()
        if buffers
    }
    return ps


def _make_ps_for_register(*, with_p2p: bool = False) -> tuple[ParameterServer, P2PStore | None]:
    ps = ParameterServer.__new__(ParameterServer)
    ps._rank = 0
    ps._local_rank = 0
    ps.device_manager = _make_cpu_device_manager()
    ps._memory_pool = {ParameterServer.shared_memory_pool_name: []}
    ps._current_shared_memory_pool_user = ""
    p2p_store: P2PStore | None = None
    if with_p2p:
        p2p_store = P2PStore.__new__(P2PStore)
        p2p_store.rank = 0
        p2p_store.named_tensors = {}
        p2p_store.engine = MagicMock()
        p2p_store.engine.batch_register_memory.return_value = 0
        p2p_store.engine.batch_unregister_memory.return_value = 0
    ps._p2p_store = p2p_store
    return ps, p2p_store


# ------------------------------------------------------------------------------
# Bug 1: Final-bucket / single-bucket worker error detection in _update_per_bucket
# ------------------------------------------------------------------------------


def test_single_bucket_worker_error_propagates_to_ps_and_worker() -> None:
    """A worker error on the only bucket must fail the update instead of succeeding silently."""
    device_uuid = f"cpu-single-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    mb = _make_memory_buffer("layer0.weight", torch.arange(16, dtype=torch.float32))
    ps = _make_ps_for_update(
        rank=0,
        world_size=1,
        checkpoint_name="ckpt",
        memory_pools_by_rank={0: [mb]},
        device_uuids=[device_uuid],
    )
    handler = _CpuIPCHandler()
    worker_errors: list[BaseException] = []
    post_hook_called = False

    def failing_run(_weights: list[tuple[str, torch.Tensor]]) -> None:
        raise ValueError("corrupted weight tensor")

    def post_hook() -> None:
        nonlocal post_hook_called
        post_hook_called = True

    def req_func(socket_paths: list[tuple[str, str]]) -> None:
        worker_ctx = zmq.Context()
        try:
            update_weights_from_ipc(
                worker_ctx,
                dict(socket_paths)[device_uuid],
                device_id=0,
                run=failing_run,
                post_hook=post_hook,
            )
        except BaseException as exc:  # noqa: BLE001
            worker_errors.append(exc)
        finally:
            worker_ctx.destroy(linger=0)

    try:
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_reduce"),
            patch.object(dist, "broadcast"),
            patch.object(dist, "barrier"),
            patch("checkpoint_engine.worker.DeviceManager", return_value=ps.device_manager),
            patch("checkpoint_engine.worker._ipc_handler_for_handle", return_value=handler),
            pytest.raises(RuntimeError, match="Failed to update weights due to remote errors"),
        ):
            ps._update_per_bucket("ckpt", req_func, handler, ranks_group=None, ranks=None)
    finally:
        ps._zmq_ctx.destroy(linger=0)

    assert not post_hook_called
    assert len(worker_errors) == 1
    assert isinstance(worker_errors[0], RuntimeError)
    assert str(worker_errors[0]) == "Some workers failed to update weights"


def test_final_bucket_worker_error_propagates_across_all_ranks() -> None:
    """In a multi-bucket, multi-rank update, an error on the final bucket must abort all ranks."""
    world_size = 2
    run_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    device_uuids = [f"cpu-rank{r}-{run_id}" for r in range(world_size)]
    mb0 = _make_memory_buffer("layer0.weight", torch.arange(16, dtype=torch.float32))
    mb1 = _make_memory_buffer("layer1.weight", torch.arange(16, 32, dtype=torch.float32))
    memory_pools_by_rank = {0: [mb0], 1: [mb1]}

    servers = [
        _make_ps_for_update(
            rank=r,
            world_size=world_size,
            checkpoint_name="ckpt",
            memory_pools_by_rank=memory_pools_by_rank,
            device_uuids=device_uuids,
        )
        for r in range(world_size)
    ]
    handlers = [_CpuIPCHandler() for _ in range(world_size)]
    local_state = threading.local()

    # Deterministic in-process collective stubs for 2 ranks.
    collective_lock = threading.Lock()
    all_reduce_barrier = threading.Barrier(world_size)
    all_reduce_inputs: dict[int, torch.Tensor] = {}
    all_reduce_result: dict[str, torch.Tensor] = {}

    broadcast_barrier = threading.Barrier(world_size)
    broadcast_src_buf: dict[str, torch.Tensor] = {}
    sync_barrier = threading.Barrier(world_size)

    def fake_all_reduce(
        tensor: torch.Tensor,
        op: Any = torch.distributed.ReduceOp.SUM,
        group: Any = None,
    ) -> None:
        _ = group
        rank = local_state.rank
        with collective_lock:
            all_reduce_inputs[rank] = tensor.clone()
        idx = all_reduce_barrier.wait()
        if idx == 0:
            stacked = torch.stack([all_reduce_inputs[r] for r in range(world_size)], dim=0)
            if op == torch.distributed.ReduceOp.MIN:
                all_reduce_result["out"] = stacked.min(dim=0).values
            else:
                all_reduce_result["out"] = stacked.sum(dim=0)
        all_reduce_barrier.wait()
        tensor.copy_(all_reduce_result["out"])
        all_reduce_barrier.wait()

    def fake_broadcast(tensor: torch.Tensor, src: int, group: Any = None) -> None:
        _ = group
        if local_state.rank == src:
            broadcast_src_buf["buf"] = tensor.clone()
        broadcast_barrier.wait()
        if local_state.rank != src:
            tensor.copy_(broadcast_src_buf["buf"])
        broadcast_barrier.wait()

    def fake_barrier(group: Any = None) -> None:
        _ = group
        sync_barrier.wait()

    ps_errors: dict[int, BaseException | None] = {}
    worker_errors: dict[int, list[BaseException]] = {0: [], 1: []}
    post_hook_called = {0: False, 1: False}
    seen_buckets: dict[int, int] = {0: 0, 1: 0}

    def run_rank(rank: int) -> None:
        local_state.rank = rank
        ps = servers[rank]
        handler = handlers[rank]

        def worker_run(_weights: list[tuple[str, torch.Tensor]]) -> None:
            seen_buckets[rank] += 1
            # Succeed on bucket 0, fail ONLY on the final bucket (bucket 1) on rank 0.
            if rank == 0 and seen_buckets[rank] == 2:
                raise RuntimeError("final bucket failure on rank 0")

        def post_hook() -> None:
            post_hook_called[rank] = True

        def req_func(socket_paths: list[tuple[str, str]]) -> None:
            worker_ctx = zmq.Context()
            try:
                update_weights_from_ipc(
                    worker_ctx,
                    dict(socket_paths)[device_uuids[rank]],
                    device_id=rank,
                    run=worker_run,
                    post_hook=post_hook,
                )
            except BaseException as exc:  # noqa: BLE001
                worker_errors[rank].append(exc)
            finally:
                worker_ctx.term()

        try:
            ps._update_per_bucket("ckpt", req_func, handler, ranks_group=None, ranks=None)
            ps_errors[rank] = None
        except BaseException as exc:  # noqa: BLE001
            ps_errors[rank] = exc

    def _dispatch_handler(handle: dict[str, str]) -> IPCHandler:
        for h in handlers:
            if handle["token"] in h._buffers:
                return h
        raise KeyError(handle["token"])

    try:
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_reduce", side_effect=fake_all_reduce),
            patch.object(dist, "broadcast", side_effect=fake_broadcast),
            patch.object(dist, "barrier", side_effect=fake_barrier),
            patch("checkpoint_engine.worker.DeviceManager", side_effect=_make_cpu_device_manager),
            patch(
                "checkpoint_engine.worker._ipc_handler_for_handle", side_effect=_dispatch_handler
            ),
        ):
            threads = [threading.Thread(target=run_rank, args=(r,)) for r in range(world_size)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
                assert not t.is_alive(), "rank thread timed out (possible ZMQ/collective deadlock)"
    finally:
        for ps in servers:
            ps._zmq_ctx.destroy(linger=0)

    for rank in range(world_size):
        assert seen_buckets[rank] == 2
        assert not post_hook_called[rank]
        assert isinstance(ps_errors[rank], RuntimeError)
        assert "Failed to update weights due to remote errors" in str(ps_errors[rank])
        assert len(worker_errors[rank]) == 1
        assert isinstance(worker_errors[rank][0], RuntimeError)
        assert str(worker_errors[rank][0]) == "Some workers failed to update weights"


def test_single_bucket_update_succeeds_and_delivers_weights() -> None:
    """Happy-path sanity check: single-bucket update transfers exact tensor data and runs post_hook."""
    device_uuid = f"cpu-ok-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    expected = torch.arange(16, dtype=torch.float32)
    mb = _make_memory_buffer("layer0.weight", expected)
    ps = _make_ps_for_update(
        rank=0,
        world_size=1,
        checkpoint_name="ckpt",
        memory_pools_by_rank={0: [mb]},
        device_uuids=[device_uuid],
    )
    handler = _CpuIPCHandler()
    received: dict[str, torch.Tensor] = {}
    post_hook_calls = 0

    def capture_run(weights: list[tuple[str, torch.Tensor]]) -> None:
        for name, tensor in weights:
            received[name] = tensor.clone()

    def post_hook() -> None:
        nonlocal post_hook_calls
        post_hook_calls += 1

    def req_func(socket_paths: list[tuple[str, str]]) -> None:
        worker_ctx = zmq.Context()
        try:
            update_weights_from_ipc(
                worker_ctx,
                dict(socket_paths)[device_uuid],
                device_id=0,
                run=capture_run,
                post_hook=post_hook,
            )
        finally:
            worker_ctx.destroy(linger=0)

    try:
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_reduce"),
            patch.object(dist, "broadcast"),
            patch.object(dist, "barrier"),
            patch("checkpoint_engine.worker.DeviceManager", return_value=ps.device_manager),
            patch("checkpoint_engine.worker._ipc_handler_for_handle", return_value=handler),
        ):
            ps._update_per_bucket("ckpt", req_func, handler, ranks_group=None, ranks=None)
    finally:
        ps._zmq_ctx.destroy(linger=0)

    assert post_hook_calls == 1
    assert set(received.keys()) == {"layer0.weight"}
    assert torch.equal(received["layer0.weight"], expected)


def test_ipc_handle_attach_error_propagates_to_ps_and_worker() -> None:
    """An error during worker IPC handle attach must abort cleanly without hanging."""
    device_uuid = f"cpu-attach-err-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    mb = _make_memory_buffer("layer0.weight", torch.arange(16, dtype=torch.float32))
    ps = _make_ps_for_update(
        rank=0,
        world_size=1,
        checkpoint_name="ckpt",
        memory_pools_by_rank={0: [mb]},
        device_uuids=[device_uuid],
    )

    class _FailingAttachHandler(_CpuIPCHandler):
        def attach(self, handle: dict[str, str], device_id: int) -> torch.Tensor:
            _ = (handle, device_id)
            raise RuntimeError("ipc attach failed")

    handler = _FailingAttachHandler()
    worker_errors: list[BaseException] = []

    def req_func(socket_paths: list[tuple[str, str]]) -> None:
        worker_ctx = zmq.Context()
        try:
            update_weights_from_ipc(
                worker_ctx,
                dict(socket_paths)[device_uuid],
                device_id=0,
                run=lambda _w: None,
            )
        except BaseException as exc:  # noqa: BLE001
            worker_errors.append(exc)
        finally:
            worker_ctx.destroy(linger=0)

    try:
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_reduce"),
            patch.object(dist, "broadcast"),
            patch.object(dist, "barrier"),
            patch("checkpoint_engine.worker.DeviceManager", return_value=ps.device_manager),
            patch("checkpoint_engine.worker._ipc_handler_for_handle", return_value=handler),
            pytest.raises(RuntimeError, match="Failed to update weights due to remote errors"),
        ):
            ps._update_per_bucket("ckpt", req_func, handler, ranks_group=None, ranks=None)
    finally:
        ps._zmq_ctx.destroy(linger=0)

    assert len(worker_errors) == 1
    assert isinstance(worker_errors[0], RuntimeError)
    assert str(worker_errors[0]) == "ipc attach failed"


# ------------------------------------------------------------------------------
# Bug 2: register_checkpoint precondition checks and error cleanup
# ------------------------------------------------------------------------------


def test_register_duplicate_checkpoint_preserves_live_checkpoint_without_p2p() -> None:
    """Re-registering an existing checkpoint name must fail without unregistering the live one."""
    ps, _ = _make_ps_for_register(with_p2p=False)
    live_buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with patch("checkpoint_engine.ps._register_checkpoint", return_value=live_buffers):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(4)})

    with (
        patch("checkpoint_engine.ps._register_checkpoint") as mock_reg,
        pytest.raises(AssertionError, match="checkpoint ckpt already registered"),
    ):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.zeros(4)})

    mock_reg.assert_not_called()
    assert ps._memory_pool["ckpt"] is live_buffers


def test_register_duplicate_checkpoint_preserves_live_checkpoint_with_p2p() -> None:
    """Re-registering with P2P enabled must raise AssertionError and keep P2P + pool intact."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    live_buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with patch("checkpoint_engine.ps._register_checkpoint", return_value=live_buffers):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(4)})

    assert "memory_pool_ckpt_0" in p2p_store.named_tensors

    with (
        patch("checkpoint_engine.ps._register_checkpoint") as mock_reg,
        pytest.raises(AssertionError, match="checkpoint ckpt already registered"),
    ):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.zeros(4)})

    mock_reg.assert_not_called()
    assert ps._memory_pool["ckpt"] is live_buffers
    assert "memory_pool_ckpt_0" in p2p_store.named_tensors
    p2p_store.engine.batch_unregister_memory.assert_not_called()


def test_register_duplicate_same_name_shared_pool_preserves_active_user() -> None:
    """Re-registering the active shared-pool checkpoint name must not clear the active user."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    shared_buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with patch("checkpoint_engine.ps._register_checkpoint", return_value=shared_buffers):
        ps.register_checkpoint(
            "shared_ckpt", named_tensors={"w": torch.ones(4)}, use_shared_memory_pool=True
        )

    with (
        patch("checkpoint_engine.ps._register_checkpoint") as mock_reg,
        pytest.raises(AssertionError, match="already using shared memory pool"),
    ):
        ps.register_checkpoint(
            "shared_ckpt", named_tensors={"w": torch.zeros(4)}, use_shared_memory_pool=True
        )

    mock_reg.assert_not_called()
    assert ps._current_shared_memory_pool_user == "shared_ckpt"
    assert ps._memory_pool[ps.shared_memory_pool_name] is shared_buffers
    assert f"memory_pool_{ps.shared_memory_pool_name}_0" in p2p_store.named_tensors


def test_register_checkpoint_load_failure_does_not_mask_error_with_p2p() -> None:
    """If _register_checkpoint fails before populating _memory_pool, the original error must propagate."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None

    with (
        patch(
            "checkpoint_engine.ps._register_checkpoint",
            side_effect=FileNotFoundError("missing.safetensors"),
        ),
        pytest.raises(FileNotFoundError, match=r"missing\.safetensors"),
    ):
        ps.register_checkpoint("ckpt", files=["missing.safetensors"])

    assert "ckpt" not in ps._memory_pool
    assert p2p_store.named_tensors == {}
    p2p_store.engine.batch_unregister_memory.assert_not_called()


def test_register_checkpoint_p2p_batch_register_failure_cleans_up_without_keyerror() -> None:
    """If P2P batch_register_memory fails, cleanup must release memory pool without KeyError."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    p2p_store.engine.batch_register_memory.return_value = -1
    buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with (
        patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers),
        pytest.raises(AssertionError),
    ):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(4)})

    assert "ckpt" not in ps._memory_pool
    assert p2p_store.named_tensors == {}
    p2p_store.engine.batch_unregister_memory.assert_not_called()
    ps.device_manager.host_empty_cache.assert_called_once()


def test_register_checkpoint_p2p_exception_cleans_up_without_keyerror() -> None:
    """If P2P registration raises a RuntimeError, cleanup must release pool and re-raise it."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with (
        patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers),
        patch.object(p2p_store, "register_named_tensors", side_effect=RuntimeError("p2p down")),
        pytest.raises(RuntimeError, match="p2p down"),
    ):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(4)})

    assert "ckpt" not in ps._memory_pool
    assert p2p_store.named_tensors == {}
    p2p_store.engine.batch_unregister_memory.assert_not_called()
    ps.device_manager.host_empty_cache.assert_called_once()


def test_register_shared_pool_first_time_p2p_failure_resets_pool() -> None:
    """First-time shared pool P2P failure must reset the pool so a retry still registers with P2P."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    p2p_store.engine.batch_register_memory.return_value = -1
    buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with (
        patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers),
        pytest.raises(AssertionError),
    ):
        ps.register_checkpoint(
            "shared_ckpt", named_tensors={"w": torch.ones(4)}, use_shared_memory_pool=True
        )

    assert ps._current_shared_memory_pool_user == ""
    assert ps._memory_pool[ps.shared_memory_pool_name] == []
    assert p2p_store.named_tensors == {}
    p2p_store.engine.batch_unregister_memory.assert_not_called()

    # A subsequent retry after P2P recovers must see _is_first_time=True and register with P2P.
    p2p_store.engine.batch_register_memory.return_value = 0
    with patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers):
        ps.register_checkpoint(
            "shared_ckpt", named_tensors={"w": torch.ones(4)}, use_shared_memory_pool=True
        )
    assert ps._current_shared_memory_pool_user == "shared_ckpt"
    assert f"memory_pool_{ps.shared_memory_pool_name}_0" in p2p_store.named_tensors
    ps.unregister_checkpoint("shared_ckpt", force=True)
    assert p2p_store.named_tensors == {}
    assert ps._memory_pool[ps.shared_memory_pool_name] == []


def test_register_reserved_shared_pool_name_does_not_delete_shared_pool() -> None:
    """Attempting to register the internal shared pool name must leave the shared pool intact."""
    ps, _ = _make_ps_for_register(with_p2p=False)

    with (
        patch("checkpoint_engine.ps._register_checkpoint") as mock_reg,
        pytest.raises(AssertionError, match="already registered"),
    ):
        ps.register_checkpoint(ps.shared_memory_pool_name, named_tensors={"w": torch.ones(4)})

    mock_reg.assert_not_called()
    assert ps.shared_memory_pool_name in ps._memory_pool
    assert ps._memory_pool[ps.shared_memory_pool_name] == []


def test_register_shared_pool_reuse_failure_preserves_existing_pool() -> None:
    """A failed shared-pool reuse must leave the already-initialized pool and P2P entries intact."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers):
        ps.register_checkpoint(
            "shared_1", named_tensors={"w": torch.ones(4)}, use_shared_memory_pool=True
        )
    ps.unregister_checkpoint("shared_1")
    assert ps._current_shared_memory_pool_user == ""

    with (
        patch(
            "checkpoint_engine.ps._register_checkpoint",
            side_effect=AssertionError("size mismatch"),
        ),
        pytest.raises(AssertionError, match="size mismatch"),
    ):
        ps.register_checkpoint(
            "shared_2", named_tensors={"w": torch.ones(8)}, use_shared_memory_pool=True
        )

    assert ps._current_shared_memory_pool_user == ""
    assert ps._memory_pool[ps.shared_memory_pool_name] is buffers
    assert f"memory_pool_{ps.shared_memory_pool_name}_0" in p2p_store.named_tensors
    p2p_store.engine.batch_unregister_memory.assert_not_called()


def test_register_name_conflict_between_shared_and_non_shared_pools() -> None:
    """Checkpoint names must not collide across shared and non-shared registrations."""
    ps, p2p_store = _make_ps_for_register(with_p2p=True)
    assert p2p_store is not None
    buffers = [_make_memory_buffer("w", torch.ones(4, dtype=torch.float32))]

    with patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers):
        ps.register_checkpoint(
            "ckpt", named_tensors={"w": torch.ones(4)}, use_shared_memory_pool=True
        )

    with (
        patch("checkpoint_engine.ps._register_checkpoint") as mock_reg,
        pytest.raises(AssertionError, match="checkpoint ckpt already registered"),
    ):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(4)})

    mock_reg.assert_not_called()
    assert ps._current_shared_memory_pool_user == "ckpt"

    ps.unregister_checkpoint("ckpt", force=True)

    with patch("checkpoint_engine.ps._register_checkpoint", return_value=buffers):
        ps.register_checkpoint("ckpt", named_tensors={"w": torch.ones(4)})

    with (
        patch("checkpoint_engine.ps._register_checkpoint") as mock_reg,
        pytest.raises(AssertionError, match="checkpoint ckpt already registered"),
    ):
        ps.register_checkpoint(
            "ckpt", named_tensors={"w": torch.ones(4)}, use_shared_memory_pool=True
        )

    mock_reg.assert_not_called()
    assert ps._memory_pool["ckpt"] is buffers
    assert ps._current_shared_memory_pool_user == ""

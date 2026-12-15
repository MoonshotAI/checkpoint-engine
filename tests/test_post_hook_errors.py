"""A failing worker post_hook must fail ``_update_per_bucket`` instead of hanging it.

CPU-only: the real ParameterServer and worker ZMQ protocol run in one process,
with an in-process stand-in for device IPC and no-op single-rank collectives.
"""

import threading
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import zmq

import checkpoint_engine.distributed as dist
from checkpoint_engine import worker
from checkpoint_engine.data_types import (
    MemoryBuffer,
    MemoryBufferMetaList,
    MemoryBufferMetas,
    ParameterMeta,
)
from checkpoint_engine.ipc_handler import IPCHandler
from checkpoint_engine.ps import ParameterServer


class _LocalIPC(IPCHandler):
    buffer: torch.Tensor | None = None

    def export(self, buffer: torch.Tensor) -> str:
        _LocalIPC.buffer = buffer
        return "local handle"

    def attach(self, handle: str, device_id: int) -> torch.Tensor:
        assert handle == "local handle"
        return _LocalIPC.buffer


def _device_manager() -> SimpleNamespace:
    return SimpleNamespace(
        device_type="cpu",
        device_module=SimpleNamespace(
            synchronize=lambda: None,
            empty_cache=lambda: None,
            memory_allocated=lambda: 0,
            memory_reserved=lambda: 0,
            mem_get_info=lambda: (1 << 20, 1 << 20),
        ),
        supports_device_ipc=lambda: True,
        ipc_collect=lambda: None,
    )


def _parameter_server(ctx: zmq.Context, address: str) -> ParameterServer:
    weight = torch.arange(8, dtype=torch.float32)
    meta = ParameterMeta(name="w", dtype=torch.float32, shape=weight.shape, aligned_size=256)
    source = torch.zeros(256, dtype=torch.uint8)
    source[: weight.nbytes] = weight.view(torch.uint8)

    ps = ParameterServer.__new__(ParameterServer)
    ps._rank = 0
    ps.device_manager = _device_manager()
    ps._current_shared_memory_pool_user = ""
    ps._memory_pool = {"ckpt": [MemoryBuffer(buffer=source, size=256, metas=[meta])]}
    ps._current_global_parameter_metas = {
        0: MemoryBufferMetaList(
            p2p_store_addr=None,
            rdma_device="",
            memory_buffer_metas_list=[MemoryBufferMetas(metas=[meta], ptr=0, size=256)],
        )
    }
    ps._local_rdma_devices = {}
    ps._remote_rdma_devices = {}
    ps._logger_rank0 = lambda _msg: None
    ps._detect_bucket_size = lambda *_args, **_kwargs: (256, False)

    def bind() -> tuple[zmq.Socket, list[tuple[str, str]]]:
        socket = ctx.socket(zmq.REQ)
        # Fail the test instead of hanging it if a reply never arrives.
        socket.setsockopt(zmq.RCVTIMEO, 5000)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(address)
        return socket, [("local", address)]

    ps._bind_zmq_socket = bind
    return ps


@pytest.mark.parametrize("post_hook_fails", [False, True])
def test_post_hook_failure_is_reported(post_hook_fails: bool):
    ctx = zmq.Context()
    address = f"inproc://checkpoint-post-hook-{uuid.uuid4().hex}"
    ps = _parameter_server(ctx, address)
    loaded: dict[str, torch.Tensor] = {}
    worker_errors: list[BaseException] = []
    worker_threads: list[threading.Thread] = []

    def post_hook():
        if post_hook_fails:
            raise RuntimeError("process_weights_after_loading failed")

    def run_worker(handle: str):
        try:
            worker.update_weights_from_ipc(
                ctx,
                handle,
                device_id=0,
                run=lambda weights: loaded.update({n: t.clone() for n, t in weights}),
                post_hook=post_hook,
            )
        except Exception as e:  # noqa: BLE001
            worker_errors.append(e)

    def req_func(socket_paths: list[tuple[str, str]]):
        t = threading.Thread(target=run_worker, args=(dict(socket_paths)["local"],))
        t.start()
        worker_threads.append(t)

    with (
        patch.object(worker, "_ipc_handler_for_handle", lambda _handle: _LocalIPC()),
        patch.object(worker, "DeviceManager", _device_manager),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "all_reduce"),
        patch.object(dist, "broadcast"),
        patch.object(dist, "barrier"),
    ):
        if post_hook_fails:
            with pytest.raises(RuntimeError, match="Failed to run post_hook on some workers"):
                ps._update_per_bucket("ckpt", req_func, _LocalIPC(), None, None)
        else:
            ps._update_per_bucket("ckpt", req_func, _LocalIPC(), None, None)
        for t in worker_threads:
            t.join(timeout=5)

    assert torch.equal(loaded["w"], torch.arange(8, dtype=torch.float32))
    if post_hook_fails:
        assert len(worker_errors) == 1
        assert str(worker_errors[0]) == "process_weights_after_loading failed"
    else:
        assert worker_errors == []
    ctx.term()

import os
import subprocess
import time

import pytest
import torch.distributed as dist
from test_update import device_manager, gen_test_tensors, get_world_size

from checkpoint_engine import pin_memory
from checkpoint_engine.ps import ParameterServer


dev_shm_dir = "/dev/shm/checkpoint_engine_tests"  # noqa: S108


def get_files() -> list[str]:
    rank = int(os.getenv("RANK"))
    named_tensors = dict(gen_test_tensors(rank))
    import safetensors.torch

    files = []
    os.makedirs(dev_shm_dir, exist_ok=True)
    tensors_in_dev_shm = named_tensors
    time.sleep(1)
    dev_shm_files = [
        os.path.join(dev_shm_dir, f"rank{rank}_checkpoint.safetensors")
        for _ in range(get_world_size())
    ]
    safetensors.torch.save_file(tensors_in_dev_shm, dev_shm_files[rank])
    time.sleep(1)
    files.append(dev_shm_files[rank])
    return files


def run_pin_and_unpin(num_runs: int):
    ps = ParameterServer(auto_pg=True)
    checkpoint_name = "test_with_files"
    for _ in range(num_runs):
        files = get_files()
        ps.register_checkpoint(checkpoint_name, files=files)
        ps.gather_metas(checkpoint_name)
        dist.barrier()
        ps.unregister_checkpoint(checkpoint_name)
    if ps._rank == 0:
        import shutil

        shutil.rmtree(dev_shm_dir)

    dist.destroy_process_group()


@pytest.mark.gpu
def test_unpin_files():
    world_size = device_manager.device_module.device_count()
    assert world_size >= 2, "This test requires at least 2 GPUs."
    master_addr = "localhost"
    master_port = 25400
    cmd = [
        "torchrun",
        "--nproc_per_node",
        str(world_size),
        "--master_addr",
        master_addr,
        "--master_port",
        str(master_port),
        __file__,
    ]

    result = subprocess.run(  # noqa: S603
        cmd,
        capture_output=False,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        shell=False,
        check=False,
    )

    assert result.returncode == 0


def test_inplace_pin_only_selects_files_resolving_into_dev_shm(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, list[str]] = {}

    def fake_normal_pin_memory(*, files: list[str], **kwargs) -> list:
        calls["normal"] = files
        return []

    def fake_inplace_pin_memory(files: list[str], rank: int | None = None) -> list:
        calls["inplace"] = files
        return []

    monkeypatch.setattr(pin_memory, "_normal_pin_memory", fake_normal_pin_memory)
    monkeypatch.setattr(pin_memory, "_inplace_pin_memory", fake_inplace_pin_memory)

    in_shm = "/dev/shm/model.safetensors"  # noqa: S108
    escapes_shm = "/dev/shm/../tmp/model.safetensors"  # noqa: S108
    pin_memory._register_checkpoint(files=[in_shm, escapes_shm], named_tensors={}, inplace_pin=True)

    # in-place pinned files are deleted afterwards, so a path that only looks like
    # it is under /dev/shm must go through normal pinning
    assert calls["inplace"] == [in_shm]
    assert calls["normal"] == [escapes_shm]


if __name__ == "__main__":
    run_pin_and_unpin(3)

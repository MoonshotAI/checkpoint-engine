from unittest.mock import MagicMock

import pytest
import torch

from checkpoint_engine import pin_memory
from checkpoint_engine.p2p_store import P2PStore
from checkpoint_engine.ps import ParameterServer


BUCKET_SIZE = 1024


@pytest.fixture
def ps(monkeypatch: pytest.MonkeyPatch) -> ParameterServer:
    """A parameter server with 1 KiB buckets, unpinned host memory and a mocked transfer engine."""
    real_empty = torch.empty

    def _empty(*args, pin_memory: bool = False, **kwargs) -> torch.Tensor:
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _empty)
    # shadow the builtin so that the 4 GiB lower bound of the bucket size does not apply
    monkeypatch.setattr(pin_memory, "max", lambda *_: BUCKET_SIZE, raising=False)

    store = P2PStore.__new__(P2PStore)
    store.rank = 0
    store.named_tensors = {}
    store.engine = MagicMock()
    store.engine.batch_register_memory.return_value = 0
    store.engine.batch_unregister_memory.return_value = 0

    ps = ParameterServer.__new__(ParameterServer)
    ps._rank = 0
    ps.device_manager = MagicMock()
    ps._p2p_store = store
    ps._current_shared_memory_pool_user = ""
    ps._memory_pool = {ps.shared_memory_pool_name: []}
    return ps


def _checkpoint(num_buckets: int, value: int = 0) -> dict[str, torch.Tensor]:
    return {
        f"layer{i}": torch.full((BUCKET_SIZE,), value, dtype=torch.uint8)
        for i in range(num_buckets)
    }


@pytest.mark.parametrize("num_buckets", [0, 1, 3])
def test_shared_pool_rejects_different_bucket_count(ps: ParameterServer, num_buckets: int):
    ps.register_checkpoint("a", named_tensors=_checkpoint(2), use_shared_memory_pool=True)
    pool = ps._memory_pool[ps.shared_memory_pool_name]
    addresses = [b.buffer.data_ptr() for b in pool]
    assert len(addresses) == 2
    ps.unregister_checkpoint("a")

    with pytest.raises(AssertionError, match="shared memory pool"):
        ps.register_checkpoint(
            "b", named_tensors=_checkpoint(num_buckets), use_shared_memory_pool=True
        )
    assert ps._current_shared_memory_pool_user == ""

    # the pool is intact: the original shape still fits, in the same buffers
    ps.register_checkpoint("c", named_tensors=_checkpoint(2, value=7), use_shared_memory_pool=True)
    pool = ps._memory_pool[ps.shared_memory_pool_name]
    assert [b.buffer.data_ptr() for b in pool] == addresses
    assert all((b.buffer == 7).all() for b in pool)

    # freeing the pool unregisters every buffer that was registered to the p2p store
    ps.unregister_checkpoint("c", force=True)
    ps._p2p_store.engine.batch_register_memory.assert_called_once()
    ps._p2p_store.engine.batch_unregister_memory.assert_called_once_with(addresses)
    assert ps._p2p_store.named_tensors == {}

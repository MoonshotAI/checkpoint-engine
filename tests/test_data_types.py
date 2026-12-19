import pytest
import torch
from pydantic import ValidationError

from checkpoint_engine.data_types import MemoryBufferMetas, ParameterMeta


def test_parameter_meta_accepts_valid_values():
    meta = ParameterMeta(name="w", dtype="torch.float32", shape=[2, 3], aligned_size=24)
    assert meta.dtype is torch.float32
    assert meta.shape == torch.Size([2, 3])
    # A scalar parameter has an empty shape and zero-size tensors exist.
    assert ParameterMeta(name="s", dtype=torch.float32, shape=[], aligned_size=0).shape == torch.Size([])


@pytest.mark.parametrize("dtype", ["torch.float32.extra", "torch.", "torch.nn", "float32"])
def test_parameter_meta_rejects_malformed_dtype(dtype):
    with pytest.raises(ValidationError):
        ParameterMeta(name="w", dtype=dtype, shape=[2], aligned_size=8)


@pytest.mark.parametrize("shape", [[-1], [2, -3]])
def test_parameter_meta_rejects_negative_shape(shape):
    with pytest.raises(ValidationError):
        ParameterMeta(name="w", dtype="torch.float32", shape=shape, aligned_size=8)


def test_parameter_meta_rejects_negative_aligned_size():
    with pytest.raises(ValidationError):
        ParameterMeta(name="w", dtype="torch.float32", shape=[2], aligned_size=-8)


def test_memory_buffer_metas_rejects_negative_size():
    with pytest.raises(ValidationError):
        MemoryBufferMetas(metas=[], ptr=0, size=-1)

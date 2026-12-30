"""Read-only sampler constants can share payloads, while keeping a slot per input."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndcodegen import pack_data  # noqa: E402


def constant(data, order="C", dtype="float64"):
    return SimpleNamespace(data=np.asarray(data)), order, dtype


@pytest.mark.parametrize("share", [False, True])
def test_empty_header_and_empty_payload(share):
    assert pack_data([], share=share).view(np.int64).tolist() == [0]
    data = pack_data([constant([]), constant([42]), constant([])], share=share)
    assert data.size == 5
    assert data.view(np.int64)[:3].tolist() == [3, 4, 4]
    assert data[-1] == 42


def test_share_after_layout_conversion():
    x = np.arange(24.0).reshape(4, 6)[:, ::-2]
    consts = [constant(x, "F"), constant(x.T.copy()), constant(x.T.copy()), constant(x, "C")]
    data = pack_data(consts, share=True)
    header = data.view(np.int64)
    assert header[:5].tolist() == [4, 5, 5, 5, 17]
    np.testing.assert_array_equal(data[5:17], x.ravel("F"))
    np.testing.assert_array_equal(data[17:], x.ravel("C"))
    original = pack_data(consts)
    assert original.view(np.int64)[:5].tolist() == [4, 5, 17, 29, 41]
    assert original.size == 53
    x[:] = -1
    assert np.all(data[5:] >= 0)


def test_bit_patterns_must_match():
    bits = np.array([0, 0x7ff8000000000001, 4], dtype=np.int64)
    different = bits.copy()
    different[1] += 1
    negative = bits.copy()
    negative[0] = np.iinfo(np.int64).min
    consts = [constant(v.view(np.float64)) for v in (bits, bits.copy(), different, negative)]
    data = pack_data(consts, share=True).view(np.int64)
    assert data[:5].tolist() == [4, 5, 5, 8, 11]
    np.testing.assert_array_equal(data[5:], np.concatenate([bits, different, negative]))


def test_int64_and_mask_slots():
    values = np.array([np.iinfo(np.int64).min, 2**62 + 1], dtype=np.int64)
    ints = constant(values, dtype="int64")
    mask = constant([True, False], dtype="bool")
    data = pack_data([ints, mask, ints, mask, constant(values.view(np.float64))], share=True)
    assert data.view(np.int64)[:6].tolist() == [5, 6, 8, 6, 8, 10]
    np.testing.assert_array_equal(data.view(np.int64)[6:8], values)
    np.testing.assert_array_equal(data[8:10], [1.0, 0.0])
    np.testing.assert_array_equal(data.view(np.int64)[10:], values)


def test_poisson_gradient_uses_same_matrix_as_predictor():
    import pymc as pm

    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi

    rng = np.random.default_rng(1)
    x = rng.normal(size=(97, 3))
    with pm.Model() as model:
        beta = pm.Normal("beta", 0.0, 1.0, shape=3)
        pm.Poisson("y", mu=pm.math.exp(x @ beta), observed=rng.poisson(1.0, 97))
    lib, data, dim, info = compile_model_capi(model, "packed_glm")
    old = pack_data(info["consts"])
    assert old.size - data.size >= x.size
    shared, separate = (CapiModel(lib, "packed_glm", d) for d in (data, old))
    for _ in range(5):
        q = rng.normal(scale=0.1, size=dim)
        status, lp, grad = shared(q)
        rc, ref, expected = separate(q)
        assert status == rc == 0 and lp == ref
        np.testing.assert_array_equal(grad, expected)

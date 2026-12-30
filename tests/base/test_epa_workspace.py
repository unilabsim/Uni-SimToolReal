"""Check the model, thread, failure and allocation boundaries of the EPA hook."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from mujoco_warp._src import collision_convex as convex
from mujoco_warp._src import collision_driver as driver

from simtoolreal_unilab.mjwarp.physics import epa_workspace


def test_epa_width_is_scoped_to_model_and_thread(monkeypatch):
    owner, other = SimpleNamespace(nflex=0), SimpleNamespace(nflex=0)
    native = convex.epa_horizon_size
    assert native(35) == 24

    def prepare(model, data, ctx, pairs):
        width = convex.epa_horizon_size(35)
        if model is owner:
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert pool.submit(convex.epa_horizon_size, 35).result() == 24
        ctx.epa_horizon = SimpleNamespace(shape=(65536, width))

    monkeypatch.setattr(driver, "prepare_convex_context", prepare)
    monkeypatch.setattr(convex, "prepare_convex_context", prepare)
    with epa_workspace(owner, 48) as shapes:
        ctx = SimpleNamespace()
        driver.prepare_convex_context(owner, None, ctx, [])
        assert ctx.epa_horizon.shape == (65536, 48)
        convex.prepare_convex_context(other, None, ctx, [])
        assert ctx.epa_horizon.shape == (65536, 24)
        convex.prepare_convex_context(owner, None, ctx, [])
        assert shapes == [(65536, 48)] * 2
    assert driver.prepare_convex_context is convex.prepare_convex_context is prepare
    assert convex.epa_horizon_size is native and native(35) == 24


def test_unexpected_allocator_and_exceptions_restore_both_bindings(monkeypatch):
    model = SimpleNamespace(nflex=0)
    native = convex.epa_horizon_size
    with pytest.raises(RuntimeError, match="did not allocate"), epa_workspace(model, 48):
        pass
    with pytest.raises(ValueError, match="48-edge"), epa_workspace(model, 24):
        pass

    def raising(*_):
        assert convex.epa_horizon_size(35) == 48
        raise MemoryError("allocation")

    monkeypatch.setattr(driver, "prepare_convex_context", raising)
    monkeypatch.setattr(convex, "prepare_convex_context", raising)
    with pytest.raises(MemoryError, match="allocation"), epa_workspace(model, 48):
        driver.prepare_convex_context(model, None, None, [])
    assert driver.prepare_convex_context is convex.prepare_convex_context is raising
    assert convex.epa_horizon_size is native

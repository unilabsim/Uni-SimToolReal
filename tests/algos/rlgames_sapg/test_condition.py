"""Guard the learner boundary as well as the ordered reduction kernel."""

import pytest
import torch

from simtoolreal_unilab.rlgames_sapg import condition_cuda
from simtoolreal_unilab.rlgames_sapg.condition import _Lookup


def test_cpu_and_higher_order_gradients_are_differentiable():
    ids = torch.tensor([5, 3, 0, 5, 0], dtype=torch.long)
    table = torch.randn(6, 29, requires_grad=True)
    dy = torch.randn(5, 29, requires_grad=True)
    assert not condition_cuda.supports(ids, dy)
    y = _Lookup.apply(table, ids)
    (grad,) = torch.autograd.grad(y, table, dy, create_graph=True)
    probe = torch.randn_like(grad)
    (vjp,) = torch.autograd.grad(grad, dy, probe)
    torch.testing.assert_close(vjp, probe[ids], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "rows,width,pitch", [(1, 29, 29), (511, 32, 172), (512, 32, 194), (513, 29, 256)]
)
def test_accumulation_on_current_stream_and_fallback(monkeypatch, rows, width, pitch):
    used = []
    kernel = condition_cuda.backward

    def counted(ids, dy):
        used.append(torch.cuda.current_stream())
        return kernel(ids, dy)

    monkeypatch.setattr(condition_cuda, "backward", counted)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gen = torch.Generator(device="cuda").manual_seed(2)
        table = torch.randn(6, width, device="cuda", generator=gen, requires_grad=True)
        ids = torch.randint(6, (rows,), device="cuda", generator=gen)
        source = torch.randn(rows, pitch, device="cuda", generator=gen)
        actual = source[:, -width:]
        zero_stride = actual[:1].expand(rows, width)
        nonunit = torch.randn(width, rows + 1, device="cuda", generator=gen)[:, :-1].T
        for dy in [actual, nonunit, zero_stride, torch._neg_view(actual)]:
            y = _Lookup.apply(table, ids)
            (got,) = torch.autograd.grad(y, table, dy)
            (want,) = torch.autograd.grad(table[ids], table, dy)
            torch.testing.assert_close(y, table[ids], rtol=0, atol=0)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert used == [stream] * (2 if rows == 1 else 1)
        used.clear()
        dy = actual.detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(_Lookup.apply(table, ids), table, dy, create_graph=True)
        (du,) = torch.autograd.grad(grad.sum(), dy)
        assert not used
        torch.testing.assert_close(du, torch.ones_like(dy), rtol=0, atol=0)
    stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_new_worker_without_previous_tensor_operations():
    """No prior GPU op on the worker may be required to bind the primary context."""
    from concurrent.futures import ThreadPoolExecutor

    ids = torch.arange(513, device="cuda") % 6
    dy = torch.randn(513, 172, device="cuda")[:, 140:]
    table = torch.zeros(6, 32, device="cuda", requires_grad=True)
    (expected,) = torch.autograd.grad(table[ids], table, dy)
    torch.cuda.synchronize()
    with ThreadPoolExecutor(max_workers=1) as executor:
        got = executor.submit(condition_cuda.backward, ids, dy).result()
    torch.cuda.synchronize()
    torch.testing.assert_close(got, expected, atol=0, rtol=0)

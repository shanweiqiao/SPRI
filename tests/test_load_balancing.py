import torch
from torch import nn

from spri.training import sum_load_balancing_losses


class _MoELayer(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(float(value)))
        self.last_aux_loss = self.value.square()


def test_load_balancing_terms_are_summed_once():
    first = _MoELayer(2.0)
    second = _MoELayer(3.0)
    ignored = nn.Linear(1, 1)

    total = sum_load_balancing_losses(
        [first, second, ignored],
        _MoELayer,
    )
    total.backward()

    assert total.item() == 13.0
    assert first.value.grad.item() == 4.0
    assert second.value.grad.item() == 6.0


def test_no_load_balancing_terms_returns_none():
    assert sum_load_balancing_losses([nn.Linear(1, 1)], _MoELayer) is None

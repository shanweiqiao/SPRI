import torch
from torch import nn

from spri.training import (
    install_routed_gate_up_freeze_hooks,
    remove_routed_gate_up_freeze_hooks,
    routed_gate_up_unfreeze_due,
)


class _Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(2, 2, bias=False)
        self.up_proj = nn.Linear(2, 2, bias=False)
        self.down_proj = nn.Linear(2, 2, bias=False)

    def forward(self, inputs):
        return self.down_proj(self.gate_proj(inputs) * self.up_proj(inputs))


class _ToyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Module()
        self.block.experts = nn.ModuleList([_Expert(), _Expert()])

    def forward(self, inputs):
        return sum(expert(inputs) for expert in self.block.experts)


def test_two_stage_freeze_then_unfreeze():
    model = _ToyMoE()
    inputs = torch.ones(2, 2)

    assert install_routed_gate_up_freeze_hooks(model) == 4
    model(inputs).sum().backward()
    for expert in model.block.experts:
        assert torch.count_nonzero(expert.gate_proj.weight.grad) == 0
        assert torch.count_nonzero(expert.up_proj.weight.grad) == 0
        assert torch.count_nonzero(expert.down_proj.weight.grad) > 0

    model.zero_grad(set_to_none=True)
    assert remove_routed_gate_up_freeze_hooks(model) == 4
    model(inputs).sum().backward()
    for expert in model.block.experts:
        assert torch.count_nonzero(expert.gate_proj.weight.grad) > 0
        assert torch.count_nonzero(expert.up_proj.weight.grad) > 0


def test_unfreeze_threshold_supports_resume():
    assert not routed_gate_up_unfreeze_due(9, 100, 0.1)
    assert routed_gate_up_unfreeze_due(10, 100, 0.1)
    assert routed_gate_up_unfreeze_due(75, 100, 0.1)
    assert not routed_gate_up_unfreeze_due(75, 100, 0.0)

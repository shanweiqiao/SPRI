"""Small training helpers shared by the SPRI entrypoint and unit tests."""

from __future__ import annotations

import re

import torch


_ROUTED_GATE_UP_RE = re.compile(
    r"\.experts\.\d+\.(gate_proj|up_proj)\.weight$"
)


def sum_load_balancing_losses(modules, moe_type):
    """Sum recorded MoE load-balancing terms once, or return ``None``."""

    losses = [
        module.last_aux_loss
        for module in modules
        if isinstance(module, moe_type)
        and getattr(module, "last_aux_loss", None) is not None
    ]
    return torch.stack(losses).sum() if losses else None


def routed_gate_up_unfreeze_due(
    global_step: int,
    max_steps: int,
    freeze_ratio: float,
) -> bool:
    """Return whether a resumed/current run has completed SPRI stage 1."""

    if freeze_ratio <= 0.0 or max_steps <= 0:
        return False
    threshold_step = max(1, int(freeze_ratio * max_steps))
    return global_step >= threshold_step


def install_routed_gate_up_freeze_hooks(model: torch.nn.Module) -> int:
    """Zero gradients for routed gate/up projections without changing DDP sets."""

    if hasattr(model, "_gateup_grad_zero_hooks"):
        raise RuntimeError("routed gate/up freeze hooks are already installed")

    handles = []
    for name, parameter in model.named_parameters():
        if _ROUTED_GATE_UP_RE.search(name):
            handles.append(parameter.register_hook(torch.zeros_like))

    if handles:
        model._gateup_grad_zero_hooks = handles
    return len(handles)


def remove_routed_gate_up_freeze_hooks(model: torch.nn.Module) -> int:
    """End stage 1 and return the number of removed gradient hooks."""

    handles = getattr(model, "_gateup_grad_zero_hooks", [])
    for handle in handles:
        handle.remove()
    if hasattr(model, "_gateup_grad_zero_hooks"):
        delattr(model, "_gateup_grad_zero_hooks")

    for name, parameter in model.named_parameters():
        if _ROUTED_GATE_UP_RE.search(name):
            parameter.requires_grad = True
    return len(handles)

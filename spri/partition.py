"""Singular-direction partition strategies used by SPRI.

The returned index groups are consumed by the dense-anchored residual
initializer in ``qwen3_asr_sft.py``. Keeping this logic in a small module makes
the paper-default grouping independently testable and reusable.
"""

from __future__ import annotations

from typing import List

import torch


PARTITION_STRATEGIES = (
    "contiguous",
    "interleaved",
    "random",
    "energy_balanced",
)


def validate_expert_grouping(num_experts: int, top_k: int) -> int:
    """Validate the paper's ``G = E / k`` grouping and return ``G``.

    SPRI assigns one disjoint singular subspace to each group and duplicates it
    across the ``top_k`` experts in that group.  A remainder would silently
    leave routed experts without an initialized subspace.
    """

    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if top_k > num_experts:
        raise ValueError(
            f"top_k ({top_k}) cannot exceed num_experts ({num_experts})"
        )
    if num_experts % top_k != 0:
        raise ValueError(
            "SPRI requires num_experts to be divisible by top_k so that "
            f"G = E / k is integral; got E={num_experts}, k={top_k}"
        )
    return num_experts // top_k


def partition_singular_indices(
    singular_values: torch.Tensor,
    num_groups: int,
    strategy: str = "contiguous",
    seed: int = 0,
) -> List[torch.Tensor]:
    """Partition singular directions into disjoint expert groups.

    Args:
        singular_values: One-dimensional singular values in descending order.
        num_groups: Number of residual subspaces.  In the paper setting this is
            ``num_experts // top_k``.
        strategy: ``contiguous``, ``interleaved``, ``random``, or
            ``energy_balanced``.
        seed: CPU RNG seed used only by ``random``.

    Returns:
        A list of one-dimensional index tensors on the same device as
        ``singular_values``.  Every singular direction appears exactly once.
    """

    if singular_values.ndim != 1:
        raise ValueError(
            f"singular_values must be one-dimensional, got shape "
            f"{tuple(singular_values.shape)}"
        )
    if num_groups <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}")
    if singular_values.numel() < num_groups:
        raise ValueError(
            f"cannot split {singular_values.numel()} singular directions into "
            f"{num_groups} non-empty groups"
        )
    if strategy not in PARTITION_STRATEGIES:
        choices = ", ".join(PARTITION_STRATEGIES)
        raise ValueError(f"unknown partition strategy {strategy!r}; choose from {choices}")

    device = singular_values.device
    all_indices = torch.arange(singular_values.numel(), device=device)

    if strategy == "contiguous":
        return list(torch.chunk(all_indices, num_groups))

    if strategy == "interleaved":
        return [all_indices[group_id::num_groups] for group_id in range(num_groups)]

    if strategy == "random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        permutation = torch.randperm(singular_values.numel(), generator=generator)
        shuffled = all_indices[permutation.to(device)]
        return list(torch.chunk(shuffled, num_groups))

    # Greedy list scheduling over squared singular values.  Singular values are
    # already sorted, so processing them in order assigns the next-largest
    # direction to the currently lowest-energy group.
    group_indices = [[] for _ in range(num_groups)]
    group_energy = [0.0 for _ in range(num_groups)]
    energies = singular_values.detach().float().square().cpu().tolist()
    for index, energy in enumerate(energies):
        group_id = min(range(num_groups), key=lambda group: group_energy[group])
        group_indices[group_id].append(index)
        group_energy[group_id] += energy

    return [
        torch.tensor(indices, device=device, dtype=torch.long)
        for indices in group_indices
    ]

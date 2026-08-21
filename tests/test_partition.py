import pytest
import torch

from spri.partition import (
    PARTITION_STRATEGIES,
    partition_singular_indices,
    validate_expert_grouping,
)


def test_paper_expert_grouping():
    assert validate_expert_grouping(num_experts=8, top_k=2) == 4


@pytest.mark.parametrize(
    ("num_experts", "top_k"),
    [(0, 2), (8, 0), (2, 3), (8, 3)],
)
def test_invalid_expert_grouping(num_experts, top_k):
    with pytest.raises(ValueError):
        validate_expert_grouping(num_experts=num_experts, top_k=top_k)


@pytest.mark.parametrize("strategy", PARTITION_STRATEGIES)
def test_partition_is_disjoint_and_complete(strategy):
    singular_values = torch.tensor([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    groups = partition_singular_indices(
        singular_values, num_groups=4, strategy=strategy, seed=42
    )

    assert len(groups) == 4
    assert all(group.numel() > 0 for group in groups)
    flattened = torch.cat(groups)
    assert flattened.numel() == singular_values.numel()
    assert torch.equal(flattened.sort().values, torch.arange(singular_values.numel()))


def test_contiguous_partition():
    groups = partition_singular_indices(torch.ones(8), 4, "contiguous")
    assert [group.tolist() for group in groups] == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_interleaved_partition():
    groups = partition_singular_indices(torch.ones(8), 4, "interleaved")
    assert [group.tolist() for group in groups] == [[0, 4], [1, 5], [2, 6], [3, 7]]


def test_random_partition_is_seeded():
    singular_values = torch.ones(17)
    first = partition_singular_indices(singular_values, 4, "random", seed=204)
    second = partition_singular_indices(singular_values, 4, "random", seed=204)
    third = partition_singular_indices(singular_values, 4, "random", seed=42)

    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert any(not torch.equal(a, b) for a, b in zip(first, third))


def test_energy_balanced_uses_squared_singular_values():
    singular_values = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    groups = partition_singular_indices(singular_values, 2, "energy_balanced")
    energies = [singular_values[group].square().sum().item() for group in groups]

    assert [group.tolist() for group in groups] == [[0, 3], [1, 2, 4]]
    assert energies == [29.0, 26.0]


@pytest.mark.parametrize(
    ("values", "num_groups", "strategy"),
    [
        (torch.ones(2, 2), 2, "contiguous"),
        (torch.ones(2), 0, "contiguous"),
        (torch.ones(2), 3, "contiguous"),
        (torch.ones(2), 2, "unknown"),
    ],
)
def test_invalid_partition_arguments(values, num_groups, strategy):
    with pytest.raises(ValueError):
        partition_singular_indices(values, num_groups, strategy)

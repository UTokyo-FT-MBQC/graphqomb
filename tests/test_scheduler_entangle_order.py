"""Tests for scheduling with an entanglement order."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from graphqomb.command import TICK, E
from graphqomb.common import Axis, AxisMeasBasis, Sign
from graphqomb.graphstate import GraphState
from graphqomb.qompiler import qompile
from graphqomb.scheduler import (
    ScheduleConfig,
    Scheduler,
    Strategy,
    alap_prepare_times,
    greedy_minimize_space,
    greedy_minimize_time,
)

CONFIGS = [
    pytest.param(None, id="greedy-time"),
    pytest.param(ScheduleConfig(Strategy.MINIMIZE_TIME, max_qubit_count=3), id="greedy-time-3-qubits"),
    pytest.param(ScheduleConfig(Strategy.MINIMIZE_SPACE), id="greedy-space"),
    pytest.param(ScheduleConfig(Strategy.MINIMIZE_TIME, use_greedy=False), id="cpsat-time"),
    pytest.param(ScheduleConfig(Strategy.MINIMIZE_TIME, max_qubit_count=3, use_greedy=False), id="cpsat-time-3-qubits"),
    pytest.param(ScheduleConfig(Strategy.MINIMIZE_SPACE, use_greedy=False), id="cpsat-space"),
]


def _graph(num_nodes: int, edges: list[tuple[int, int]], inputs: tuple[int, ...] = ()) -> GraphState:
    """Graph on nodes 0 to num_nodes - 1, all measured in X."""
    graph = GraphState()
    for node in range(num_nodes):
        assert graph.add_node() == node
        graph.assign_meas_basis(node, AxisMeasBasis(Axis.X, Sign.PLUS))
    for qubit, node in enumerate(inputs):
        graph.register_input(node, qubit)
    for edge in edges:
        graph.add_edge(*edge)
    return graph


def _star(num_leaves: int) -> tuple[Scheduler, int, list[int]]:
    """Scheduler of a star graph without measurement dependencies, and its center and leaves."""
    leaves = list(range(1, num_leaves + 1))
    return Scheduler(_graph(num_leaves + 1, [(0, leaf) for leaf in leaves]), {}), 0, leaves


def _times(scheduler: Scheduler, edges: list[tuple[int, int]]) -> list[int]:
    times = []
    for first, second in edges:
        time = scheduler.entangle_time.get((first, second), scheduler.entangle_time.get((second, first)))
        assert time is not None
        times.append(time)
    return times


def _is_increasing(times: list[int]) -> bool:
    return all(earlier < later for earlier, later in itertools.pairwise(times))


def _compiled_times(scheduler: Scheduler, edges: list[tuple[int, int]]) -> list[int]:
    """Time slice of each edge in the pattern compiled from the schedule."""
    slices: dict[frozenset[int], int] = {}
    time = 0
    for command in qompile(scheduler.graph, {}, scheduler=scheduler).commands:
        if isinstance(command, TICK):
            time += 1
        elif isinstance(command, E):
            slices[frozenset(command.nodes)] = time
    return [slices[frozenset(edge)] for edge in edges]


@pytest.mark.parametrize("config", CONFIGS)
def test_solve_schedule_entangles_a_chain_in_increasing_slices(config: ScheduleConfig | None) -> None:
    scheduler, center, leaves = _star(4)
    chain = [(center, leaves[index]) for index in (2, 0, 3, 1)]
    scheduler.order_entanglement([chain])

    assert scheduler.solve_schedule(config)

    scheduler.validate_schedule()
    assert _is_increasing(_times(scheduler, chain))
    assert _is_increasing(_compiled_times(scheduler, chain))


def test_solve_schedule_prepares_each_node_for_its_place_in_the_chain() -> None:
    scheduler, center, leaves = _star(4)
    chain = [(center, leaf) for leaf in leaves]
    scheduler.order_entanglement([chain])

    assert scheduler.solve_schedule()

    # One slice per edge and one for the last measurements: no node waits for an edge that is not its own.
    assert _times(scheduler, chain) == [0, 1, 2, 3]
    assert scheduler.prepare_time == {center: 0} | {leaf: time for time, leaf in enumerate(leaves)}
    assert scheduler.measure_time == {center: 4} | {leaf: time + 1 for time, leaf in enumerate(leaves)}


def test_order_entanglement_accepts_either_edge_orientation() -> None:
    scheduler, center, leaves = _star(3)
    chain = [(leaves[1], center), (center, leaves[2]), (leaves[0], center)]

    scheduler.order_entanglement([chain])

    assert scheduler.entangle_dag == {
        (center, leaves[1]): {(center, leaves[2])},
        (center, leaves[2]): {(center, leaves[0])},
        (center, leaves[0]): set(),
    }
    assert scheduler.solve_schedule()
    assert _times(scheduler, chain) == [0, 1, 2]


@pytest.mark.parametrize("config", CONFIGS)
def test_chains_that_share_an_edge_are_a_partial_order(config: ScheduleConfig | None) -> None:
    scheduler, center, leaves = _star(4)
    first, second, third, fourth = ((center, leaf) for leaf in leaves)

    # first < second < third, and first < fourth, given in two calls.
    scheduler.order_entanglement([[first, second], [second, third]])
    scheduler.order_entanglement([[first, fourth]])
    assert scheduler.solve_schedule(config)

    scheduler.validate_schedule()
    assert _is_increasing(_times(scheduler, [first, second, third]))
    assert _is_increasing(_times(scheduler, [first, fourth]))


def test_unordered_edges_share_a_slice() -> None:
    scheduler, center, leaves = _star(4)
    first, second, third, fourth = ((center, leaf) for leaf in leaves)
    scheduler.order_entanglement([[first, second]])

    assert scheduler.solve_schedule()

    assert _times(scheduler, [first, second, third, fourth]) == [0, 1, 0, 0]
    assert scheduler.num_slices() == 3


@pytest.mark.parametrize("config", CONFIGS)
def test_an_edge_is_entangled_before_a_measurement_that_precedes_its_chain_successor(
    config: ScheduleConfig | None,
) -> None:
    scheduler, center, (early, late) = _star(2)
    # early is measured before late, and the edge of late is entangled before the edge of early.
    scheduler.dag[early] = {late}
    chain = [(center, late), (center, early)]
    scheduler.order_entanglement([chain])

    assert scheduler.solve_schedule(config)

    scheduler.validate_schedule()
    assert _is_increasing(_times(scheduler, chain))
    prepared, measured = scheduler.prepare_time[late], scheduler.measure_time[early]
    assert prepared is not None
    assert measured is not None
    assert prepared < measured


def _separate_edges() -> Scheduler:
    """Two separate edges: (2, 3) is entangled after (0, 1), and node 2 is measured before nodes 0 and 1."""
    scheduler = Scheduler(_graph(4, [(0, 1), (2, 3)]), {})
    scheduler.dag[2] = {0, 1}
    scheduler.order_entanglement([[(0, 1), (2, 3)]])
    return scheduler


@pytest.mark.parametrize("config", CONFIGS)
def test_nodes_of_an_earlier_edge_elsewhere_in_the_graph_are_prepared_in_time(config: ScheduleConfig | None) -> None:
    scheduler = _separate_edges()
    if config is not None and config.max_qubit_count is not None:
        # All four nodes are live when (2, 3) is entangled.
        config = replace(config, max_qubit_count=4)

    assert scheduler.solve_schedule(config)

    scheduler.validate_schedule()
    assert _is_increasing(_times(scheduler, [(0, 1), (2, 3)]))


def test_an_order_that_needs_more_live_nodes_than_the_limit_has_no_schedule() -> None:
    scheduler = _separate_edges()

    with pytest.raises(RuntimeError, match="max_qubit_count"):
        scheduler.solve_schedule(ScheduleConfig(Strategy.MINIMIZE_TIME, max_qubit_count=3))
    assert not scheduler.solve_schedule(ScheduleConfig(Strategy.MINIMIZE_TIME, max_qubit_count=3, use_greedy=False))


@pytest.mark.parametrize("config", CONFIGS)
def test_ordered_edges_between_input_nodes_start_at_slice_zero(config: ScheduleConfig | None) -> None:
    scheduler = Scheduler(_graph(3, [(0, 1), (1, 2), (0, 2)], inputs=(0, 1, 2)), {})
    chain = [(1, 2), (0, 2), (0, 1)]
    scheduler.order_entanglement([chain])

    assert scheduler.solve_schedule(config)

    scheduler.validate_schedule()
    assert _times(scheduler, chain) == [0, 1, 2]
    assert not scheduler.prepare_time


def test_a_new_solve_follows_the_same_order() -> None:
    scheduler, center, leaves = _star(3)
    chain = [(center, leaf) for leaf in reversed(leaves)]
    scheduler.order_entanglement([chain])
    assert scheduler.solve_schedule()
    first = scheduler.timeline

    assert scheduler.solve_schedule(ScheduleConfig(Strategy.MINIMIZE_SPACE))
    assert _is_increasing(_times(scheduler, chain))
    assert scheduler.solve_schedule()

    assert scheduler.timeline == first


def test_manual_schedule_auto_schedules_edges_in_order() -> None:
    scheduler, center, leaves = _star(4)
    nodes = [center, *leaves]
    chain = [(center, leaves[index]) for index in (2, 0, 3, 1)]
    scheduler.order_entanglement([chain])

    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 4))

    assert _times(scheduler, chain) == [0, 1, 2, 3]
    scheduler.validate_schedule()


def test_manual_schedule_orders_unscheduled_edges_after_hand_set_ones() -> None:
    scheduler, center, leaves = _star(3)
    nodes = [center, *leaves]
    chain = [(center, leaf) for leaf in leaves]
    scheduler.order_entanglement([chain])

    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 9), {chain[1]: 5})

    assert _times(scheduler, chain) == [0, 5, 6]
    scheduler.validate_schedule()


def test_validate_schedule_rejects_times_against_the_order() -> None:
    scheduler, center, leaves = _star(2)
    nodes = [center, *leaves]
    first, second = ((center, leaf) for leaf in leaves)
    scheduler.order_entanglement([[first, second]])

    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 3), {first: 1, second: 1})
    with pytest.raises(ValueError, match="Entanglement order violation"):
        scheduler.validate_schedule()
    # An empty entangle_time schedules both edges anew; these measurements leave no slice for the second edge.
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1), {})
    with pytest.raises(ValueError, match="is not before node"):
        scheduler.validate_schedule()
    with pytest.raises(ValueError, match="is not before node"):
        qompile(scheduler.graph, {}, scheduler=scheduler)

    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 2), {})
    scheduler.validate_schedule()


def test_order_entanglement_rejects_chains_that_order_edges_in_a_cycle() -> None:
    scheduler, center, leaves = _star(2)
    first, second = ((center, leaf) for leaf in leaves)

    with pytest.raises(ValueError, match="cycle"):
        scheduler.order_entanglement([[first, second], [second, first]])
    with pytest.raises(ValueError, match="cycle"):
        scheduler.order_entanglement([[first, second, first]])
    assert not scheduler.entangle_dag

    scheduler.order_entanglement([[first, second]])
    with pytest.raises(ValueError, match="cycle"):
        scheduler.order_entanglement([[second, first]])
    assert scheduler.entangle_dag == {first: {second}, second: set()}


def test_order_entanglement_rejects_an_edge_that_is_not_in_the_graph() -> None:
    scheduler, center, leaves = _star(2)

    with pytest.raises(ValueError, match="not an edge of the graph"):
        scheduler.order_entanglement([[(center, leaves[0]), (leaves[0], leaves[1])]])
    assert not scheduler.entangle_dag


def test_order_entanglement_rejects_one_chain_passed_in_place_of_the_chains() -> None:
    scheduler, center, leaves = _star(2)
    chain = [(center, leaves[0]), (center, leaves[1])]

    with pytest.raises(ValueError, match=r"pass \[chain\]"):
        scheduler.order_entanglement(chain)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    assert not scheduler.entangle_dag

    scheduler.order_entanglement([chain])
    assert scheduler.solve_schedule()
    assert _times(scheduler, chain) == [0, 1]


def test_entangle_dag_set_by_hand_is_checked_before_solving() -> None:
    scheduler, center, leaves = _star(2)
    first, second = ((center, leaf) for leaf in leaves)

    scheduler.entangle_dag = {first: {second}, second: {first}}
    with pytest.raises(ValueError, match="cycle"):
        scheduler.solve_schedule()

    # Edges are keyed as in entangle_time; the other orientation is not an edge of the schedule.
    scheduler.entangle_dag = {first: {(leaves[1], center)}}
    with pytest.raises(ValueError, match="not edges as keyed in entangle_time"):
        scheduler.solve_schedule()
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 2), {first: 0, second: 1})
    with pytest.raises(ValueError, match="not both keyed in entangle_time"):
        scheduler.validate_schedule()

    scheduler.entangle_dag = {second: {first}}
    assert scheduler.solve_schedule()
    assert _times(scheduler, [second, first]) == [0, 1]


def test_greedy_schedulers_reject_a_cyclic_entangle_dag() -> None:
    graph = _graph(3, [(0, 1), (0, 2)])
    cyclic = {(0, 1): {(0, 2)}, (0, 2): {(0, 1)}}

    with pytest.raises(RuntimeError, match="cycle"):
        greedy_minimize_time(graph, {}, entangle_dag=cyclic)
    with pytest.raises(RuntimeError, match="cycle"):
        greedy_minimize_space(graph, {}, entangle_dag=cyclic)


def test_alap_prepare_times_keeps_a_slice_for_each_ordered_edge() -> None:
    graph = _graph(4, [(0, 1), (0, 2), (0, 3)])
    prepare_time = dict.fromkeys(range(4), 0)
    measure_time = dict.fromkeys(range(4), 5)

    assert alap_prepare_times(graph, prepare_time, measure_time) == dict.fromkeys(range(4), 4)
    ordered = alap_prepare_times(graph, prepare_time, measure_time, entangle_dag={(0, 1): {(0, 2)}, (0, 2): {(0, 3)}})
    assert ordered == {0: 2, 1: 2, 2: 3, 3: 4}


def _random_instance(seed: int) -> tuple[Scheduler, list[list[tuple[int, int]]]]:
    """Random graph, measurement order, and chains of its edges."""
    rng = np.random.default_rng(seed)
    num_nodes = int(rng.integers(4, 8))
    pairs = list(itertools.combinations(range(num_nodes), 2))
    edges = [
        pairs[index] for index in rng.choice(len(pairs), size=min(len(pairs), int(rng.integers(3, 9))), replace=False)
    ]
    scheduler = Scheduler(_graph(num_nodes, edges, inputs=tuple(range(int(rng.integers(0, 3))))), {})
    # A random order of the nodes keeps the measurement dependencies acyclic, and one of the edges the chains.
    rank = rng.permutation(num_nodes)
    for first, second in pairs:
        if rng.random() < 0.25:
            earlier, later = (first, second) if rank[first] < rank[second] else (second, first)
            scheduler.dag.setdefault(earlier, set()).add(later)
    shuffled = [edges[index] for index in rng.permutation(len(edges))]
    cuts = sorted(int(cut) for cut in rng.choice(len(edges) + 1, size=2))
    chains = [shuffled[: cuts[0]], shuffled[cuts[0] : cuts[1]], shuffled[cuts[1] - 1 :]]
    return scheduler, [chain for chain in chains if chain]


@pytest.mark.parametrize("seed", range(40))
def test_every_solver_follows_random_orders(seed: int) -> None:
    scheduler, chains = _random_instance(seed)
    scheduler.order_entanglement(chains)
    num_nodes = len(scheduler.graph.nodes)
    configs = [
        None,
        ScheduleConfig(Strategy.MINIMIZE_TIME, max_qubit_count=num_nodes),
        ScheduleConfig(Strategy.MINIMIZE_SPACE),
        ScheduleConfig(Strategy.MINIMIZE_TIME, use_greedy=False),
        ScheduleConfig(Strategy.MINIMIZE_SPACE, use_greedy=False),
    ]
    num_slices = []
    for config in configs:
        assert scheduler.solve_schedule(config)
        scheduler.validate_schedule()
        assert all(_is_increasing(_times(scheduler, chain)) for chain in chains)
        num_slices.append(scheduler.num_slices())

    # Without a qubit limit the greedy schedule is as short as the optimal one.
    assert num_slices[0] == num_slices[3]

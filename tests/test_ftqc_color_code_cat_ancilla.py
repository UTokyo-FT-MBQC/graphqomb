"""Checks for the color-code memory demo with cat-state ancillas."""

from __future__ import annotations

from collections import Counter
from graphlib import TopologicalSorter
from itertools import combinations
from operator import itemgetter
from typing import TYPE_CHECKING, Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import stim
from matplotlib.collections import LineCollection, PathCollection

from examples.ftqc._support.color_code import cat_node_chains, memory_circuit, noisy_circuit, triangular_color_code
from examples.ftqc._support.color_code_layout import plot_product_layer
from examples.ftqc._support.fault_distance import drop_detectors, error_mechanisms, fault_distance_bounds
from graphqomb.common import Axis
from graphqomb.feedforward import inverse_dag_from_dag
from graphqomb.stim_glue import CAT_FLAG_TAG, flag_detector_indices, stim_circuit_to_ir, stim_circuit_to_pattern

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from matplotlib.axes import Axes

    from graphqomb.pattern import Pattern
    from graphqomb.stim_glue import StimImportIR

mpl.use("Agg")


@pytest.mark.parametrize("distance", [3, 5, 7])
def test_triangular_color_code_is_a_self_dual_css_code(distance: int) -> None:
    code = triangular_color_code(distance)
    num_qubits = (3 * distance**2 + 1) // 4

    assert len(code.coordinates) == num_qubits
    assert len(set(code.coordinates)) == num_qubits
    assert len(code.plaquettes) == (num_qubits - 1) // 2
    assert set(Counter(len(plaquette) for plaquette in code.plaquettes)) <= {4, 6}
    assert {qubit for plaquette in code.plaquettes for qubit in plaquette} == set(range(num_qubits))
    # X and Z plaquettes share supports, so every pair must overlap evenly.
    assert all(len(set(left) & set(right)) % 2 == 0 for left, right in combinations(code.plaquettes, 2))
    assert len(code.logical) == distance
    assert all(len(set(code.logical) & set(plaquette)) % 2 == 0 for plaquette in code.plaquettes)


@pytest.mark.parametrize("distance", [2, 4, 1])
def test_triangular_color_code_rejects_unsupported_distances(distance: int) -> None:
    with pytest.raises(ValueError, match="odd distance of at least 3"):
        triangular_color_code(distance)


@pytest.mark.parametrize("basis", [Axis.X, Axis.Z])
@pytest.mark.parametrize("distance", [3, 5])
def test_memory_circuit_has_code_distance_under_data_noise(distance: int, basis: Axis) -> None:
    code = triangular_color_code(distance)
    rounds = 2
    circuit = memory_circuit(code, rounds, basis)
    count = len(code.plaquettes)

    assert circuit.num_qubits == len(code.coordinates)
    assert circuit.num_measurements == 2 * count * rounds + len(code.coordinates)
    # Round 1 checks one type, later rounds both, and the readout the memory type.
    assert circuit.num_detectors == 2 * count * rounds
    assert circuit.num_observables == 1
    assert circuit.detector_error_model().num_errors == 0
    assert not np.asarray(circuit.compile_detector_sampler(seed=5).sample(32, append_observables=True)).any()

    # A data error of the flipping type before the final readout: the distance is the code distance.
    flip = "X_ERROR" if basis is Axis.Z else "Z_ERROR"
    noisy = stim.Circuit()
    for instruction in circuit:
        if instruction.name in {"M", "MX"}:
            noisy.append(flip, range(len(code.coordinates)), 1e-3)
        noisy.append(instruction)
    assert fault_distance_bounds(noisy) == (distance, distance)


def test_memory_circuit_rejects_invalid_arguments() -> None:
    code = triangular_color_code(3)
    with pytest.raises(ValueError, match="at least one round"):
        memory_circuit(code, 0)
    with pytest.raises(ValueError, match="basis must be"):
        memory_circuit(code, 2, Axis.Y)


@pytest.mark.parametrize(
    ("task", "distance", "expected"),
    [
        ("repetition_code:memory", 3, 3),
        ("repetition_code:memory", 5, 5),
        ("surface_code:rotated_memory_z", 3, 3),
        ("surface_code:unrotated_memory_x", 3, 3),
    ],
)
def test_fault_distance_bounds_match_known_circuit_distances(task: str, distance: int, expected: int) -> None:
    circuit = stim.Circuit.generated(
        task,
        distance=distance,
        rounds=2,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
        after_reset_flip_probability=1e-3,
    )

    assert fault_distance_bounds(circuit) == (expected, expected)


def test_fault_distance_bounds_report_an_uncertified_gap() -> None:
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=5, rounds=2, before_round_data_depolarization=1e-3
    )

    # Without the exhaustive pass only Stim's search bounds the distance from above.
    assert fault_distance_bounds(circuit, exhaustive_weight=0) == (1, 5)
    assert fault_distance_bounds(circuit, exhaustive_weight=2) == (3, 5)
    with pytest.raises(ValueError, match="exhaustive_weight"):
        fault_distance_bounds(circuit, exhaustive_weight=-1)


def test_fault_distance_bounds_decide_weights_above_four_with_larger_sets() -> None:
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=7, rounds=2, before_round_data_depolarization=1e-3
    )

    # Weights five and six match the detection events of sets of three mechanisms.
    assert fault_distance_bounds(circuit, exhaustive_weight=6) == (7, 7)
    assert fault_distance_bounds(circuit, exhaustive_weight=7) == (7, 7)


def test_fault_distance_bounds_compare_more_than_64_observables() -> None:
    # Only the last of 70 observables can be flipped, which the first 64-bit word of the masks does not show.
    circuit = stim.Circuit("R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(69) rec[-1]")
    assert circuit.num_observables == 70

    assert error_mechanisms(circuit) == [(frozenset(), 1 << 69)]
    assert fault_distance_bounds(circuit) == (1, 1)


def test_fault_distance_bounds_leave_the_upper_bound_open_without_a_logical_error() -> None:
    # The only error mechanism flips a detector and no observable, so no logical error exists.
    circuit = stim.Circuit("R 0 1\nX_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")

    assert fault_distance_bounds(circuit) == (5, None)
    assert fault_distance_bounds(circuit, exhaustive_weight=1) == (2, None)


def test_fault_distance_bounds_find_a_single_undetected_fault() -> None:
    circuit = stim.Circuit("R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")

    assert fault_distance_bounds(circuit) == (1, 1)


def test_drop_detectors_removes_only_the_tagged_ones() -> None:
    circuit = stim.Circuit(
        """
        R 0 1
        M 0 1
        DETECTOR[a] rec[-1]
        DETECTOR rec[-2]
        DETECTOR[a] rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """
    )

    dropped = drop_detectors(circuit, "a")

    assert dropped.num_detectors == 1
    assert dropped.num_observables == 1
    assert str(dropped) == "R 0 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"


def _serial_cz_order(ir: StimImportIR, seed: int | None) -> Pattern:
    """Lower an IR with every node prepared first and one CZ per time slice, sorted or shuffled by seed."""
    edges = sorted(ir.graph.edges)
    if seed is not None:
        edges = [edges[index] for index in np.random.default_rng(seed).permutation(len(edges))]
    scheduler = ir.make_scheduler()
    entangle_time = {edge: time for time, edge in enumerate(edges, start=1)}
    measure_order = TopologicalSorter(inverse_dag_from_dag(scheduler.dag)).static_order()
    measure_time = {
        node: time for time, node in enumerate(measure_order, start=len(edges) + 1) if node in scheduler.measure_time
    }
    scheduler.manual_schedule(dict.fromkeys(scheduler.prepare_time, 0), measure_time, entangle_time)
    return ir.to_pattern(scheduler).pattern


@pytest.mark.parametrize("weight", [4, 6])
def test_one_fault_on_a_cat_ring_reaches_one_data_wire_in_every_cz_order(weight: int) -> None:
    qubits = " ".join(map(str, range(weight)))
    product = "*".join(f"Z{qubit}" for qubit in range(weight))
    # Detector k compares the X readouts of qubits k and k + 1, so it locates Z errors up to the product.
    detectors = "\n".join(f"DETECTOR rec[{k - weight}] rec[{k + 1 - weight}]" for k in range(weight - 1))
    source = stim.Circuit(f"RX {qubits}\nTICK\nMPP {product}\nTICK\nMX {qubits}\n{detectors}")
    one_wire = {frozenset(), *(frozenset({k - 1, k}) & frozenset(range(weight - 1)) for k in range(weight))}

    def unflagged_signatures(kind: Literal["single", "cat"], order_seed: int | None) -> set[frozenset[int]]:
        ir = stim_circuit_to_ir(source, mpp_ancilla=kind)
        circuit = noisy_circuit(_serial_cz_order(ir, order_seed))
        flags = set(flag_detector_indices(circuit, CAT_FLAG_TAG))
        return {fired for fired, _ in error_mechanisms(circuit) if not fired & flags}

    for order_seed in (None, *range(8)):
        assert unflagged_signatures("cat", order_seed) <= one_wire
        assert not unflagged_signatures("single", order_seed) <= one_wire


def test_cat_ancillas_keep_the_distance_three_in_serial_cz_orders() -> None:
    source = memory_circuit(triangular_color_code(3), 2)
    single = stim_circuit_to_ir(source)
    cat = stim_circuit_to_ir(source, mpp_ancilla="cat")

    for seed in (None, 0, 1, 2):
        assert fault_distance_bounds(noisy_circuit(_serial_cz_order(single, seed))) == (2, 2)
        circuit = noisy_circuit(_serial_cz_order(cat, seed))
        assert fault_distance_bounds(circuit) == (3, 3)
        # Without the flag checks one fault on a cat ring is a two-qubit data error again.
        assert fault_distance_bounds(drop_detectors(circuit, CAT_FLAG_TAG)) == (2, 2)


def test_cat_ancillas_keep_the_distance_five() -> None:
    source = memory_circuit(triangular_color_code(5), 2)

    single = noisy_circuit(stim_circuit_to_pattern(source).pattern)
    cat = noisy_circuit(stim_circuit_to_pattern(source, mpp_ancilla="cat").pattern)

    assert fault_distance_bounds(single) == (3, 3)
    assert fault_distance_bounds(cat) == (5, 5)


def test_default_schedule_keeps_the_distance_with_cat_ancillas() -> None:
    source = memory_circuit(triangular_color_code(3), 3, Axis.X)

    single = noisy_circuit(stim_circuit_to_pattern(source).pattern)
    cat = noisy_circuit(stim_circuit_to_pattern(source, mpp_ancilla="cat").pattern)

    assert fault_distance_bounds(single) == (2, 2)
    assert fault_distance_bounds(cat) == (3, 3)


def _ordered(ir: StimImportIR, chains: Iterable[Sequence[tuple[int, int]]]) -> stim.Circuit:
    """Compile with each chain of edges entangled in order."""
    scheduler = ir.make_scheduler()
    scheduler.order_entanglement(chains)
    assert scheduler.solve_schedule()
    return noisy_circuit(ir.to_pattern(scheduler).pattern)


def _in_target_order(source: stim.Circuit) -> stim.Circuit:
    """Compile with the legs of each single ancilla entangled in the order of the MPP targets."""
    ir = stim_circuit_to_ir(source)
    return _ordered(ir, ir.mpp_legs.values())


def test_single_ancillas_in_target_order_lose_the_color_code_distance() -> None:
    source = memory_circuit(triangular_color_code(3), 2)

    assert fault_distance_bounds(_in_target_order(source)) == (2, 2)


def test_cat_node_chains_order_the_three_edges_of_every_cat_node() -> None:
    ir = stim_circuit_to_ir(memory_circuit(triangular_color_code(3), 1), mpp_ancilla="cat")
    ring_edges = {frozenset(edge) for ring in ir.mpp_cat_rings.values() for edge in ring.edges}
    legs = {frozenset(leg) for record in ir.mpp_cat_rings for leg in ir.mpp_legs[record]}

    for legs_first in (False, True):
        chains = cat_node_chains(ir, legs_first=legs_first)

        assert len(chains) == len(legs)
        chained = [frozenset(edge) for chain in chains for edge in chain]
        assert len(chained) == len(set(chained))
        assert set(chained) == ring_edges | legs
        for chain in chains:
            (cat_node,) = set.intersection(*(set(edge) for edge in chain))
            assert set(map(frozenset, chain)) == {
                frozenset((cat_node, other)) for other in ir.graph.neighbors(cat_node)
            }
            assert [frozenset(edge) in legs for edge in chain] == (
                [True, False, False] if legs_first else [False] * 2 + [True]
            )


@pytest.mark.parametrize("legs_first", [False, True])
def test_cat_ancillas_keep_the_distance_three_with_the_edges_of_each_cat_node_chained(legs_first: bool) -> None:
    ir = stim_circuit_to_ir(memory_circuit(triangular_color_code(3), 2), mpp_ancilla="cat")

    circuit = _ordered(ir, cat_node_chains(ir, legs_first=legs_first))

    assert fault_distance_bounds(circuit) == (3, 3)
    assert fault_distance_bounds(drop_detectors(circuit, CAT_FLAG_TAG)) == (2, 2)


def _with_hadamard_on(source: stim.Circuit, qubits: set[int]) -> stim.Circuit:
    """Conjugate a memory experiment by H on some qubits, swapping X and Z there."""
    swapped = {"R": "RX", "RX": "R", "M": "MX", "MX": "M"}
    conjugated = stim.Circuit()
    for instruction in source:
        assert isinstance(instruction, stim.CircuitInstruction)
        if instruction.name == "MPP":
            targets = [
                stim.target_pauli(target.value, "Z" if target.is_x_target else "X")
                if (target.is_x_target or target.is_z_target) and target.value in qubits
                else target
                for target in instruction.targets_copy()
            ]
            conjugated.append("MPP", targets)
        elif instruction.name in swapped:
            # One instruction per qubit keeps the order of the measurement records.
            for target in instruction.targets_copy():
                conjugated.append(swapped[instruction.name] if target.value in qubits else instruction.name, [target])
        else:
            conjugated.append(instruction)
    return conjugated


def test_cat_ancillas_keep_the_distance_three_when_every_product_mixes_x_and_z() -> None:
    code = triangular_color_code(3)
    # A qubit at (x, y) = (2i + j, 2j) has the color (i - j) mod 3. The two qubit colors alternate
    # around every plaquette, so H on one of them turns each product into alternating X and Z factors.
    one_color = {qubit for qubit, (x, y) in enumerate(code.coordinates) if ((x - y // 2) // 2 - y // 2) % 3 == 0}
    source = _with_hadamard_on(memory_circuit(code, 3), one_color)
    products = [
        product
        for instruction in source
        if isinstance(instruction, stim.CircuitInstruction) and instruction.name == "MPP"
        for product in instruction.target_groups()
    ]
    assert products
    assert all({target.is_x_target for target in product} == {False, True} for product in products)
    assert source.detector_error_model().num_errors == 0

    single = noisy_circuit(stim_circuit_to_pattern(source).pattern)
    cat = noisy_circuit(stim_circuit_to_pattern(source, mpp_ancilla="cat").pattern)

    assert fault_distance_bounds(single) == (2, 2)
    assert fault_distance_bounds(cat) == (3, 3)
    assert fault_distance_bounds(drop_detectors(cat, CAT_FLAG_TAG)) == (2, 2)


def _rotated_surface_code_memory(distance: int, rounds: int, *, hooks_cross_logicals: bool) -> stim.Circuit:
    """Write a Z-basis memory experiment of the rotated surface code with plaquette MPPs.

    The logical Z is a row of qubits and the logical X is a column. With
    hooks_cross_logicals the last two targets of an X plaquette share a row
    and those of a Z plaquette share a column, so the two-qubit error of a
    single ancilla crosses the logical operator of its type. Otherwise the
    pairs lie along the logical operators.
    """
    index = {(x, y): x + distance * y for y in range(distance) for x in range(distance)}
    checks: dict[str, list[list[tuple[int, int]]]] = {"X": [], "Z": []}
    for j in range(-1, distance):
        for i in range(-1, distance):
            cells = [cell for cell in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)) if cell in index]
            kind = "X" if (i + j) % 2 == 0 else "Z"
            # Weight-two checks are X pairs on the top and bottom rows and Z pairs on the side columns.
            if len(cells) == 4 or (len(cells) == 2 and (cells[0][1] == cells[1][1]) == (kind == "X")):
                by_row = (kind == "X") == hooks_cross_logicals
                checks[kind].append(sorted(cells, key=itemgetter(1, 0) if by_row else itemgetter(0, 1)))
    num_qubits, num_x, count = distance**2, len(checks["X"]), len(checks["X"]) + len(checks["Z"])
    assert count == num_qubits - 1
    qubits = " ".join(map(str, range(num_qubits)))
    products = " ".join("*".join(f"{kind}{index[cell]}" for cell in cells) for kind in "XZ" for cells in checks[kind])
    lines = [f"R {qubits}"]
    for round_index in range(rounds):
        lines.extend(("TICK", f"MPP {products}"))
        for check in range(0 if round_index else num_x, count):
            previous = f" rec[{check - 2 * count}]" if round_index else ""
            lines.append(f"DETECTOR rec[{check - count}]{previous}")
    lines.extend(("TICK", f"M {qubits}"))
    for check, cells in enumerate(checks["Z"], start=num_x):
        data = " ".join(f"rec[{index[cell] - num_qubits}]" for cell in cells)
        lines.append(f"DETECTOR rec[{check - count - num_qubits}] {data}")
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{index[x, 0] - num_qubits}]" for x in range(distance)))
    return stim.Circuit("\n".join(lines))


@pytest.mark.parametrize("distance", [3, 5])
def test_single_ancillas_keep_the_surface_code_distance_when_the_target_order_fits(distance: int) -> None:
    fitting = _rotated_surface_code_memory(distance, 2, hooks_cross_logicals=True)
    unfitting = _rotated_surface_code_memory(distance, 2, hooks_cross_logicals=False)
    assert stim.Circuit(str(fitting)).detector_error_model().num_errors == 0

    assert fault_distance_bounds(_in_target_order(fitting)) == (distance, distance)
    assert fault_distance_bounds(_in_target_order(unfitting)) == ((distance + 1) // 2, (distance + 1) // 2)


def _layer_of_record(ir: StimImportIR, record: int) -> dict[int, tuple[float, float]]:
    """XY coordinate of every graph node in the layer of a record node."""
    coordinates = ir.graph.coordinates
    layer = coordinates[ir.record_to_node[record]][2]
    return {node: (coordinate[0], coordinate[1]) for node, coordinate in coordinates.items() if coordinate[2] == layer}


def _drawn_nodes(ax: Axes) -> dict[str, set[tuple[float, float]]]:
    """Drawn node positions by legend label."""
    return {
        str(collection.get_label()): {(float(x), float(y)) for x, y in np.asarray(collection.get_offsets())}
        for collection in ax.collections
        if isinstance(collection, PathCollection)
    }


def _drawn_edges(ax: Axes) -> dict[str, list[frozenset[tuple[float, float]]]]:
    """Drawn edges by legend label, each as its two end positions."""
    return {
        str(collection.get_label()): [
            frozenset((float(x), float(y)) for x, y in segment) for segment in collection.get_segments()
        ]
        for collection in ax.collections
        if isinstance(collection, LineCollection)
    }


@pytest.mark.parametrize(("kind", "num_nodes", "num_edges"), [("single", 10, 12), ("cat", 31, 36)])
def test_plot_product_layer_draws_one_layer_of_the_graph_at_its_coordinates(
    kind: Literal["single", "cat"], num_nodes: int, num_edges: int
) -> None:
    ir = stim_circuit_to_ir(memory_circuit(triangular_color_code(3), 2), mpp_ancilla=kind)
    layer = _layer_of_record(ir, 0)
    _, ax = plt.subplots()

    plot_product_layer(ax, ir, 0)

    # The outline of the record nodes is drawn over their markers.
    nodes = _drawn_nodes(ax)
    drawn_nodes = [position for role, positions in nodes.items() if role != "record node" for position in positions]
    drawn_edges = [edge for edges in _drawn_edges(ax).values() for edge in edges]
    assert len(layer) == num_nodes
    assert sorted(drawn_nodes) == sorted(layer.values())
    assert len(drawn_edges) == num_edges
    assert set(drawn_edges) == {
        frozenset((layer[first], layer[second])) for first, second in ir.graph.edges if {first, second} <= set(layer)
    }
    assert nodes["record node"] == {layer[ir.record_to_node[record]] for record in (0, 1, 2)}
    assert {text.get_text() for text in ax.texts} == {str(node) for node in layer}
    plt.close("all")


def test_plot_product_layer_draws_each_ring_node_in_the_style_of_its_role() -> None:
    ir = stim_circuit_to_ir(memory_circuit(triangular_color_code(3), 2), mpp_ancilla="cat")
    layer = _layer_of_record(ir, 0)
    rings = [ring for ring in ir.mpp_cat_rings.values() if ring.flag_node in layer]
    legs = [leg for record, ring in ir.mpp_cat_rings.items() if ring in rings for leg in ir.mpp_legs[record]]
    _, ax = plt.subplots()

    plot_product_layer(ax, ir, 0)

    nodes, edges = _drawn_nodes(ax), _drawn_edges(ax)
    assert len(rings) == 3
    assert nodes["cat node"] == {layer[node] for ring in rings for node in ring.cat_nodes}
    assert nodes["connector"] == {layer[node] for ring in rings for node in ring.connectors[:-1]}
    assert nodes["flag connector"] == {layer[ring.flag_node] for ring in rings}
    assert nodes["data node"] == {layer[data] for _, data in legs}
    assert set(edges["leg"]) == {frozenset((layer[cat_node], layer[data])) for cat_node, data in legs}
    assert set(edges["ring edge"]) == {
        frozenset((layer[first], layer[second])) for ring in rings for first, second in ring.edges
    }
    assert nodes["record node"] == {layer[ring.cat_nodes[-1]] for ring in rings}
    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "leg",
        "ring edge",
        "data node",
        "cat node",
        "connector",
        "flag connector",
        "record node",
    ]
    plt.close("all")


def test_plot_product_layer_names_a_single_ancilla_and_can_omit_the_node_labels() -> None:
    ir = stim_circuit_to_ir(memory_circuit(triangular_color_code(3), 2), mpp_ancilla="single")
    layer = _layer_of_record(ir, 0)
    _, ax = plt.subplots()

    plot_product_layer(ax, ir, 0, node_labels=False)

    nodes, edges = _drawn_nodes(ax), _drawn_edges(ax)
    assert nodes["ancilla node"] == {layer[ir.record_to_node[record]] for record in (0, 1, 2)}
    assert set(nodes) == {"data node", "ancilla node", "record node"}
    assert set(edges) == {"leg"}
    assert not ax.texts
    plt.close("all")

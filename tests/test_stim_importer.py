"""Tests for importing supported Stim circuits into GraphQOMB patterns."""

from __future__ import annotations

import math
import operator
import re
import warnings
from dataclasses import replace
from graphlib import TopologicalSorter
from itertools import pairwise, starmap
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_array

from graphqomb import clifford_algebra
from graphqomb.command import TICK, E, M
from graphqomb.common import Axis, AxisMeasBasis, Initialization, Plane, PlannerMeasBasis, Sign
from graphqomb.feedforward import Feedforward, inverse_dag_from_dag
from graphqomb.graphstate import GraphState, odd_neighbors
from graphqomb.noise_model import DepolarizingNoiseModel, MeasurementFlipNoiseModel
from graphqomb.pattern import is_runnable
from graphqomb.ptn_format import dumps as ptn_dumps
from graphqomb.qeccode import StabilizerCode, YFoliation, build_graph_state
from graphqomb.scheduler import ScheduleConfig, Scheduler, Strategy
from graphqomb.simulator import PatternSimulator, SimulatorBackend
from graphqomb.statevec import StateVector
from graphqomb.stim_glue import importer, stim_circuit_to_ir, stim_file_to_ir, stim_text_to_ir
from graphqomb.stim_glue._parse import (
    PauliSupport,
    StimMppExtraction,
    pauli_products_commute,
    stim_mpp_extraction_from_records,
)
from graphqomb.stim_glue.compiler import stim_compile
from graphqomb.stim_glue.importer import (
    CAT_FLAG_TAG,
    stim_circuit_to_pattern,
    stim_file_to_pattern,
    stim_text_to_pattern,
)

stim = pytest.importorskip("stim")

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from graphqomb.pattern import Pattern


@pytest.mark.parametrize(
    "text",
    [
        "M 0",
        "X 0\nM 0",
        "MPP Z0*Z1",
        "RX 2\nMX 2\nTICK\nM 7",
        "RY 2\nMY 2\nTICK\nM 7",
        "REPEAT 2 {\nM 0\nTICK\n}",
        "M 0\nTICK\nX 0\nM 0",
    ],
)
def test_stim_import_defaults_to_zero_without_reset(text: str) -> None:
    source = stim.Circuit(text)
    for index in range(source.num_measurements):
        source.append("DETECTOR", [stim.target_rec(index - source.num_measurements)])
    source.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)

    pattern = stim_circuit_to_pattern(source).pattern
    compiled = stim.Circuit(stim_compile(pattern))

    assert source.detector_error_model().num_errors == 0
    assert compiled.detector_error_model().num_errors == 0
    for actual, expected in zip(
        compiled.reference_detector_and_observable_signs(),
        source.reference_detector_and_observable_signs(),
        strict=True,
    ):
        assert np.array_equal(actual, expected)


@pytest.mark.parametrize("text", ["I 0", "H 0\nCX 0 1", "H 0\nH 0", "RX 0\nI 1", "RY 0\nI 1"])
def test_stim_import_default_state_matches_stim(text: str) -> None:
    source = stim.Circuit(text)
    reference = stim.TableauSimulator()
    reference.do(source)
    expected = reference.state_vector(endian="big")
    for seed in range(4):
        pattern = stim_circuit_to_pattern(source).pattern
        simulator = PatternSimulator(pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_imports_unitary_clifford_block() -> None:
    result = stim_text_to_pattern(
        """
        H 10
        CX 10 12
        S_DAG 12
        """
    )

    assert result.stim_to_qubit == {10: 0, 12: 1}
    assert result.qubit_to_stim == {0: 10, 1: 12}
    assert result.wire_to_stim == {10: 10, 12: 12}
    assert result.stim_to_final_qubit == {10: 0, 12: 1}
    assert result.mpp_extractions == ()
    assert set(result.pattern.input_node_indices.values()) == {0, 1}
    assert set(result.pattern.output_node_indices.values()) == {0, 1}


@pytest.mark.parametrize(
    "gate_name",
    [name for name in sorted(stim.gate_data()) if stim.gate_data(name).is_unitary and name not in {"SPP", "SPP_DAG"}],
)
def test_stim_circuit_to_pattern_imports_every_fixed_clifford_gate(gate_name: str) -> None:
    """Test every fixed Stim Clifford gate through parser and importer integration."""
    gate_data = stim.gate_data(gate_name)
    targets = [0] if gate_data.is_single_qubit_gate else [0, 1]
    source = stim.Circuit()
    source.append(gate_name, targets)

    result = stim_circuit_to_pattern(source)

    assert set(result.pattern.input_node_indices.values()) == set(targets)
    assert set(result.pattern.output_node_indices.values()) == set(targets)


@pytest.mark.parametrize("gate_name", ["SPP", "SPP_DAG"])
def test_stim_text_to_pattern_imports_pauli_product_rotations(gate_name: str) -> None:
    result = stim_text_to_pattern(f"{gate_name} X0*Y1*!Z2")

    assert set(result.pattern.input_node_indices.values()) == {0, 1, 2}
    assert set(result.pattern.output_node_indices.values()) == {0, 1, 2}


@pytest.mark.parametrize("gate_name", ["SPP", "SPP_DAG"])
def test_stim_text_to_pattern_imports_repeated_qubit_pauli_products(gate_name: str) -> None:
    result = stim_text_to_pattern(f"{gate_name} X0*X0*Z1")

    assert result.stim_to_qubit == {0: 0, 1: 1}
    assert set(result.pattern.input_node_indices.values()) == {0, 1}
    assert set(result.pattern.output_node_indices.values()) == {0, 1}


def test_stim_text_to_pattern_cancels_repeated_cz_in_one_tick_block() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        CZ 0 1
        CZ 0 1
        """
    )
    graph = result.pattern.frame.graphstate
    input_coordinates = {qubit: graph.coordinates[node] for node, qubit in graph.input_node_indices.items()}

    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 0
    assert input_coordinates == {0: (0.0, 0.0, 0.0), 1: (1.0, 0.0, 0.0)}


@pytest.mark.parametrize("between", ["TICK", "CX rec[-1] 1", "CY rec[-1] 1", "CZ rec[-1] 1"])
def test_cz_cancellation_across_fragments_preserves_pauli_feedback(between: str) -> None:
    ir = stim_text_to_ir(f"RX 0 1 2\nM 0\nCZ 1 2\n{between}\nCZ 1 2\nMX 1 2")
    source, target, neighbor = (ir.record_to_node[i] for i in range(3))
    assert not ir.graph.edges
    flips_z = between.startswith(("CX", "CY"))
    expected_z = {neighbor} if flips_z else set()
    if between.startswith(("CY", "CZ")):
        expected_z.add(target)
    assert ir.feedforward.xflow.get(source, set()) == ({target} if flips_z else set())
    assert ir.feedforward.zflow is not None
    assert ir.feedforward.zflow.get(source, set()) == expected_z


def test_stim_text_to_pattern_does_not_advance_z_for_cancelled_single_qubit_block() -> None:
    result = stim_text_to_pattern("QUBIT_COORDS(0, 0) 0\nH 0\nH 0")
    graph = result.pattern.frame.graphstate
    input_node = next(iter(graph.input_node_indices))

    assert graph.number_of_nodes() == 1
    assert graph.coordinates[input_node] == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("instruction", "has_x_correction", "has_z_correction"),
    [
        ("CNOT rec[-1] 1", True, False),
        ("CY rec[-1] 1", True, True),
        ("CZ rec[-1] 1", False, True),
        ("CZ 1 rec[-1]", False, True),
        ("XCZ 1 rec[-1]", True, False),
        ("YCZ 1 rec[-1]", True, True),
    ],
)
def test_stim_text_to_pattern_imports_classically_controlled_pauli_corrections(
    instruction: str,
    has_x_correction: bool,
    has_z_correction: bool,
) -> None:
    result = stim_text_to_pattern(f"M 0\nTICK\n{instruction}")
    frame = result.pattern.frame
    source = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 0)
    target = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 1)

    assert frame.xflow.get(source, set()) == ({target} if has_x_correction else set())
    assert frame.zflow.get(source, set()) == ({target} if has_z_correction else set())


def test_stim_text_to_pattern_feedback_x_adds_deferred_z_on_future_neighbors() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        DETECTOR rec[-1]
        TICK
        CNOT rec[-1] 1
        TICK
        H 1
        """
    )
    frame = result.pattern.frame
    source = next(iter(frame.parity_check_group[0]))
    target = next(iter(frame.xflow[source]))
    output = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 1)

    assert target != output
    assert odd_neighbors({target}, frame.graphstate) == {output}
    assert frame.zflow.get(source, set()) == {output}


def test_stim_text_to_pattern_feedback_x_skips_z_on_past_neighbors() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        DETECTOR rec[-1]
        TICK
        H 1
        TICK
        CNOT rec[-1] 1
        TICK
        H 1
        """
    )
    frame = result.pattern.frame
    source = next(iter(frame.parity_check_group[0]))
    target = next(iter(frame.xflow[source]))
    output = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 1)
    past_neighbors = frame.graphstate.neighbors(target) - {output}

    assert past_neighbors
    assert frame.zflow.get(source, set()) == {output}


def test_stim_text_to_pattern_feedback_before_entanglement_keeps_detectors_deterministic() -> None:
    result = stim_text_to_pattern(
        """
        R 1
        RX 2
        M 0
        TICK
        CX rec[-1] 1
        TICK
        CZ 1 2
        TICK
        MX 2
        M 1
        DETECTOR rec[-2] rec[-3]
        DETECTOR rec[-1] rec[-3]
        """
    )
    frame = result.pattern.frame

    assert frame.detector_determinism() == [True, True]
    exported = stim.Circuit(stim_compile(result.pattern))
    # Raises if the exported circuit contains a non-deterministic detector.
    exported.detector_error_model()


def test_stim_text_to_pattern_imports_batched_feedback_pairs_by_parity() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        DETECTOR rec[-1]
        TICK
        CX rec[-1] 1 rec[-1] 2 rec[-1] 2
        """
    )
    frame = result.pattern.frame
    source = next(iter(frame.parity_check_group[0]))
    target = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 1)

    assert frame.xflow[source] == {target}
    assert frame.zflow.get(source, set()) == set()


def test_stim_text_to_pattern_schedules_direct_measurement_feedback_source_causally() -> None:
    result = stim_text_to_pattern("M 0\nTICK\nCX rec[-1] 1\nTICK\nH 1")
    pattern = result.pattern

    is_runnable(pattern)
    source = next(node for node, qubit in pattern.output_node_indices.items() if qubit == 0)
    target = next(iter(pattern.frame.xflow[source]))
    measured_order = [cmd.node for cmd in pattern if isinstance(cmd, M)]

    assert measured_order.index(source) < measured_order.index(target)


def test_stim_text_to_pattern_applies_direct_measurement_feedback_in_simulation() -> None:
    rng = np.random.default_rng(7)
    for _ in range(20):
        result = stim_text_to_pattern("R 1\nM 0\nTICK\nCX rec[-1] 1\nTICK\nM 1")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=rng)
        source = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 0)
        target = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 1)

        # q1 is reset to |0>, then X^{m0} is applied, so M1 must equal M0.
        assert simulator.results[source] == simulator.results[target]


def test_stim_text_to_pattern_splits_adjacent_feedback_and_unitary_operations() -> None:
    stim_text = "RX 0\nR 1\nM 0\nTICK\nCX rec[-1] 1\nH 1\nTICK\nMX 1"

    for seed in range(8):
        result = stim_text_to_pattern(stim_text)
        source = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 0)
        target = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 1)
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)

        simulator.simulate(rng=np.random.default_rng(seed))

        # H maps X^{m0}|0> to the X-basis state with outcome m0.
        assert simulator.results[target] == simulator.results[source]


def test_stim_text_to_pattern_accepts_feedback_fused_with_quantum_pairs() -> None:
    """``CX rec[-1] 1`` fused with a plain ``CX 2 3`` splits into feedback and unitary parts."""
    result = stim_text_to_pattern("M 0\nTICK\nCX rec[-1] 1 2 3")

    assert set(result.pattern.output_node_indices.values()) == {0, 1, 2, 3}
    simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
    simulator.simulate(rng=np.random.default_rng(3))


def test_stim_text_to_pattern_rejects_feedback_before_any_measurement_record() -> None:
    with pytest.raises(ValueError, match="before the beginning of time"):
        stim_text_to_pattern("CX rec[-1] 0")


def test_stim_text_to_pattern_preserves_unitary_semantics_across_ticks() -> None:
    initial = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    expected = np.asarray([1 + 1j, 1 - 1j], dtype=np.complex128) / 2

    for seed in range(8):
        pattern = stim_text_to_pattern("S 0\nTICK\nH 0\n").pattern
        simulator = PatternSimulator(pattern, SimulatorBackend.StateVector)
        simulator.state = StateVector(initial)
        simulator.simulate(rng=np.random.default_rng(seed))

        overlap = np.vdot(expected, simulator.state.state())
        assert np.isclose(abs(overlap), 1.0, atol=1e-9)


def test_stim_text_to_pattern_merge_safe_ticks_cancels_gates_across_ticks() -> None:
    text = "R 0\nTICK\nH 0\nTICK\nH 0\nTICK\nM 0"

    default_nodes = stim_text_to_pattern(text).pattern.frame.graphstate.number_of_nodes()
    merged_nodes = stim_text_to_pattern(text, merge_safe_ticks=True).pattern.frame.graphstate.number_of_nodes()

    assert default_nodes == 3
    assert merged_nodes == 1


def test_stim_text_to_pattern_merge_safe_ticks_folds_boundary_cliffords_across_ticks() -> None:
    text = "R 0\nTICK\nH 0\nTICK\nM 0"

    default_nodes = stim_text_to_pattern(text).pattern.frame.graphstate.number_of_nodes()
    merged_nodes = stim_text_to_pattern(text, merge_safe_ticks=True).pattern.frame.graphstate.number_of_nodes()

    assert default_nodes == 2
    assert merged_nodes == 1


def test_stim_text_to_pattern_merge_safe_ticks_keeps_detectors_deterministic() -> None:
    text = "R 0 1\nTICK\nH 0 1\nTICK\nCZ 0 1\nTICK\nH 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]"

    source = stim.Circuit(text)
    result = stim_text_to_pattern(text, merge_safe_ticks=True)
    compiled = stim.Circuit(stim_compile(result.pattern, emit_qubit_coords=False))

    assert result.pattern.frame.graphstate.number_of_nodes() == 3
    assert compiled.num_detectors == 1
    assert compiled.detector_error_model().num_errors == 0
    assert np.array_equal(
        compiled.reference_detector_and_observable_signs()[0],
        source.reference_detector_and_observable_signs()[0],
    )


@pytest.mark.parametrize("annotation", ["DETECTOR rec[-1]", "OBSERVABLE_INCLUDE(0) rec[-1]"])
def test_stim_text_to_pattern_merge_safe_ticks_preserves_reference_signs(annotation: str) -> None:
    source = stim.Circuit(f"RY 0\nTICK\nSQRT_X_DAG 0\nTICK\nM 0\n{annotation}")

    result = stim_circuit_to_pattern(source, merge_safe_ticks=True)
    compiled = stim.Circuit(stim_compile(result.pattern, emit_qubit_coords=False))

    source_detector_signs, source_observable_signs = source.reference_detector_and_observable_signs()
    compiled_detector_signs, compiled_observable_signs = compiled.reference_detector_and_observable_signs()
    assert np.array_equal(compiled_detector_signs, source_detector_signs)
    assert np.array_equal(compiled_observable_signs, source_observable_signs)


def test_stim_text_to_pattern_merge_safe_ticks_keeps_mpp_blocks_separate() -> None:
    text = "RX 0 1\nTICK\nMPP X0*X1\nTICK\nMPP X0*X1\nDETECTOR rec[-1] rec[-2]"

    result = stim_text_to_pattern(text, merge_safe_ticks=True)
    compiled = stim.Circuit(stim_compile(result.pattern, emit_qubit_coords=False))

    assert len(result.mpp_extractions) == 2
    assert compiled.detector_error_model().num_errors == 0


def test_stim_text_to_pattern_merge_safe_ticks_imports_sequential_anticommuting_mpp() -> None:
    result = stim_text_to_pattern("R 0\nTICK\nMPP X0\nTICK\nMPP Z0", merge_safe_ticks=True)

    assert len(result.mpp_extractions) == 2


def test_stim_text_to_pattern_merge_safe_ticks_keeps_mpp_apart_across_mpp_free_blocks() -> None:
    """An MPP block must not coalesce with a later one through an intervening MPP-free block."""
    result = stim_text_to_pattern("R 0 1\nTICK\nMPP X0\nTICK\nH 1\nTICK\nMPP Z0", merge_safe_ticks=True)

    assert len(result.mpp_extractions) == 2


def test_stim_text_to_pattern_merge_safe_ticks_keeps_feedback_import_unchanged() -> None:
    """Block normalization already splits this stream, so the merged import is identical."""
    text = "R 1\nM 0\nTICK\nCX rec[-1] 1\nTICK\nM 1"

    default_pattern = stim_text_to_pattern(text).pattern
    merged_pattern = stim_text_to_pattern(text, merge_safe_ticks=True).pattern

    assert ptn_dumps(merged_pattern) == ptn_dumps(default_pattern)


def test_stim_text_to_pattern_merge_safe_ticks_preserves_unitary_semantics() -> None:
    initial = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    expected = np.asarray([1 + 1j, 1 - 1j], dtype=np.complex128) / 2

    for seed in range(8):
        pattern = stim_text_to_pattern("S 0\nTICK\nH 0\n", merge_safe_ticks=True).pattern
        simulator = PatternSimulator(pattern, SimulatorBackend.StateVector)
        simulator.state = StateVector(initial)
        simulator.simulate(rng=np.random.default_rng(seed))

        overlap = np.vdot(expected, simulator.state.state())
        assert np.isclose(abs(overlap), 1.0, atol=1e-9)


def test_stim_import_entry_points_accept_merge_safe_ticks(tmp_path: Path) -> None:
    text = "R 0\nTICK\nH 0\nTICK\nH 0\nTICK\nM 0"
    path = tmp_path / "merge.stim"
    path.write_text(text, encoding="utf-8")

    from_text = stim_text_to_pattern(text, merge_safe_ticks=True)
    from_file = stim_file_to_pattern(path, merge_safe_ticks=True)
    from_circuit = stim_circuit_to_pattern(stim.Circuit(text), merge_safe_ticks=True)

    assert from_text.pattern.frame.graphstate.number_of_nodes() == 1
    assert from_file.pattern.frame.graphstate.number_of_nodes() == 1
    assert from_circuit.pattern.frame.graphstate.number_of_nodes() == 1


@pytest.mark.parametrize(
    ("stim_text", "expected"),
    [
        ("SQRT_Y 0", [0.0, 1.0]),
        ("C_XYZ 0", [(1 - 1j) / 2, (1 + 1j) / 2]),
    ],
)
def test_stim_text_to_pattern_preserves_negative_measurement_gate_semantics(
    stim_text: str, expected: list[complex]
) -> None:
    """Test the X- and Y- measurement basis gates end to end on a |+> input."""
    initial = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    expected_state = np.asarray(expected, dtype=np.complex128)

    for seed in range(8):
        pattern = stim_text_to_pattern(stim_text).pattern
        simulator = PatternSimulator(pattern, SimulatorBackend.StateVector)
        simulator.state = StateVector(initial)
        simulator.simulate(rng=np.random.default_rng(seed))

        overlap = np.vdot(expected_state, simulator.state.state())
        assert np.isclose(abs(overlap), 1.0, atol=1e-9)


def test_stim_text_to_pattern_preserves_sparse_qubit_coordinates() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(1, 2) 10
        QUBIT_COORDS(3) 99
        QUBIT_COORDS(4) 99
        H 99
        """
    )

    assert result.stim_to_qubit == {10: 0, 99: 1}
    assert result.pattern.input_coordinates
    assert set(result.pattern.input_coordinates.values()) == {(1.0, 2.0, 1.0), (3.0, 4.0, 0.0)}


def test_stim_text_to_pattern_warns_on_partial_qubit_coordinate_coverage() -> None:
    with pytest.warns(UserWarning, match="1 of 2 imported wires have no QUBIT_COORDS"):
        stim_text_to_pattern("QUBIT_COORDS(0, 0) 0\nR 0 1\nCZ 0 1")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1, 0) 1\nR 0 1\nCZ 0 1", id="full-coverage"),
        pytest.param("R 0 1\nCZ 0 1", id="no-coverage"),
    ],
)
def test_stim_text_to_pattern_stays_silent_on_uniform_coordinate_coverage(text: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stim_text_to_pattern(text)


def test_stim_text_to_pattern_aligns_parallel_gate_outputs_with_different_depths() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        H 0
        S 1
        """
    )
    graph = result.pattern.frame.graphstate
    output_coordinates = {qubit: graph.coordinates[node] for node, qubit in graph.output_node_indices.items()}
    lane_0_z = sorted(coord[2] for coord in graph.coordinates.values() if np.isclose(coord[0], 0.0))
    lane_1_z = sorted(coord[2] for coord in graph.coordinates.values() if np.isclose(coord[0], 1.0))

    assert output_coordinates == {0: (0.0, 0.0, 2.0), 1: (1.0, 0.0, 2.0)}
    assert lane_0_z == [0.0, 2.0]
    assert lane_1_z == [0.0, 1.0, 2.0]


def test_stim_text_to_pattern_relocates_idle_input_without_adding_a_wire_node() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        H 0
        """
    )
    graph = result.pattern.frame.graphstate
    idle_input = next(node for node, qubit in graph.input_node_indices.items() if qubit == 1)
    idle_output = next(node for node, qubit in graph.output_node_indices.items() if qubit == 1)

    assert graph.number_of_nodes() == 3
    assert idle_input == idle_output
    assert graph.coordinates[idle_input] == (1.0, 0.0, 1.0)
    assert graph.neighbors(idle_input) == set()


@pytest.mark.parametrize(
    ("instruction", "initial", "expected"),
    [
        ("H 0", [1, 0], [1 / np.sqrt(2), 1 / np.sqrt(2)]),
        ("S 0", [1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), 1j / np.sqrt(2)]),
        ("S_DAG 0", [1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), -1j / np.sqrt(2)]),
        ("X 0", [1, 0], [0, 1]),
        ("Y 0", [1, 0], [0, 1j]),
        ("Z 0", [1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), -1 / np.sqrt(2)]),
    ],
)
def test_stim_text_to_pattern_preserves_supported_single_qubit_gates(
    instruction: str,
    initial: list[complex],
    expected: list[complex],
) -> None:
    pattern = stim_text_to_pattern(instruction).pattern
    simulator = PatternSimulator(pattern, SimulatorBackend.StateVector)
    simulator.state = StateVector(initial)

    simulator.simulate(rng=np.random.default_rng(3))

    assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


@pytest.mark.parametrize(
    ("instruction", "initial", "expected"),
    [
        ("CX 0 1", [0, 0, 1, 0], [0, 0, 0, 1]),
        ("CZ 0 1", [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, -0.5]),
        ("SWAP 0 1", [0, 0, 1, 0], [0, 1, 0, 0]),
    ],
)
def test_stim_text_to_pattern_preserves_supported_two_qubit_gates(
    instruction: str,
    initial: list[complex],
    expected: list[complex],
) -> None:
    pattern = stim_text_to_pattern(instruction).pattern
    simulator = PatternSimulator(pattern, SimulatorBackend.StateVector)
    simulator.state = StateVector(initial)

    simulator.simulate(rng=np.random.default_rng(3))

    assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_imports_tick_separated_mpp_block() -> None:
    result = stim_text_to_pattern(
        """
        H 10
        TICK
        MPP X10*Z12
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(3) rec[-1]
        TICK
        CZ 10 12
        """
    )

    assert result.stim_to_qubit == {10: 0, 12: 1}
    assert len(result.mpp_extractions) == 1
    assert len(result.pattern.frame.parity_check_group) == 1
    assert set(result.pattern.frame.logical_observables) == {3}
    assert set(result.pattern.output_node_indices.values()) == {0, 1}


def test_stim_text_to_pattern_combines_commuting_mpp_instructions_in_one_tick_block() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        DETECTOR rec[-1]
        MPP Z1
        DETECTOR rec[-1]
        """
    )

    assert len(result.mpp_extractions) == 1
    assert result.mpp_extractions[0].supports == (((0, "X"),), ((1, "Z"),))
    assert len(result.pattern.frame.parity_check_group) == 2


def test_stim_text_to_pattern_rejects_anticommuting_mpp_in_one_tick_block() -> None:
    with pytest.raises(ValueError, match="must commute"):
        stim_text_to_pattern("MPP X0\nMPP Z0")


def test_stim_text_to_pattern_preserves_signed_mpp_measurement_result() -> None:
    result = stim_text_to_pattern("MPP !X0*Z1")
    extraction = result.mpp_extractions[0]
    graphstate = result.pattern.frame.graphstate
    negative_x_measurements = [
        node
        for node, meas_basis in graphstate.meas_bases.items()
        if isinstance(meas_basis, AxisMeasBasis) and meas_basis.axis is Axis.X and meas_basis.sign is Sign.MINUS
    ]
    compiled = stim_compile(result.pattern, emit_qubit_coords=False).splitlines()

    assert extraction.supports == (((0, "X"), (1, "Z")),)
    assert len(negative_x_measurements) == 1
    assert sum(line.startswith("MX !") for line in compiled) == 1


def test_stim_text_to_pattern_preserves_signed_mpp_y_measurement_axis() -> None:
    source = stim.Circuit("RY 0\nTICK\nMPP !Y0\nDETECTOR rec[-1]")
    result = stim_circuit_to_pattern(source)
    graphstate = result.pattern.frame.graphstate
    positive_y_measurements = [
        node
        for node, meas_basis in graphstate.meas_bases.items()
        if isinstance(meas_basis, AxisMeasBasis) and meas_basis.axis is Axis.Y and meas_basis.sign is Sign.PLUS
    ]
    compiled = stim.Circuit(stim_compile(result.pattern, emit_qubit_coords=False))

    # The Type-I Y leg contributes a minus sign, cancelling the source minus.
    assert len(positive_y_measurements) == 1
    assert np.array_equal(
        compiled.reference_detector_and_observable_signs()[0], source.reference_detector_and_observable_signs()[0]
    )


@pytest.mark.parametrize("y_foliation", list(YFoliation))
@pytest.mark.parametrize("num_y", range(6))
@pytest.mark.parametrize("inverted", [False, True])
def test_mpp_foliation_preserves_hermitian_product_sign(y_foliation: YFoliation, num_y: int, inverted: bool) -> None:
    source = stim.Circuit("RX 0\nR 1")
    if num_y:
        source.append("RY", list(range(2, num_y + 2)))
    product = ("!" if inverted else "") + "X0*Z1" + "".join(f"*Y{q}" for q in range(2, num_y + 2))
    source += stim.Circuit(f"MPP {product}\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")

    compiled = stim.Circuit(stim_compile(stim_circuit_to_pattern(source, y_foliation=y_foliation).pattern))

    assert compiled.detector_error_model().num_errors == 0
    for expected, actual in zip(
        source.reference_detector_and_observable_signs(),
        compiled.reference_detector_and_observable_signs(),
        strict=True,
    ):
        assert np.array_equal(actual, expected)


@pytest.mark.parametrize("y_foliation", list(YFoliation))
@pytest.mark.parametrize("num_y", [1, 2])
@pytest.mark.parametrize("inverted", [False, True])
def test_mpp_y_phase_correction_preserves_measurement_post_state(
    y_foliation: YFoliation, num_y: int, inverted: bool
) -> None:
    qubits = list(range(num_y))
    source = stim.Circuit()
    source.append("R", qubits)
    product = ("!" if inverted else "") + "*".join(f"Y{q}" for q in qubits)
    source += stim.Circuit(f"MPP {product}\nTICK")
    source.append("MY", qubits)
    source.append("DETECTOR", [stim.target_rec(-i) for i in range(1, num_y + 2)])

    compiled = stim.Circuit(stim_compile(stim_circuit_to_pattern(source, y_foliation=y_foliation).pattern))

    assert compiled.detector_error_model().num_errors == 0
    assert np.array_equal(
        source.reference_detector_and_observable_signs()[0], compiled.reference_detector_and_observable_signs()[0]
    )


@pytest.mark.parametrize("y_foliation", [YFoliation.TYPE_I, YFoliation.TYPE_II])
@pytest.mark.parametrize(
    "text",
    [
        "RX 0\nTICK\nMPP !X0\nDETECTOR rec[-1]",
        "RY 0\nTICK\nMPP !Y0\nDETECTOR rec[-1]",
        "R 0 1\nTICK\nMPP !Y0*X1\nTICK\nMPP !Y0*X1\nDETECTOR rec[-1] rec[-2]",
    ],
)
def test_stim_text_to_pattern_signed_mpp_rows_stay_deterministic(text: str, y_foliation: YFoliation) -> None:
    result = stim_text_to_pattern(text, y_foliation=y_foliation)
    compiled = stim.Circuit(stim_compile(result.pattern))

    assert compiled.detector_error_model().num_errors == 0


def _two_round_mpp_circuit(products: tuple[str, ...]) -> str:
    """Measure the same MPP products twice and compare the rounds with detectors."""
    qubits = sorted({int(match) for product in products for match in re.findall(r"[XYZ](\d+)", product)})
    mpp = "MPP " + " ".join(products)
    count = len(products)
    detectors = "\n".join(f"DETECTOR rec[{-1 - offset}] rec[{-1 - offset - count}]" for offset in range(count))
    return f"R {' '.join(str(qubit) for qubit in qubits)}\nTICK\n{mpp}\nTICK\n{mpp}\n{detectors}"


@pytest.mark.parametrize("y_foliation", [YFoliation.TYPE_I, YFoliation.TYPE_II])
@pytest.mark.parametrize(
    "products",
    [
        pytest.param(("Y0*Y1", "Y1*Y2"), id="one-yy-overlap"),
        pytest.param(("Y0*Z1*X2", "Y0*X1*Z2"), id="yy-overlap-with-mixed-pair"),
        pytest.param(("Y0*Z1*Z2", "Y0*X1*X2"), id="yy-overlap-with-forward-pairs"),
        pytest.param(("Z0*X1", "X0*Z1"), id="mixed-pairs-only"),
        pytest.param(("Y0*Y1*Y2*Y3", "Y2*Y3"), id="two-yy-overlaps"),
        pytest.param(("!Y0*Y1", "Y1*Y2"), id="signed-yy-overlap"),
    ],
)
def test_stim_text_to_pattern_shared_y_support_mpp_rounds_stay_deterministic(
    products: tuple[str, ...],
    y_foliation: YFoliation,
) -> None:
    result = stim_text_to_pattern(_two_round_mpp_circuit(products), y_foliation=y_foliation)
    compiled = stim.Circuit(stim_compile(result.pattern))

    assert compiled.detector_error_model().num_errors == 0


@pytest.mark.parametrize(
    ("y_foliation", "expected_node_count"),
    [(YFoliation.TYPE_I, 27), (YFoliation.TYPE_II, 28)],
)
def test_stim_text_to_pattern_builds_commuting_mpp_block_at_common_z(
    y_foliation: YFoliation,
    expected_node_count: int,
) -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        QUBIT_COORDS(2, 0) 2
        QUBIT_COORDS(3, 0) 3
        QUBIT_COORDS(4, 0) 4
        QUBIT_COORDS(5, 0) 5
        QUBIT_COORDS(6, 0) 6
        MPP X0*X1*X4*X5
        DETECTOR rec[-1]
        MPP Z0*Z1*Z2*Z3
        DETECTOR rec[-1]
        MPP Y0*X2*Z4*Z6
        DETECTOR rec[-1]
        MPP Z4*Z5
        DETECTOR rec[-1]
        MPP X1*X3
        DETECTOR rec[-1]
        MPP Z2*X6
        DETECTOR rec[-1]
        """,
        y_foliation=y_foliation,
    )
    graph = result.pattern.frame.graphstate
    z_coordinates = {coordinate[2] for coordinate in graph.coordinates.values()}

    assert len(result.mpp_extractions) == 1
    assert len(result.mpp_extractions[0].supports) == 6
    assert graph.number_of_nodes() == expected_node_count
    assert np.isclose(min(z_coordinates), 0.0)
    assert np.isclose(max(z_coordinates), 2.0)
    assert set(result.pattern.input_node_indices.values()) == set(range(7))
    assert set(result.pattern.output_node_indices.values()) == set(range(7))
    mixed_check_ancilla = next(iter(result.pattern.frame.parity_check_group[2]))
    mixed_loop_ancilla = next(iter(result.pattern.frame.parity_check_group[5]))
    assert graph.has_edge(mixed_check_ancilla, mixed_loop_ancilla)


def test_stim_text_to_pattern_advances_z_once_per_mpp_tick_block() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        MPP X0
        MPP X1
        TICK
        MPP X0*X1
        """
    )
    graph = result.pattern.frame.graphstate
    z_coordinates = {coordinate[2] for coordinate in graph.coordinates.values()}

    assert len(result.mpp_extractions) == 2
    assert np.isclose(max(z_coordinates), 4.0)


def test_stim_text_to_pattern_relocates_idle_input_to_mpp_output_layer() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        MPP X0
        """
    )
    graph = result.pattern.frame.graphstate
    idle_input = next(node for node, qubit in graph.input_node_indices.items() if qubit == 1)
    idle_output = next(node for node, qubit in graph.output_node_indices.items() if qubit == 1)
    active_output = next(node for node, qubit in graph.output_node_indices.items() if qubit == 0)

    assert idle_input == idle_output
    assert graph.coordinates[idle_input] == (1.0, 0.0, 2.0)
    assert graph.coordinates[active_output] == (0.0, 0.0, 2.0)
    assert graph.neighbors(idle_input) == set()


def test_stim_text_to_pattern_derives_complete_zflow_from_xflow() -> None:
    result = stim_text_to_pattern("H 0\nTICK\nMPP X0")
    frame = result.pattern.frame

    assert frame.zflow == {node: odd_neighbors(targets, frame.graphstate) for node, targets in frame.xflow.items()}


def test_stim_text_to_pattern_excludes_mpp_ancilla_from_xflow() -> None:
    result = stim_text_to_pattern("MPP X0\nDETECTOR rec[-1]")
    frame = result.pattern.frame

    ancilla_nodes = frame.parity_check_group[0]
    assert len(ancilla_nodes) == 1
    assert set(frame.xflow) == set(frame.graphstate.meas_bases) - ancilla_nodes
    assert all(targets.isdisjoint(ancilla_nodes) for targets in frame.xflow.values())


def test_stim_text_to_pattern_appends_output_after_type_i_mpp_measurements() -> None:
    result = stim_text_to_pattern("MPP X0")
    graph = result.pattern.frame.graphstate

    assert graph.number_of_nodes() == 4
    assert len(graph.meas_bases) == 3
    assert len(graph.output_node_indices) == 1
    assert next(iter(graph.output_node_indices)) not in graph.meas_bases


def test_stim_text_to_pattern_appends_output_after_type_ii_y_measurements() -> None:
    result = stim_text_to_pattern("MPP Y0", y_foliation=YFoliation.TYPE_II)
    graph = result.pattern.frame.graphstate
    y_measurements = [
        basis for basis in graph.meas_bases.values() if isinstance(basis, AxisMeasBasis) and basis.axis == Axis.Y
    ]

    assert graph.number_of_nodes() == 5
    assert len(y_measurements) == 3
    assert len(graph.output_node_indices) == 1
    assert next(iter(graph.output_node_indices)) not in graph.meas_bases


def test_stim_import_entry_points_accept_type_ii_foliation(tmp_path: Path) -> None:
    stim_path = tmp_path / "y_measurement.stim"
    stim_path.write_text("MPP Y0", encoding="utf-8")

    circuit_result = stim_circuit_to_pattern(stim.Circuit("MPP Y0"), y_foliation=YFoliation.TYPE_II)
    file_result = stim_file_to_pattern(stim_path, y_foliation=YFoliation.TYPE_II)

    for result in (circuit_result, file_result):
        axes = [
            basis.axis
            for basis in result.pattern.frame.graphstate.meas_bases.values()
            if isinstance(basis, AxisMeasBasis)
        ]
        assert axes.count(Axis.Y) == 3


@pytest.mark.parametrize(
    ("instruction", "expected_axis"),
    [
        ("M 10", Axis.Z),
        ("MZ 10", Axis.Z),
        ("MX 10", Axis.X),
        ("MY 10", Axis.Y),
    ],
)
def test_stim_text_to_pattern_imports_single_qubit_pauli_measurements(
    instruction: str,
    expected_axis: Axis,
) -> None:
    result = stim_text_to_pattern(instruction)

    measurements = [command for command in result.pattern.commands if isinstance(command, M)]

    assert result.mpp_extractions == ()
    assert result.stim_to_qubit == {10: 0}
    assert result.pattern.input_node_indices == {0: 0}
    assert result.pattern.output_node_indices == {0: 0}
    assert len(measurements) == 1
    assert measurements[0].node == 0
    assert isinstance(measurements[0].meas_basis, AxisMeasBasis)
    assert measurements[0].meas_basis.axis == expected_axis
    assert measurements[0].meas_basis.sign == Sign.PLUS


def test_stim_text_to_pattern_assigns_single_measurement_to_existing_wire_node() -> None:
    result = stim_text_to_pattern("QUBIT_COORDS(1, 2) 10\nH 10\nTICK\nMX 10")
    output_node = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 0)
    output_measurements = [
        command for command in result.pattern.commands if isinstance(command, M) and command.node == output_node
    ]

    assert result.mpp_extractions == ()
    assert len(output_measurements) == 1
    assert isinstance(output_measurements[0].meas_basis, AxisMeasBasis)
    assert output_measurements[0].meas_basis.axis == Axis.X
    assert output_measurements[0].meas_basis.sign == Sign.PLUS
    assert result.pattern.frame.graphstate.coordinates[output_node] == (1.0, 2.0, 1.0)


def test_stim_text_to_pattern_preserves_mpp_lane_coordinate_for_terminal_measurement() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(1, 2) 0
        MPP X0
        TICK
        MX 0
        """
    )
    graph = result.pattern.frame.graphstate
    output_node = next(node for node, qubit in result.pattern.output_node_indices.items() if qubit == 0)
    output_basis = graph.meas_bases[output_node]

    assert graph.number_of_nodes() == 4
    assert graph.coordinates[output_node] == (1.0, 2.0, 2.0)
    assert isinstance(output_basis, AxisMeasBasis)
    assert output_basis.axis == Axis.X


def test_stim_text_to_pattern_places_gate_after_mpp_at_next_z_layer() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(1, 2) 0
        MPP X0
        TICK
        H 0
        TICK
        MX 0
        """
    )
    graph = result.pattern.frame.graphstate
    output_node = next(node for node, qubit in graph.output_node_indices.items() if qubit == 0)

    assert graph.coordinates[output_node] == (1.0, 2.0, 3.0)
    assert all(len(coord) == 3 for coord in graph.coordinates.values())
    assert {coord[2] for coord in graph.coordinates.values()} == {0.0, 1.0, 2.0, 3.0}


def test_stim_text_to_pattern_composes_gate_output_with_mpp_input_at_same_z() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        H 0
        TICK
        MPP X0*Z1
        """
    )
    graph = result.pattern.frame.graphstate
    input_coordinates = {qubit: graph.coordinates[node] for node, qubit in graph.input_node_indices.items()}
    output_coordinates = {qubit: graph.coordinates[node] for node, qubit in graph.output_node_indices.items()}

    assert input_coordinates == {0: (0.0, 0.0, 0.0), 1: (1.0, 0.0, 1.0)}
    assert output_coordinates == {0: (0.0, 0.0, 3.0), 1: (1.0, 0.0, 3.0)}
    assert {(coord[0], coord[2]) for coord in graph.coordinates.values()} >= {
        (0.0, 1.0),
        (1.0, 1.0),
    }


@pytest.mark.parametrize(
    ("instruction", "expected_axis"),
    [
        ("MXX 10 12", "X"),
        ("MYY 10 12", "Y"),
        ("MZZ 10 12", "Z"),
    ],
)
def test_stim_text_to_pattern_imports_pair_pauli_measurements(
    instruction: str,
    expected_axis: str,
) -> None:
    result = stim_text_to_pattern(instruction)

    assert result.mpp_extractions[0].supports == (((10, expected_axis), (12, expected_axis)),)
    assert result.stim_to_qubit == {10: 0, 12: 1}


def test_stim_text_to_pattern_preserves_multiple_measurement_results_in_target_order() -> None:
    result = stim_text_to_pattern(
        """
        M 0 2
        MXX 1 3 4 5
        DETECTOR rec[-4] rec[-1]
        """
    )

    assert result.mpp_extractions[0].supports == (
        ((1, "X"), (3, "X")),
        ((4, "X"), (5, "X")),
    )
    direct_measurements = [command for command in result.pattern.commands if isinstance(command, M)]
    assert (
        sum(
            isinstance(command.meas_basis, AxisMeasBasis) and command.meas_basis.axis == Axis.Z
            for command in direct_measurements
        )
        == 2
    )
    assert len(result.pattern.frame.parity_check_group) == 1
    assert len(result.pattern.frame.parity_check_group[0]) == 2


def test_stim_text_to_pattern_maps_m_and_mpp_records_to_one_detector() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        X_ERROR(0.01) 7
        M 7
        DETECTOR rec[-2] rec[-1]
        """
    )

    assert result.mpp_extractions[0].supports == (((0, "X"),),)
    assert any(
        isinstance(command, M) and isinstance(command.meas_basis, AxisMeasBasis) and command.meas_basis.axis == Axis.Z
        for command in result.pattern.commands
    )
    assert len(result.pattern.frame.parity_check_group) == 1
    assert len(result.pattern.frame.parity_check_group[0]) == 2


def test_stim_text_to_pattern_omits_noise_and_measurement_error_probabilities() -> None:
    result = stim_text_to_pattern(
        """
        DEPOLARIZE1(0.25) 0
        X_ERROR(0.125) 0
        MX(0.5) 0
        DETECTOR rec[-1]
        """
    )

    assert result.mpp_extractions == ()
    measurements = [command for command in result.pattern.commands if isinstance(command, M)]
    assert len(measurements) == 1
    assert isinstance(measurements[0].meas_basis, AxisMeasBasis)
    assert measurements[0].meas_basis.axis == Axis.X
    assert len(result.pattern.frame.parity_check_group) == 1


def test_stim_text_to_pattern_preserves_ideal_herald_records_as_zero() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        HERALDED_ERASE(0.25) 0
        DETECTOR rec[-2] rec[-1]
        """
    )

    assert result.mpp_extractions[0].supports == (((0, "X"),),)
    assert len(result.pattern.frame.parity_check_group) == 1
    assert len(result.pattern.frame.parity_check_group[0]) == 1


def test_stim_text_to_pattern_preserves_cross_block_detector_records() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        TICK
        MPP Z0
        DETECTOR rec[-2]
        """
    )

    assert len(result.mpp_extractions) == 2
    assert len(result.pattern.frame.parity_check_group) == 1
    assert len(result.pattern.frame.parity_check_group[0]) == 1


def test_stim_text_to_pattern_tracks_all_record_types_with_global_indices() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        HERALDED_ERASE(0.25) 2
        M 1
        TICK
        MPP Z0
        DETECTOR rec[-4] rec[-3] rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(5) rec[-4] rec[-1]
        """
    )

    assert result.stim_to_qubit == {0: 0, 1: 1}
    assert len(result.mpp_extractions) == 2
    for extraction in result.mpp_extractions:
        assert extraction.detector_record_indices == (frozenset({0, 1, 2, 3}),)
        assert extraction.logical_observable_record_indices == {5: frozenset({0, 3})}
    assert len(result.pattern.frame.parity_check_group) == 1
    assert len(result.pattern.frame.parity_check_group[0]) == 3
    assert len(result.pattern.frame.logical_observables[5]) == 2


@pytest.mark.parametrize(
    "text",
    [
        "RX 0\nMPP X0\nDETECTOR rec[-1]",
        "MPP X0\nTICK\nMPP X0\nDETECTOR rec[-1] rec[-2]",
    ],
)
def test_stim_text_to_pattern_preserves_deterministic_mpp_detectors(text: str) -> None:
    pattern = stim_text_to_pattern(text).pattern
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    compiled.detector_error_model()


@pytest.mark.parametrize("y_foliation", [YFoliation.TYPE_I, YFoliation.TYPE_II])
def test_stim_text_to_pattern_preserves_detectors_for_twisted_stabilizer_orders(
    y_foliation: YFoliation,
) -> None:
    pattern = stim_text_to_pattern(
        """
        MPP X0*Z1
        MPP Z0*X1
        TICK
        MPP X0*Z1
        DETECTOR rec[-1] rec[-3]
        MPP Z0*X1
        DETECTOR rec[-1] rec[-3]
        """,
        y_foliation=y_foliation,
    ).pattern
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    assert compiled.detector_error_model().num_detectors == 2


@pytest.mark.parametrize(
    ("text", "expected_ancilla_axis"),
    [
        ("RY 0\nTICK\nMPP Y0\nDETECTOR rec[-1]", Axis.Y),
        ("RY 0 1\nTICK\nMPP Y0*Y1\nDETECTOR rec[-1]", Axis.X),
    ],
)
def test_stim_text_to_pattern_preserves_deterministic_type_i_y_mpp_detector(
    text: str,
    expected_ancilla_axis: Axis,
) -> None:
    pattern = stim_text_to_pattern(text, y_foliation=YFoliation.TYPE_I).pattern
    ancilla_node = next(iter(pattern.frame.parity_check_group[0]))
    ancilla_basis = pattern.frame.graphstate.meas_bases[ancilla_node]
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    assert isinstance(ancilla_basis, AxisMeasBasis)
    assert ancilla_basis.axis == expected_ancilla_axis
    compiled.detector_error_model()


def test_stim_text_to_pattern_composes_mpp_output_into_next_mpp_input() -> None:
    result = stim_text_to_pattern("MPP X0\nTICK\nMPP X0")
    graph = result.pattern.frame.graphstate

    assert graph.number_of_nodes() == 7
    assert len(graph.meas_bases) == 6
    assert len(graph.input_node_indices) == 1
    assert len(graph.output_node_indices) == 1


def test_stim_text_to_pattern_accepts_annotation_only_tick_block() -> None:
    result = stim_text_to_pattern(
        """
        MPP X0
        TICK
        DETECTOR rec[-1]
        """
    )

    assert len(result.pattern.frame.parity_check_group) == 1


@pytest.mark.parametrize(
    ("text", "expected_axis", "expected_sign"),
    [
        ("H 0\nM 0", Axis.X, Sign.PLUS),
        ("H 0\nMX 0", Axis.Z, Sign.PLUS),
        ("H 0\nMY 0", Axis.Y, Sign.MINUS),
    ],
)
def test_stim_text_to_pattern_folds_clifford_into_same_tick_measurement(
    text: str,
    expected_axis: Axis,
    expected_sign: Sign,
) -> None:
    result = stim_text_to_pattern(text)
    graph = result.pattern.frame.graphstate
    measurements = [command for command in result.pattern.commands if isinstance(command, M)]

    assert graph.number_of_nodes() == 1
    assert len(measurements) == 1
    assert isinstance(measurements[0].meas_basis, AxisMeasBasis)
    assert measurements[0].meas_basis.axis == expected_axis
    assert measurements[0].meas_basis.sign == expected_sign


def test_stim_text_to_pattern_splits_mixed_tick_block_across_qubits() -> None:
    result = stim_text_to_pattern("H 1\nM 0")
    measurements = [command for command in result.pattern.commands if isinstance(command, M)]
    measured_axes = [
        command.meas_basis.axis for command in measurements if isinstance(command.meas_basis, AxisMeasBasis)
    ]

    assert set(result.pattern.output_node_indices.values()) == {0, 1}
    assert Axis.Z in measured_axes
    simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
    simulator.simulate(rng=np.random.default_rng(3))
    assert np.isclose(abs(np.vdot(np.asarray([1.0, 1.0]) / np.sqrt(2), simulator.state.state())), 1.0, atol=1e-9)


@pytest.mark.parametrize("measurement", ["MPP X0", "MXX 0 1"])
def test_stim_text_to_pattern_accepts_clifford_with_pauli_product_in_one_tick(measurement: str) -> None:
    result = stim_text_to_pattern(f"H 0\n{measurement}\nDETECTOR rec[-1]")

    assert len(result.mpp_extractions) == 1
    assert len(result.pattern.frame.parity_check_group) == 1


def test_stim_text_to_pattern_orders_clifford_before_same_tick_pauli_product() -> None:
    pattern = stim_text_to_pattern("RX 0\nTICK\nH 0\nMPP Z0\nDETECTOR rec[-1]").pattern
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    compiled.detector_error_model()


def test_stim_text_to_pattern_orders_clifford_before_same_tick_measurement_with_detector() -> None:
    pattern = stim_text_to_pattern("RX 0\nTICK\nH 0\nM 0\nDETECTOR rec[-1]").pattern
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    compiled.detector_error_model()


@pytest.mark.parametrize(
    ("instruction", "expected_axis", "compiled_instruction"),
    [
        ("R 0", Axis.Z, "R 0"),
        ("RZ 0", Axis.Z, "R 0"),
        ("RX 0", Axis.X, "RX 0"),
        ("RY 0", Axis.Y, "RY 0"),
    ],
)
def test_stim_text_to_pattern_imports_initial_reset(
    instruction: str,
    expected_axis: Axis,
    compiled_instruction: str,
) -> None:
    result = stim_text_to_pattern(instruction)
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 0)

    assert result.pattern.input_initializations[input_node].axis == expected_axis
    assert compiled_instruction in stim_compile(result.pattern, emit_qubit_coords=False).splitlines()


def test_stim_text_to_pattern_folds_initial_h_into_rx_and_aligns_input_z() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        R 0 1
        H 1
        """
    )
    graph = result.pattern.frame.graphstate
    input_nodes = {qubit: node for node, qubit in graph.input_node_indices.items()}
    compiled = stim_compile(result.pattern, emit_qubit_coords=False).splitlines()

    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 0
    assert graph.input_initializations[input_nodes[0]].axis == Axis.Z
    assert graph.input_initializations[input_nodes[1]].axis == Axis.X
    assert graph.coordinates[input_nodes[0]] == (0.0, 0.0, 0.0)
    assert graph.coordinates[input_nodes[1]] == (1.0, 0.0, 0.0)
    assert f"R {input_nodes[0]}" in compiled
    assert f"RX {input_nodes[1]}" in compiled


def test_stim_text_to_pattern_removes_clifford_preserving_initial_reset_state() -> None:
    result = stim_text_to_pattern("QUBIT_COORDS(0, 0) 0\nR 0\nS 0")
    graph = result.pattern.frame.graphstate
    input_node = next(iter(graph.input_node_indices))

    assert graph.number_of_nodes() == 1
    assert graph.input_initializations[input_node].axis == Axis.Z
    assert graph.coordinates[input_node] == (0.0, 0.0, 0.0)


def test_stim_text_to_pattern_uses_last_leading_reset() -> None:
    result = stim_text_to_pattern("R 0\nRY 0\nH 0")
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 0)

    assert result.pattern.input_initializations[input_node].axis == Axis.Y


def test_stim_text_to_pattern_allows_initial_reset_after_other_qubit_operation() -> None:
    result = stim_text_to_pattern("H 0\nR 1")
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 1)

    assert result.pattern.input_initializations[input_node].axis == Axis.Z


@pytest.mark.parametrize(
    ("reset", "measurement", "axis"),
    [("R", "M", Axis.Z), ("RX", "MX", Axis.X), ("RY", "MY", Axis.Y)],
)
def test_stim_text_to_pattern_reinitializes_measured_qubit_on_fresh_wire(
    reset: str, measurement: str, axis: Axis
) -> None:
    result = stim_text_to_pattern(f"M 0\n{reset} 0\nTICK\n{measurement} 0\nDETECTOR rec[-1]")

    assert result.stim_to_qubit == {0: 0}
    assert result.qubit_to_stim == {0: 0, 1: 0}
    fresh_input = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 1)
    assert result.pattern.input_initializations[fresh_input].axis == axis
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert not compiled.compile_detector_sampler().sample(shots=32).any()


def test_stim_text_to_pattern_reset_reuse_keeps_syndrome_detector_deterministic() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 0) 1
        RX 0
        R 1
        TICK
        CZ 0 1
        TICK
        M 1
        R 1
        TICK
        CZ 0 1
        TICK
        M 1
        DETECTOR rec[-1] rec[-2]
        TICK
        MX 0
        """
    )
    graph = result.pattern.frame.graphstate
    fresh_input = next(node for node, q_index in graph.input_node_indices.items() if q_index == 2)
    coordinate = graph.coordinates[fresh_input]

    is_runnable(result.pattern)
    assert result.stim_to_qubit == {0: 0, 1: 1}
    assert result.qubit_to_stim == {0: 0, 1: 1, 2: 1}
    assert coordinate[:2] == (1.0, 0.0)
    assert coordinate[2] > 0
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert not compiled.compile_detector_sampler().sample(shots=32).any()


def test_stim_text_to_pattern_reset_on_live_wire_keeps_old_wire_as_output() -> None:
    result = stim_text_to_pattern("H 0\nTICK\nR 0\nTICK\nM 0\nDETECTOR rec[-1]")

    assert result.qubit_to_stim == {0: 0, 1: 0}
    assert set(result.pattern.output_node_indices.values()) == {0, 1}
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert not compiled.compile_detector_sampler().sample(shots=32).any()


def test_stim_text_to_pattern_mpp_after_reset_reports_the_measured_lifetime() -> None:
    result = stim_text_to_pattern("H 0\nTICK\nR 0\nTICK\nMPP Z0")

    extraction = result.mpp_extractions[0]
    (support,) = extraction.supports
    ((measured_wire, pauli),) = support
    # The MPP measured the reset lifetime, not the wire that `H 0` acted on.
    assert pauli == "Z"
    assert measured_wire != 0
    assert extraction.stim_to_column == {measured_wire: 0}
    assert extraction.column_to_stim == {0: measured_wire}
    assert result.wire_to_stim[measured_wire] == 0
    assert result.stim_to_qubit == {0: 0}
    assert result.stim_to_final_qubit == {0: 1}


def test_stim_text_to_pattern_mpp_rounds_across_a_reset_use_separate_columns() -> None:
    result = stim_text_to_pattern(
        """
        QUBIT_COORDS(3, 4) 0
        QUBIT_COORDS(5, 6) 1
        MPP Z0*Z1
        TICK
        R 0
        TICK
        MPP Z0*Z1
        """
    )

    first, second = result.mpp_extractions
    # Each round measures the lifetime that existed then, so the wire ids of
    # qubit 0 differ; `wire_to_stim` recovers the original circuit ids.
    assert [[result.wire_to_stim[wire] for wire, _pauli in support] for support in first.supports] == [[0, 1]]
    assert [[result.wire_to_stim[wire] for wire, _pauli in support] for support in second.supports] == [[0, 1]]
    first_lifetime = next(wire for wire in first.stim_to_column if result.wire_to_stim[wire] == 0)
    second_lifetime = next(wire for wire in second.stim_to_column if result.wire_to_stim[wire] == 0)
    assert first_lifetime == 0
    assert second_lifetime != first_lifetime
    # Columns keep the physical position of the qubit they came from.
    coordinates = second.code.qubit_coord
    assert coordinates is not None
    assert {coordinates[column] for column in second.column_to_stim} == {(3.0, 4.0), (5.0, 6.0)}


def test_stim_text_to_pattern_reset_on_entangled_wire_keeps_detectors_deterministic() -> None:
    """A live reset of an entangled qubit reproduces Stim's recorded measurements."""
    result = stim_text_to_pattern(
        """
        R 0 1
        TICK
        H 0
        TICK
        CX 0 1
        TICK
        R 0
        TICK
        M 0
        DETECTOR rec[-1]
        TICK
        M 1
        """
    )

    assert result.stim_to_final_qubit == {0: 2, 1: 1}
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert not compiled.compile_detector_sampler().sample(shots=32).any()


def test_stim_text_to_pattern_uses_last_reset_before_reuse() -> None:
    result = stim_text_to_pattern("M 0\nR 0\nRX 0\nTICK\nMX 0\nDETECTOR rec[-1]")

    assert result.qubit_to_stim == {0: 0, 1: 0}
    fresh_input = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 1)
    assert result.pattern.input_initializations[fresh_input].axis == Axis.X
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert not compiled.compile_detector_sampler().sample(shots=32).any()


def test_terminal_readout_does_not_add_an_idle_layer_on_continuing_wires() -> None:
    coordinates = "QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(4, 0) 1\n"
    before = "MPP Z1\nTICK\n"
    after = "MPP Z1\n"
    baseline = stim_text_to_pattern(coordinates + before + after).pattern.frame.graphstate
    measured = stim_text_to_pattern(coordinates + before + "M 0\nTICK\n" + after).pattern.frame.graphstate
    baseline_wire = sorted(coord for coord in baseline.coordinates.values() if coord[:2] == (4.0, 0.0))
    measured_wire = sorted(coord for coord in measured.coordinates.values() if coord[:2] == (4.0, 0.0))
    assert measured_wire == baseline_wire
    assert [coord[2] for coord in measured_wire] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_stim_text_to_pattern_rejects_duplicate_qubit_coordinates() -> None:
    with pytest.raises(ValueError, match="distinct XY projections"):
        stim_text_to_pattern("QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(0, 0) 1\nCZ 0 1")


def test_stim_text_to_pattern_rejects_coordinates_sharing_an_xy_projection() -> None:
    with pytest.raises(ValueError, match="distinct XY projections"):
        stim_text_to_pattern(
            "QUBIT_COORDS(0, 0, 1) 0\nQUBIT_COORDS(0, 0, 2) 1\nCZ 0 1",
            coord_dims=3,
        )


def test_stim_text_to_pattern_issues_new_qubit_index_for_reused_qubit() -> None:
    result = stim_text_to_pattern("M 0\nTICK\nH 0")

    assert result.stim_to_qubit == {0: 0}
    assert result.qubit_to_stim == {0: 0, 1: 0}
    assert set(result.pattern.output_node_indices.values()) == {1}


def test_stim_text_to_pattern_continues_reused_wire_in_post_measurement_state() -> None:
    for seed in range(8):
        result = stim_text_to_pattern("M 0\nTICK\nH 0")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        outcome = next(iter(simulator.results.values()))
        expected = np.asarray([1.0, (-1.0) ** outcome], dtype=np.complex128) / np.sqrt(2)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_places_reused_wire_at_same_xy_and_new_z() -> None:
    result = stim_text_to_pattern("QUBIT_COORDS(1, 2) 0\nM 0\nTICK\nH 0")
    graph = result.pattern.frame.graphstate
    coordinates = sorted(graph.coordinates.values(), key=operator.itemgetter(2))

    assert len(coordinates) == graph.number_of_nodes()
    assert all(coordinate[:2] == (1.0, 2.0) for coordinate in coordinates)
    assert coordinates[0] == (1.0, 2.0, 0.0)
    assert all(coordinate[2] > 0.0 for coordinate in coordinates[1:])


@pytest.mark.parametrize(
    ("measurement", "expected_axis"),
    [("M", Axis.Z), ("MX", Axis.X), ("MY", Axis.Y)],
)
def test_stim_text_to_pattern_repeated_measurement_outcomes_agree(
    measurement: str,
    expected_axis: Axis,
) -> None:
    for seed in range(8):
        result = stim_text_to_pattern(f"{measurement} 0\nTICK\n{measurement} 0")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        assert len(simulator.results) == 2
        assert len(set(simulator.results.values())) == 1

    graph = stim_text_to_pattern(f"{measurement} 0\nTICK\n{measurement} 0").pattern.frame.graphstate
    continuation_node = next(node for node, qubit in graph.input_node_indices.items() if qubit == 1)
    assert graph.input_initializations[continuation_node].axis == expected_axis


@pytest.mark.parametrize(
    "text",
    [
        "M 0\nTICK\nM 0\nDETECTOR rec[-1] rec[-2]",
        "MX 0\nTICK\nMX 0\nDETECTOR rec[-1] rec[-2]",
        "MY 0\nTICK\nMY 0\nDETECTOR rec[-1] rec[-2]",
        "M 0\nTICK\nH 0\nTICK\nMX 0\nDETECTOR rec[-1] rec[-2]",
        "MX 0\nTICK\nH 0\nTICK\nM 0\nDETECTOR rec[-1] rec[-2]",
        "MY 0\nTICK\nSQRT_Y 0\nTICK\nMY 0\nDETECTOR rec[-1] rec[-2]",
        "M 0\nTICK\nM 0\nTICK\nM 0\nDETECTOR rec[-1] rec[-3]",
        "M 0\nTICK\nMPP Z0\nDETECTOR rec[-1] rec[-2]",
        "M 0\nTICK\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-2]",
    ],
)
def test_stim_text_to_pattern_preserves_deterministic_annotations_across_reuse(text: str) -> None:
    pattern = stim_text_to_pattern(text).pattern
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    compiled.detector_error_model()


def test_stim_text_to_pattern_allows_pauli_product_after_single_measurement() -> None:
    result = stim_text_to_pattern("M 0\nTICK\nMPP X0")

    assert len(result.mpp_extractions) == 1
    assert result.qubit_to_stim == {0: 0, 1: 0}
    simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
    simulator.simulate(rng=np.random.default_rng(3))


def test_stim_text_to_pattern_entangles_reused_wire_after_measurement() -> None:
    for seed in range(8):
        result = stim_text_to_pattern("RX 0 1\nM 0\nTICK\nCZ 0 1")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        outcome = int(next(iter(simulator.results.values())))
        reused_wire = np.zeros(2, dtype=np.complex128)
        reused_wire[outcome] = 1.0
        partner_wire = np.asarray([1.0, (-1.0) ** outcome], dtype=np.complex128) / np.sqrt(2)
        expected = np.kron(partner_wire, reused_wire)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_keeps_measured_state_when_qubit_is_reused() -> None:
    result = stim_text_to_pattern("H 0\nM 0\nTICK\nH 0\nTICK\nMX 0\nDETECTOR rec[-1] rec[-2]")
    graph = result.pattern.frame.graphstate
    measured_axes = [basis.axis for basis in graph.meas_bases.values() if isinstance(basis, AxisMeasBasis)]
    compiled = stim.Circuit(stim_compile(result.pattern, emit_qubit_coords=False))

    assert Axis.Z in measured_axes
    compiled.detector_error_model()


def test_stim_text_to_pattern_rejects_reuse_after_inverted_measurement() -> None:
    with pytest.raises(ValueError, match="inverted single-qubit measurement"):
        stim_text_to_pattern("M !0\nTICK\nH 0")


@pytest.mark.parametrize(
    ("measurement", "reset_axis"),
    [("MR", Axis.Z), ("MRX", Axis.X), ("MRY", Axis.Y)],
)
def test_stim_text_to_pattern_reuses_qubit_after_measure_reset(measurement: str, reset_axis: Axis) -> None:
    result = stim_text_to_pattern(f"{measurement} 0\nTICK\nH 0")
    graph = result.pattern.frame.graphstate

    assert result.qubit_to_stim == {0: 0, 1: 0}
    continuation_node = next(node for node, qubit in graph.input_node_indices.items() if qubit == 1)
    assert graph.input_initializations[continuation_node].axis == reset_axis


def test_stim_text_to_pattern_measure_reset_continuation_is_outcome_independent() -> None:
    """``MR 0`` re-prepares |0>, so the reused wire ends in H|0> = |+> for every outcome."""
    for seed in range(8):
        result = stim_text_to_pattern("H 0\nTICK\nMR 0\nTICK\nH 0")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        expected = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


@pytest.mark.parametrize(
    "text",
    [
        "MR 0\nTICK\nM 0\nDETECTOR rec[-1]",
        "MRX 0\nTICK\nMX 0\nDETECTOR rec[-1]",
        "MRY 0\nTICK\nMY 0\nDETECTOR rec[-1]",
        "MRZ 0\nTICK\nMR 0\nDETECTOR rec[-1]",
        "MR !0\nTICK\nM 0\nDETECTOR rec[-1]",
    ],
)
def test_stim_text_to_pattern_measurement_after_measure_reset_is_deterministic(text: str) -> None:
    pattern = stim_text_to_pattern(text).pattern
    compiled = stim.Circuit(stim_compile(pattern, emit_qubit_coords=False))

    compiled.detector_error_model()


def test_stim_text_to_pattern_accepts_clifford_with_measure_reset_in_one_tick() -> None:
    """``H 0`` and ``MR 0`` in one TICK split into parts; the reset still re-prepares |0>."""
    for seed in range(8):
        result = stim_text_to_pattern("H 0\nMR 0\nH 0")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        expected = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_measure_reset_entangled_partner_keeps_outcome() -> None:
    """MR on one half of a CZ pair: partner keeps the collapsed state, reused wire restarts at |0>."""
    for seed in range(8):
        result = stim_text_to_pattern("RX 0 1\nCZ 0 1\nTICK\nMR 0\nTICK\nH 0\nDETECTOR rec[-1]")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        record_node = next(iter(result.pattern.frame.parity_check_group[0]))
        outcome = int(simulator.results[record_node])
        reused_wire = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
        partner_wire = np.asarray([1.0, (-1.0) ** outcome], dtype=np.complex128) / np.sqrt(2)
        expected = np.kron(partner_wire, reused_wire)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_terminal_measure_reset_matches_plain_measurement() -> None:
    result = stim_text_to_pattern("MR 0")
    graph = result.pattern.frame.graphstate
    measurements = [command for command in result.pattern.commands if isinstance(command, M)]

    assert graph.number_of_nodes() == 1
    assert len(measurements) == 1


@pytest.mark.parametrize("text", ["M 0 0", "M 0\nM 0"])
def test_stim_text_to_pattern_sequences_repeated_measurement_in_one_tick(text: str) -> None:
    for seed in range(4):
        result = stim_text_to_pattern(text)
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        assert len(simulator.results) == 2
        assert len(set(simulator.results.values())) == 1


_DIFFERENTIAL_GATES = ("H", "S", "S_DAG", "X", "Z", "SQRT_Y", "C_XYZ")
_DIFFERENTIAL_MEASUREMENTS = ("M", "MX", "MY", "MR", "MRX", "MRY")
_POSTSELECT_AXES = {"M": "z", "MX": "x", "MY": "y", "MR": "z", "MRX": "x", "MRY": "y"}
_RESET_AFTER_MEASURE = {"MR": "R", "MRX": "RX", "MRY": "RY"}


def _random_wire_circuit(rng: np.random.Generator) -> str:
    lines: list[str] = []
    for _ in range(int(rng.integers(1, 4))):
        for _ in range(int(rng.integers(0, 3))):
            lines.append(f"{rng.choice(_DIFFERENTIAL_GATES)} 0")
            if rng.random() < 0.4:
                lines.append("TICK")
        lines.append(f"{rng.choice(_DIFFERENTIAL_MEASUREMENTS)} 0")
        if rng.random() < 0.6:
            lines.append("TICK")
    lines.append(f"{rng.choice(_DIFFERENTIAL_GATES)} 0")
    return "\n".join(lines)


def _postselected_stim_state(text: str, outcomes: list[bool]) -> NDArray[np.complex128]:
    circuit = stim.Circuit(text)
    simulator = stim.TableauSimulator()
    simulator.set_num_qubits(circuit.num_qubits)
    record_index = 0
    for instruction in circuit:
        name = instruction.name
        if name in _POSTSELECT_AXES:
            postselect = getattr(simulator, f"postselect_{_POSTSELECT_AXES[name]}")
            for target in instruction.targets_copy():
                postselect(target.qubit_value, desired_value=bool(outcomes[record_index]))
                record_index += 1
                if name in _RESET_AFTER_MEASURE:
                    simulator.do(stim.Circuit(f"{_RESET_AFTER_MEASURE[name]} {target.qubit_value}"))
        elif name in {"CX", "CZ"} and any(t.is_measurement_record_target for t in instruction.targets_copy()):
            targets = instruction.targets_copy()
            for control, target in zip(targets[::2], targets[1::2], strict=True):
                if control.is_measurement_record_target:
                    if outcomes[record_index + control.value]:
                        apply_pauli = simulator.x if name == "CX" else simulator.z
                        apply_pauli(target.qubit_value)
                else:
                    simulator.do(stim.Circuit(f"{name} {control.qubit_value} {target.qubit_value}"))
        elif name != "TICK":
            simulator.do(stim.Circuit(str(instruction)))
    assert record_index == len(outcomes)
    simulator.set_num_qubits(circuit.num_qubits)
    return np.asarray(simulator.state_vector(endian="big"), dtype=np.complex128)


def test_stim_text_to_pattern_matches_stim_for_random_reuse_circuits() -> None:
    """Differential test against stim, postselected on the sampled outcomes.

    Random single-wire circuits mix Clifford gates and measurements inside
    shared TICK blocks and keep using the qubit after measurements. The final
    pattern state must match stim's state for the same measurement record.
    """
    rng = np.random.default_rng(20260724)
    for _ in range(25):
        text = "RX 0\nTICK\n" + _random_wire_circuit(rng)
        total_records = stim.Circuit(text).num_measurements
        markers = "\n".join(f"DETECTOR rec[{index - total_records}]" for index in range(total_records))
        for sim_seed in range(2):
            result = stim_text_to_pattern(text + "\n" + markers)
            simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
            simulator.simulate(rng=np.random.default_rng(sim_seed))

            record_nodes = [next(iter(group)) for group in result.pattern.frame.parity_check_group]
            outcomes = [simulator.results[node] for node in record_nodes]
            reference = _postselected_stim_state(text, outcomes)
            overlap = abs(np.vdot(reference, simulator.state.state().flatten()))
            assert np.isclose(overlap, 1.0, atol=1e-8), text


def test_stim_text_to_pattern_feedback_resets_reused_wire_deterministically() -> None:
    """``M 0`` then ``CX rec[-1] 0`` leaves the reused wire in |0> for every outcome."""
    for seed in range(8):
        result = stim_text_to_pattern("M 0\nTICK\nCX rec[-1] 0")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        expected = np.asarray([1.0, 0.0], dtype=np.complex128)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def test_stim_text_to_pattern_defuses_feedback_fused_with_unitary_gates() -> None:
    """Adjacent ``CZ rec[-1] 0`` and ``CZ 0 1`` arrive stim-fused as one instruction."""
    for seed in range(8):
        result = stim_text_to_pattern("RX 0 1\nM 0\nTICK\nCZ rec[-1] 0\nCZ 0 1")
        simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
        simulator.simulate(rng=np.random.default_rng(seed))

        outcome = int(next(iter(simulator.results.values())))
        reused_wire = np.zeros(2, dtype=np.complex128)
        reused_wire[outcome] = 1.0
        partner_wire = np.asarray([1.0, (-1.0) ** outcome], dtype=np.complex128) / np.sqrt(2)
        expected = np.kron(partner_wire, reused_wire)
        assert np.isclose(abs(np.vdot(expected, simulator.state.state())), 1.0, atol=1e-9)


def _random_two_qubit_circuit(rng: np.random.Generator) -> str:
    lines: list[str] = []
    for _ in range(int(rng.integers(3, 7))):
        roll = rng.random()
        if roll < 0.4:
            lines.append(f"{rng.choice(_DIFFERENTIAL_GATES)} {int(rng.integers(2))}")
        elif roll < 0.6:
            lines.append("CZ 0 1")
        elif roll < 0.85:
            lines.append(f"{rng.choice(_DIFFERENTIAL_MEASUREMENTS)} {int(rng.integers(2))}")
            if rng.random() < 0.4:
                lines.append(f"C{rng.choice(['X', 'Z'])} rec[-1] {int(rng.integers(2))}")
        else:
            lines.append("TICK")
    lines.extend(f"{rng.choice(_DIFFERENTIAL_GATES)} {qubit}" for qubit in range(2))
    return "\n".join(lines)


def test_stim_text_to_pattern_matches_stim_for_random_two_qubit_reuse_circuits() -> None:
    """Differential test with entanglement, reuse, and record-controlled feedback.

    Random two-qubit circuits mix CZ, Clifford gates, single-qubit
    measurements with reuse, and ``rec``-controlled feedback. The final
    pattern state must match stim's state postselected on the same
    measurement record. Trials where trailing Cliffords cancel to the
    identity terminate a wire instead of reusing it; those are skipped, and
    the counter asserts the skips stay rare.
    """
    rng = np.random.default_rng(20260725)
    compared = 0
    for _ in range(20):
        text = "RX 0\nRX 1\nTICK\n" + _random_two_qubit_circuit(rng)
        total_records = stim.Circuit(text).num_measurements
        markers = "\n".join(f"DETECTOR rec[{index - total_records}]" for index in range(total_records))
        for sim_seed in range(2):
            result = stim_text_to_pattern(text + "\n" + markers)
            internal_order = sorted(set(result.pattern.output_node_indices.values()))
            stim_order = [result.qubit_to_stim[qubit] for qubit in internal_order]
            if sorted(stim_order) != [0, 1]:
                break
            simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)
            simulator.simulate(rng=np.random.default_rng(sim_seed))

            record_nodes = [next(iter(group)) for group in result.pattern.frame.parity_check_group]
            outcomes = [simulator.results[node] for node in record_nodes]
            reference = _postselected_stim_state(text, outcomes)
            reference = np.transpose(reference.reshape(2, 2), axes=stim_order).flatten()
            overlap = abs(np.vdot(reference, simulator.state.state().flatten()))
            assert np.isclose(overlap, 1.0, atol=1e-8), text
            compared += 1
    assert compared >= 30


def test_stim_text_to_pattern_allows_disjoint_qubit_after_single_measurement() -> None:
    result = stim_text_to_pattern("M 0\nTICK\nH 1")
    measured_nodes = {command.node for command in result.pattern.commands if isinstance(command, M)}
    simulator = PatternSimulator(result.pattern, SimulatorBackend.StateVector)

    simulator.simulate(rng=np.random.default_rng(3))

    assert result.stim_to_qubit == {0: 0, 1: 1}
    assert set(result.pattern.output_node_indices.values()) == {0, 1}
    assert any(result.pattern.output_node_indices[node] == 0 for node in measured_nodes)
    assert set(simulator.output_results) == {0}
    assert np.isclose(abs(np.vdot(np.asarray([1.0, 1.0]) / np.sqrt(2), simulator.state.state())), 1.0, atol=1e-9)


@pytest.mark.parametrize(
    ("instruction", "expected_axis", "compiled_instruction"),
    [
        ("MX !0", Axis.X, "MX !0"),
        ("MY !0", Axis.Y, "MY !0"),
        ("M !0", Axis.Z, "MZ !0"),
    ],
)
def test_stim_text_to_pattern_preserves_inverted_single_measurement(
    instruction: str,
    expected_axis: Axis,
    compiled_instruction: str,
) -> None:
    result = stim_text_to_pattern(instruction)
    measurements = [command for command in result.pattern.commands if isinstance(command, M)]

    assert result.mpp_extractions == ()
    assert len(measurements) == 1
    assert isinstance(measurements[0].meas_basis, AxisMeasBasis)
    assert measurements[0].meas_basis.axis == expected_axis
    assert measurements[0].meas_basis.sign == Sign.MINUS
    assert compiled_instruction in stim_compile(result.pattern, emit_qubit_coords=False).splitlines()


@pytest.mark.parametrize(
    ("instruction", "name"),
    [
        ("MXX !0 1", "MXX"),
        ("MYY 0 !1", "MYY"),
        ("MZZ !0 1", "MZZ"),
    ],
)
def test_stim_text_to_pattern_rejects_inverted_pair_measurement_result(
    instruction: str,
    name: str,
) -> None:
    with pytest.raises(ValueError, match=rf"Signed {name} products are not supported"):
        stim_text_to_pattern(instruction)


def test_stim_text_to_pattern_rejects_true_mpad_record() -> None:
    with pytest.raises(ValueError, match="MPAD 1 records are not supported"):
        stim_text_to_pattern("MPP X0\nMPAD 1")


def test_stim_text_to_pattern_rejects_record_before_beginning_of_time() -> None:
    with pytest.raises(ValueError, match="before the beginning of time"):
        stim_text_to_pattern("DETECTOR rec[-1]")


def test_stim_text_to_pattern_preserves_detector_tags() -> None:
    result = stim_text_to_pattern(
        """
        RX 0 1 2
        TICK
        MPP X0*X1 X1*X2
        DETECTOR[type=flag] rec[-2]
        DETECTOR rec[-1]
        """
    )

    frame = result.pattern.frame
    assert len(frame.parity_check_group) == 2
    assert frame.parity_check_tags == ["type=flag", ""]
    assert result.mpp_extractions[0].detector_tags == ("type=flag", "")


def test_stim_text_to_pattern_preserves_direct_measurement_detector_tags() -> None:
    result = stim_text_to_pattern(
        """
        RX 0 1
        TICK
        MX 0 1
        DETECTOR[type=flag] rec[-2]
        DETECTOR[custom tag] rec[-1] rec[-2]
        """
    )

    frame = result.pattern.frame
    assert frame.parity_check_tags == ["type=flag", "custom tag"]


def test_stim_import_export_round_trip_preserves_detector_tags() -> None:
    result = stim_text_to_pattern(
        """
        RX 0 1 2
        TICK
        MPP X0*X1 X1*X2
        DETECTOR[type=flag] rec[-2]
        DETECTOR rec[-1]
        """
    )

    compiled = stim.Circuit(stim_compile(result.pattern))

    detector_tags = [instruction.tag for instruction in compiled if instruction.name == "DETECTOR"]
    assert detector_tags == ["type=flag", ""]


@pytest.mark.parametrize(
    ("instruction", "reset_name"),
    [("R[init] 0", "R"), ("RX[init] 0", "RX"), ("RY[init] 0", "RY")],
)
def test_stim_text_to_pattern_preserves_initial_reset_tag(instruction: str, reset_name: str) -> None:
    result = stim_text_to_pattern(instruction)
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 0)

    assert result.pattern.input_initializations[input_node].tag == "init"
    assert f"{reset_name}[init] {input_node}" in stim_compile(result.pattern, emit_qubit_coords=False).splitlines()


def test_stim_text_to_pattern_last_leading_reset_tag_wins() -> None:
    result = stim_text_to_pattern("R[first] 0\nRY[second] 0")
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 0)

    assert result.pattern.input_initializations[input_node].tag == "second"


def test_stim_text_to_pattern_untagged_last_leading_reset_clears_tag() -> None:
    result = stim_text_to_pattern("R[first] 0\nRY 0")
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 0)

    assert not result.pattern.input_initializations[input_node].tag


def test_stim_text_to_pattern_keeps_reset_tag_through_clifford_folding() -> None:
    result = stim_text_to_pattern("R[init] 0\nH 0")
    input_node = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 0)

    assert result.pattern.input_initializations[input_node].axis == Axis.X
    assert result.pattern.input_initializations[input_node].tag == "init"


def test_stim_text_to_pattern_fresh_wire_keeps_mid_circuit_reset_tag() -> None:
    result = stim_text_to_pattern("M 0\nR[again] 0\nTICK\nM 0\nDETECTOR rec[-1]")
    fresh_input = next(node for node, q_index in result.pattern.input_node_indices.items() if q_index == 1)

    assert result.pattern.input_initializations[fresh_input].tag == "again"
    compiled = stim.Circuit(stim_compile(result.pattern, emit_qubit_coords=False))
    tagged_resets = [instruction.tag for instruction in compiled if instruction.name == "R" and instruction.tag]
    assert tagged_resets == ["again"]


def test_stim_text_to_pattern_measure_reset_tag_marks_continuation() -> None:
    result = stim_text_to_pattern("MR[mr] 0\nTICK\nH 0")
    graph = result.pattern.frame.graphstate
    continuation_node = next(node for node, qubit in graph.input_node_indices.items() if qubit == 1)

    assert graph.input_initializations[continuation_node].tag == "mr"


def test_stim_text_to_pattern_plain_measurement_reuse_leaves_continuation_untagged() -> None:
    result = stim_text_to_pattern("M[m] 0\nTICK\nH 0")
    graph = result.pattern.frame.graphstate
    continuation_node = next(node for node, qubit in graph.input_node_indices.items() if qubit == 1)

    assert not graph.input_initializations[continuation_node].tag


def test_stim_import_export_round_trip_preserves_reset_tags() -> None:
    result = stim_text_to_pattern(
        """
        R[data] 0
        RX[ancilla] 1
        TICK
        CZ 0 1
        TICK
        MX 0 1
        DETECTOR rec[-1] rec[-2]
        """
    )

    compiled = stim.Circuit(stim_compile(result.pattern))

    reset_tags = {instruction.name: instruction.tag for instruction in compiled if instruction.tag}
    assert reset_tags == {"R": "data", "RX": "ancilla"}


def test_stim_text_to_pattern_schedule_config_solves_with_cpsat() -> None:
    text = """
        RX 0
        R 1
        TICK
        CZ 0 1
        TICK
        M 1
        DETECTOR rec[-1]
        TICK
        MX 0
        """
    default = stim_text_to_pattern(text)
    solved = stim_text_to_pattern(
        text,
        schedule_config=ScheduleConfig(Strategy.MINIMIZE_TIME, use_greedy=False),
    )

    is_runnable(solved.pattern)
    default_edges = {frozenset(command.nodes) for command in default.pattern.commands if isinstance(command, E)}
    solved_edges = {frozenset(command.nodes) for command in solved.pattern.commands if isinstance(command, E)}
    assert solved_edges == default_edges
    compiled = stim.Circuit(stim_compile(solved.pattern))
    assert not compiled.compile_detector_sampler().sample(shots=32).any()


def test_stim_text_to_pattern_schedule_config_infeasible_raises() -> None:
    with pytest.raises(ValueError, match="schedule_config"):
        stim_text_to_pattern(
            "RX 0\nR 1\nTICK\nCZ 0 1\nTICK\nM 1\nTICK\nMX 0",
            schedule_config=ScheduleConfig(Strategy.MINIMIZE_TIME, max_qubit_count=1, use_greedy=False),
        )


def test_mpp_block_commutation_check_only_compares_overlapping_products(monkeypatch: pytest.MonkeyPatch) -> None:
    """Products on disjoint qubits trivially commute and are not compared pairwise."""
    calls: list[tuple[object, object]] = []

    def counting(left: object, right: object) -> bool:
        calls.append((left, right))
        return True

    monkeypatch.setattr(importer, "pauli_products_commute", counting)
    supports = tuple(((qubit, "Z"),) for qubit in range(200))
    importer._validate_commuting_mpp_supports(supports)

    assert calls == []


def test_mpp_block_commutation_check_rejects_anticommuting_overlap() -> None:
    supports = (((0, "X"), (1, "X")), ((5, "Z"),), ((1, "Z"), (2, "Z")))
    with pytest.raises(ValueError, match="products 0 and 2 anticommute"):
        importer._validate_commuting_mpp_supports(supports)


def test_mpp_block_commutation_check_rejects_first_anticommuting_pair_early(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid block is rejected at its first anticommuting pair instead of after scanning every pair."""
    calls = 0

    def counting(left: PauliSupport, right: PauliSupport) -> bool:
        nonlocal calls
        calls += 1
        return pauli_products_commute(left, right)

    monkeypatch.setattr(importer, "pauli_products_commute", counting)
    supports = tuple(((0, "X" if index % 2 else "Z"),) for index in range(200))
    with pytest.raises(ValueError, match="products 0 and 1 anticommute"):
        importer._validate_commuting_mpp_supports(supports)

    assert calls == 1


def test_mpp_block_extraction_receives_only_detectors_touching_its_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each MPP block is matched against the detectors referencing its records, not the whole detector list."""
    seen: list[int] = []

    def recording(  # ruff:ignore[too-many-arguments]
        supports: Sequence[PauliSupport],
        record_indices: Sequence[int],
        *,
        coordinate_by_stim_id: Mapping[int, tuple[float, ...]],
        detector_record_indices: Sequence[frozenset[int]],
        logical_observable_record_indices: Mapping[int, frozenset[int]],
        detector_tags: Sequence[str] | None = None,
    ) -> StimMppExtraction:
        seen.append(len(detector_record_indices))
        return stim_mpp_extraction_from_records(
            supports,
            record_indices,
            coordinate_by_stim_id=coordinate_by_stim_id,
            detector_record_indices=detector_record_indices,
            logical_observable_record_indices=logical_observable_record_indices,
            detector_tags=detector_tags,
        )

    monkeypatch.setattr(importer, "stim_mpp_extraction_from_records", recording)
    circuit = stim.Circuit(
        """
        MPP X0*X1
        TICK
        MPP Z0*Z1
        TICK
        MPP X0*X1
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1] rec[-3]
        """
    )

    result = stim_circuit_to_pattern(circuit)

    assert seen == [2, 1, 1]
    assert [extraction.detector_record_indices for extraction in result.mpp_extractions] == [
        (frozenset({0}), frozenset({0, 2})),
        (frozenset({1}),),
        (frozenset({0, 2}),),
    ]
    assert [extraction.detector_rows for extraction in result.mpp_extractions] == [
        (frozenset({0}), frozenset({0})),
        (frozenset({0}),),
        (frozenset({0}),),
    ]
    assert len(result.pattern.frame.parity_check_group) == 3


def test_mpp_flow_chains_each_data_qubit_through_its_layers() -> None:
    """The MPP data flow links consecutive layer nodes of every data qubit, in qubit then layer order."""
    code = StabilizerCode(csr_array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1]], shape=(2, 6)))
    result = build_graph_state(code, y_foliation=YFoliation.TYPE_I, data_as_io=True)

    xflow = importer._mpp_flow(result)

    expected: dict[int, set[int]] = {}
    for qubit in sorted({key[0] for key in result.data_nodes}):
        chain = [node for (data_qubit, _layer), node in sorted(result.data_nodes.items()) if data_qubit == qubit]
        for current, following in pairwise(chain):
            if current in result.graph.meas_bases:
                expected[current] = {following}
    assert xflow == expected
    assert list(xflow) == list(expected)
    assert xflow


def test_import_exposes_source_record_nodes_without_zero_padding() -> None:
    circuit = stim.Circuit("RX 0\nTICK\nMPP X0\nTICK\nM 1\nMPAD 0\nDETECTOR rec[-3] rec[-2] rec[-1]")
    imported = stim_circuit_to_pattern(circuit)

    assert set(imported.record_to_node) == {0, 1}
    assert set(imported.record_to_node.values()) <= imported.pattern.frame.graphstate.meas_bases.keys()
    assert imported.pattern.frame.parity_check_group == [{imported.record_to_node[0], imported.record_to_node[1]}]


def test_stim_ir_builds_without_constructing_a_scheduler() -> None:
    source = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    with patch.object(Scheduler, "__init__", side_effect=AssertionError("IR import must not construct a Scheduler")):
        ir = stim_circuit_to_ir(source)

    assert len(ir.record_to_node) == source.num_measurements
    assert len(ir.feedforward.parity_check_group) == source.num_detectors
    assert len(ir.feedforward.logical_observables) == source.num_observables


@pytest.mark.parametrize("backpropagate", [False, True])
def test_stim_ir_manual_schedule_preserves_check_and_logical_parities(backpropagate: bool) -> None:
    text = _two_round_mpp_circuit(("Z0*Z1",)).replace("DETECTOR", "DETECTOR[type=flag]")
    ir = stim_text_to_ir(text + "\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-2]")
    feedforward = ir.feedforward.backpropagate(ir.graph) if backpropagate else ir.feedforward
    if backpropagate:
        assert feedforward.xflow != ir.feedforward.xflow
    ir = replace(ir, feedforward=feedforward)
    scheduler = ir.make_scheduler()
    assert scheduler.graph is ir.graph
    # Prepare everything first, entangle serially, then measure in dependency order.
    edge_times = {edge: time for time, edge in enumerate(ir.graph.edges, start=1)}
    order = TopologicalSorter(inverse_dag_from_dag(scheduler.dag)).static_order()
    measure_times = {
        node: time for time, node in enumerate(order, start=len(edge_times) + 1) if node in scheduler.measure_time
    }
    scheduler.manual_schedule(dict.fromkeys(scheduler.prepare_time, 0), measure_times, edge_times)
    result = ir.to_pattern(scheduler)

    is_runnable(result.pattern)
    assert result.pattern.frame.graphstate is ir.graph
    assert result.record_to_node == ir.record_to_node
    assert result.mpp_extractions is ir.mpp_extractions
    assert result.pattern.frame.xflow == feedforward.xflow
    assert result.pattern.frame.parity_check_group == feedforward.parity_check_group
    assert result.pattern.frame.logical_observables == feedforward.logical_observables
    assert result.pattern.frame.parity_check_tags == ["type=flag"]
    compiled = stim.Circuit(stim_compile(result.pattern, backpropagate=False))
    assert compiled.detector_error_model().num_errors == 0
    assert compiled.num_detectors == 1
    assert compiled.num_observables == 1
    samples = compiled.compile_detector_sampler(seed=7).sample(shots=64, append_observables=True)
    assert not samples.any()


@pytest.mark.parametrize("schedule_config", [None, ScheduleConfig(Strategy.MINIMIZE_SPACE)])
@pytest.mark.parametrize(
    "text",
    [
        "QUBIT_COORDS(1, 2) 0\nH 0\nTICK\nM 0\nR 0\nTICK\nMX 0",
        _two_round_mpp_circuit(("Z0*Z1",)) + "\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-2]",
    ],
)
def test_stim_pattern_wrapper_matches_explicit_ir_schedule(text: str, schedule_config: ScheduleConfig | None) -> None:
    ir = stim_circuit_to_ir(stim.Circuit(text))
    scheduler = ir.make_scheduler()
    assert scheduler.solve_schedule(schedule_config)
    explicit = ir.to_pattern(scheduler)
    wrapped = stim_text_to_pattern(text, schedule_config=schedule_config)

    assert ptn_dumps(explicit.pattern) == ptn_dumps(wrapped.pattern)
    assert explicit.stim_to_qubit == wrapped.stim_to_qubit
    assert explicit.qubit_to_stim == wrapped.qubit_to_stim
    assert explicit.wire_to_stim == wrapped.wire_to_stim
    assert explicit.stim_to_final_qubit == wrapped.stim_to_final_qubit
    assert explicit.record_to_node == wrapped.record_to_node


def test_stim_ir_text_and_file_entry_points(tmp_path: Path) -> None:
    text = "RX 2\nTICK\nMPP X2\nMPAD 0\nDETECTOR rec[-1] rec[-2]"
    path = tmp_path / "circuit.stim"
    path.write_text(text, encoding="utf-8")
    from_file = stim_file_to_ir(path)
    from_text = stim_text_to_ir(text)

    assert from_file.graph.nodes == from_text.graph.nodes
    assert from_file.graph.edges == from_text.graph.edges
    assert from_file.feedforward.xflow == from_text.feedforward.xflow
    assert from_file.feedforward.parity_check_group == [{from_file.record_to_node[0]}]
    assert from_file.record_to_node == from_text.record_to_node
    assert set(from_file.record_to_node) == {0}


def test_stim_ir_lowering_validates_the_supplied_schedule() -> None:
    ir = stim_text_to_ir("H 0\nTICK\nH 0\nM 0")
    scheduler = ir.make_scheduler()
    scheduler.manual_schedule(
        dict.fromkeys(scheduler.prepare_time, 0),
        dict.fromkeys(scheduler.measure_time, 2),
        dict.fromkeys(scheduler.entangle_time, 1),
    )
    with pytest.raises(ValueError, match="DAG violation"):
        ir.to_pattern(scheduler)


def test_stim_ir_rejects_a_scheduler_for_a_different_graph() -> None:
    ir = stim_text_to_ir("RX 0 1 2\nTICK\nCZ 0 1\nTICK\nMX 0 1 2")
    other = stim_text_to_ir("RX 0 1 2\nTICK\nCZ 1 2\nTICK\nMX 0 1 2")
    assert ir.graph.nodes == other.graph.nodes
    assert ir.graph.edges != other.graph.edges
    scheduler = other.make_scheduler()
    assert scheduler.solve_schedule()

    with pytest.raises(ValueError, match="scheduler must belong to this IR's graph"):
        ir.to_pattern(scheduler)


@pytest.mark.parametrize("y_foliation", list(YFoliation))
@pytest.mark.parametrize("num_y", range(4))
@pytest.mark.parametrize("inverted", [False, True])
def test_mpp_cat_ancilla_preserves_hermitian_product_sign(y_foliation: YFoliation, num_y: int, inverted: bool) -> None:
    source = stim.Circuit("RX 0\nR 1")
    if num_y:
        source.append("RY", list(range(2, num_y + 2)))
    product = ("!" if inverted else "") + "X0*Z1" + "".join(f"*Y{q}" for q in range(2, num_y + 2))
    source += stim.Circuit(f"MPP {product}\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")

    result = stim_circuit_to_pattern(source, y_foliation=y_foliation, mpp_ancilla="cat")
    compiled = stim.Circuit(stim_compile(result.pattern))

    # The source detector keeps its index; a product with three or more legs adds one flag check.
    tags = result.pattern.frame.parity_check_tags
    assert tags[0] != CAT_FLAG_TAG
    assert tags[1:] == [CAT_FLAG_TAG] * (num_y > 0)
    assert compiled.detector_error_model().num_errors == 0
    expected_detectors, expected_observables = source.reference_detector_and_observable_signs()
    actual_detectors, actual_observables = compiled.reference_detector_and_observable_signs()
    assert np.array_equal(actual_detectors[:1], expected_detectors)
    assert not actual_detectors[1:].any()
    assert np.array_equal(actual_observables, expected_observables)


@pytest.mark.parametrize("y_foliation", [YFoliation.TYPE_I, YFoliation.TYPE_II])
@pytest.mark.parametrize(
    "products",
    [
        pytest.param(("Z0*Z1*Z2*Z3", "X0*X1*X2*X3"), id="css-pair"),
        pytest.param(("Y0*Z1*X2", "Y0*X1*Z2"), id="yy-overlap-with-mixed-pair"),
        pytest.param(("Y0*Y1*Y2*Y3", "Y2*Y3"), id="two-yy-overlaps"),
        pytest.param(("Z0*X1*Z2", "X0*Z1*Z2*Z3"), id="twisted-ancilla-pair"),
        pytest.param(("!Y0*Y1*Z2", "Y1*Y2*X0"), id="signed-yy-overlap"),
        # Each product lists its X factor before a Z factor on the qubit where the other has its X factor.
        pytest.param(("X0*Z1*Z2", "X1*Z0*Z3"), id="x-before-z-in-both-products"),
        pytest.param(("X0*Z1*X2*Z3", "Z0*X1*Z2*X3"), id="alternating-products"),
        pytest.param(("Y1*X4*Z0*Z2", "Z0*Z3*X2*Z1"), id="y-factor-before-z"),
    ],
)
def test_mpp_cat_ancilla_rounds_stay_deterministic(products: tuple[str, ...], y_foliation: YFoliation) -> None:
    text = _two_round_mpp_circuit(products)
    result = stim_text_to_pattern(text, y_foliation=y_foliation, mpp_ancilla="cat")
    compiled = stim.Circuit(stim_compile(result.pattern))

    assert compiled.num_detectors > stim.Circuit(text).num_detectors
    assert compiled.detector_error_model().num_errors == 0
    assert not np.asarray(compiled.compile_detector_sampler(seed=11).sample(64)).any()


def test_mpp_cat_ancilla_splits_product_into_ring_with_flag() -> None:
    single = stim_text_to_pattern("MPP Z0*Z1*Z2*Z3")
    cat = stim_text_to_pattern("MPP Z0*Z1*Z2*Z3", mpp_ancilla="cat")
    single_graph = single.pattern.frame.graphstate
    cat_graph = cat.pattern.frame.graphstate

    # Three more cat nodes and four connectors; four legs and eight ring edges replace four legs.
    assert len(cat_graph.nodes) == len(single_graph.nodes) + 7
    assert len(cat_graph.edges) == len(single_graph.edges) + 8
    assert len(single_graph.neighbors(single.record_to_node[0])) == 4
    assert len(cat_graph.neighbors(cat.record_to_node[0])) == 3
    assert cat.pattern.frame.parity_check_tags == [CAT_FLAG_TAG]
    assert single.pattern.frame.parity_check_tags == []

    # Two legs cannot spread a single ancilla fault, so the ancilla is kept.
    pair = stim_text_to_pattern("MPP Z0*Z1", mpp_ancilla="cat")
    assert len(pair.pattern.frame.graphstate.nodes) == len(
        stim_text_to_pattern("MPP Z0*Z1").pattern.frame.graphstate.nodes
    )
    assert pair.pattern.frame.parity_check_tags == []


def _unflagged_single_fault_signatures(mpp_ancilla: Literal["single", "cat"]) -> set[frozenset[int]]:
    """Detector sets of single faults after measuring ZZZZ on four |+> qubits.

    Detectors 0, 1, 2 compare the final X readouts of neighboring qubits, so
    they identify the Z error left on the data up to the measured product.
    """
    text = (
        "RX 0 1 2 3\nTICK\nMPP Z0*Z1*Z2*Z3\nTICK\nMX 0 1 2 3\n"
        "DETECTOR rec[-4] rec[-3]\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]"
    )
    pattern = stim_text_to_pattern(text, mpp_ancilla=mpp_ancilla).pattern
    noise = [DepolarizingNoiseModel(p1=1e-3, p2=1e-3), MeasurementFlipNoiseModel(p=1e-3)]
    compiled = stim.Circuit(stim_compile(pattern, noise_models=noise))
    flags = {index for index, tag in enumerate(pattern.frame.parity_check_tags) if tag == CAT_FLAG_TAG}
    signatures: set[frozenset[int]] = set()
    for instruction in compiled.detector_error_model().flattened():
        if instruction.type != "error":
            continue
        detectors = frozenset(target.val for target in instruction.targets_copy() if target.is_relative_detector_id())
        if not detectors & flags:
            signatures.add(detectors)
    return signatures


def test_mpp_cat_ancilla_confines_single_faults_to_one_data_wire() -> None:
    # Z on one qubit flips the comparisons next to it; these sets are the weight-two errors.
    two_wire_errors = {frozenset({1}), frozenset({0, 2}), frozenset({0, 1, 2})}

    assert _unflagged_single_fault_signatures("single") & two_wire_errors
    assert not _unflagged_single_fault_signatures("cat") & two_wire_errors


def test_stim_import_rejects_unknown_mpp_ancilla() -> None:
    with pytest.raises(ValueError, match="Unknown MPP ancilla kind"):
        stim_text_to_pattern("MPP Z0*Z1*Z2", mpp_ancilla="flag")  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_mpp_ancilla_tag_selects_the_ancilla_of_one_instruction() -> None:
    text = "MPP[ancilla=cat] Z0*Z1*Z2*Z3\nTICK\nMPP Z0*Z1*Z2*Z3\nTICK\nMPP[ancilla=single] X0*X1*X2*X3"

    def record_degrees(ir: importer.StimImportIR) -> list[int]:
        return [len(ir.graph.neighbors(ir.record_to_node[record])) for record in range(3)]

    # A ring leaves the record node one leg and two connectors; a single ancilla keeps four legs.
    by_default_single = stim_text_to_ir(text)
    assert record_degrees(by_default_single) == [3, 4, 4]
    assert by_default_single.feedforward.parity_check_tags == [CAT_FLAG_TAG]
    by_default_cat = stim_text_to_ir(text, mpp_ancilla="cat")
    assert record_degrees(by_default_cat) == [3, 3, 4]
    assert by_default_cat.feedforward.parity_check_tags == [CAT_FLAG_TAG] * 2


def test_mpp_ancilla_tag_applies_per_instruction_inside_one_block() -> None:
    ir = stim_text_to_ir("MPP[ancilla=cat] Z0*Z1*Z2 Z3*Z4*Z5\nMPP Z6*Z7*Z8\nMPP[unrelated] Z9*Z10*Z11")

    assert [len(ir.graph.neighbors(ir.record_to_node[record])) for record in range(4)] == [3, 3, 3, 3]
    assert [len({ancilla for ancilla, _ in ir.mpp_legs[record]}) for record in range(4)] == [3, 3, 1, 1]
    assert ir.feedforward.parity_check_tags == [CAT_FLAG_TAG] * 2


@pytest.mark.parametrize("tag", ["ancilla=flag", "ancilla=q7", "ancilla=cat,round=2", "ancilla=", "ancilla=Cat"])
@pytest.mark.parametrize("mpp_ancilla", ["single", "cat"])
def test_mpp_tag_naming_no_ancilla_kind_warns_and_keeps_the_import_option(
    tag: str, mpp_ancilla: Literal["single", "cat"]
) -> None:
    with pytest.warns(UserWarning, match="names no ancilla kind"):
        ir = stim_text_to_ir(f"MPP[{tag}] Z0*Z1*Z2", mpp_ancilla=mpp_ancilla)

    assert set(ir.mpp_cat_rings) == ({0} if mpp_ancilla == "cat" else set())


def test_pair_measurement_tag_naming_no_ancilla_kind_is_imported() -> None:
    with pytest.warns(UserWarning, match="names no ancilla kind"):
        ir = stim_text_to_ir("MXX[ancilla=q7] 0 1")

    assert set(ir.record_to_node) == {0}


def test_mpp_tag_without_the_ancilla_prefix_is_ignored_silently() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ir = stim_text_to_ir("MPP[round=2] Z0*Z1*Z2\nMPP[my_ancilla=cat] Z3*Z4*Z5", mpp_ancilla="cat")

    assert set(ir.mpp_cat_rings) == {0, 1}


def test_mpp_ancilla_tag_on_every_instruction_matches_the_import_option() -> None:
    products = "Z2*Z0*Z1*Z3 X0*X1*X2*X3"
    tagged = stim_text_to_ir(f"MPP[ancilla=cat] {products}")
    option = stim_text_to_ir(f"MPP {products}", mpp_ancilla="cat")

    assert tagged.graph.nodes == option.graph.nodes
    assert tagged.graph.edges == option.graph.edges
    assert {node: (basis.plane, basis.angle) for node, basis in tagged.graph.meas_bases.items()} == {
        node: (basis.plane, basis.angle) for node, basis in option.graph.meas_bases.items()
    }
    assert tagged.mpp_legs == option.mpp_legs
    assert tagged.feedforward.xflow == option.feedforward.xflow
    assert tagged.feedforward.parity_check_group == option.feedforward.parity_check_group
    assert tagged.feedforward.parity_check_tags == option.feedforward.parity_check_tags == [CAT_FLAG_TAG] * 2


def _leg_qubits(ir: importer.StimImportIR, record: int) -> list[int]:
    """Stim qubit of each leg's data node, read from ``QUBIT_COORDS(q, 0) q``."""
    return [round(ir.graph.coordinates[data][0]) for _, data in ir.mpp_legs[record]]


_LINE_COORDS = "\n".join(f"QUBIT_COORDS({qubit}, 0) {qubit}" for qubit in range(4)) + "\n"


def test_mpp_legs_follow_the_target_order() -> None:
    ir = stim_text_to_ir(_LINE_COORDS + "MPP Z2*Z0*Z3*Z1 X1*X3\nMXX 3 0")

    assert _leg_qubits(ir, 0) == [2, 0, 3, 1]
    assert _leg_qubits(ir, 1) == [1, 3]
    assert _leg_qubits(ir, 2) == [3, 0]
    for record in range(3):
        ancilla = ir.record_to_node[record]
        assert [node for node, _ in ir.mpp_legs[record]] == [ancilla] * len(ir.mpp_legs[record])
        assert {data for _, data in ir.mpp_legs[record]} <= ir.graph.neighbors(ancilla)


def test_mpp_legs_of_a_y_factor_are_its_z_leg_then_its_x_leg() -> None:
    type_i = stim_text_to_ir(_LINE_COORDS + "MPP Z2*Y1*X0")
    assert _leg_qubits(type_i, 0) == [2, 1, 1, 0]
    z_leg, x_leg = (data for _, data in type_i.mpp_legs[0][1:3])
    assert type_i.graph.coordinates[z_leg][2] < type_i.graph.coordinates[x_leg][2]

    type_ii = stim_text_to_ir(_LINE_COORDS + "MPP Z2*Y1*X0", y_foliation=YFoliation.TYPE_II)
    assert _leg_qubits(type_ii, 0) == [2, 1, 0]


def test_mpp_cat_ring_follows_the_target_order() -> None:
    ir = stim_text_to_ir(_LINE_COORDS + "MPP[ancilla=cat] Z2*Z0*Z3*Z1")
    graph = ir.graph
    cat_nodes = [node for node, _ in ir.mpp_legs[0]]

    assert _leg_qubits(ir, 0) == [2, 0, 3, 1]
    assert len(set(cat_nodes)) == 4
    assert cat_nodes[-1] == ir.record_to_node[0]
    for cat_node, data in ir.mpp_legs[0]:
        assert data in graph.neighbors(cat_node)
    # Cat nodes of neighboring targets share a connector; the others share nothing.
    for position, cat_node in enumerate(cat_nodes):
        assert len(graph.neighbors(cat_node) & graph.neighbors(cat_nodes[(position + 1) % 4])) == 1
        assert not graph.neighbors(cat_node) & graph.neighbors(cat_nodes[(position + 2) % 4])


def test_mpp_legs_stay_valid_across_composed_blocks() -> None:
    ir = stim_text_to_ir(_LINE_COORDS + "R 0 1 2 3\nTICK\nMPP Z0*Z1*Z2\nTICK\nH 0\nTICK\nMPP[ancilla=cat] Z3*Z2*Z1")

    assert _leg_qubits(ir, 0) == [0, 1, 2]
    assert _leg_qubits(ir, 1) == [3, 2, 1]
    edges = {frozenset(edge) for edge in ir.graph.edges}
    assert all(frozenset(leg) in edges for legs in ir.mpp_legs.values() for leg in legs)
    assert ir.mpp_legs[1][-1][0] == ir.record_to_node[1]


def test_mpp_cat_rings_list_the_cat_nodes_and_connectors_in_ring_order() -> None:
    ir = stim_text_to_ir(_LINE_COORDS + "MPP[ancilla=cat] Z2*Z0*Z3*Z1")
    graph = ir.graph
    ring = ir.mpp_cat_rings[0]

    assert ring.cat_nodes == tuple(node for node, _ in ir.mpp_legs[0])
    assert len(set(ring.connectors)) == 4
    for position, connector in enumerate(ring.connectors):
        assert graph.neighbors(connector) == {ring.cat_nodes[position], ring.cat_nodes[(position + 1) % 4]}
    # The closing connector is the flag check of the product.
    assert ring.flag_node == ring.connectors[-1]
    assert ir.feedforward.parity_check_group == [{ring.flag_node}]
    assert ir.feedforward.parity_check_tags == [CAT_FLAG_TAG]
    # The ring edges go around the ring from the first cat node and are the edges of the connectors.
    first, second = ring.cat_nodes[:2]
    assert ring.edges[:3] == ((first, ring.connectors[0]), (ring.connectors[0], second), (second, ring.connectors[1]))
    assert ring.edges[-1] == (ring.flag_node, first)
    assert len(ring.edges) == 8
    assert {frozenset(edge) for edge in ring.edges} == {
        frozenset(edge) for edge in graph.edges if set(edge) & set(ring.connectors)
    }


def test_mpp_cat_rings_have_no_entry_for_a_single_ancilla() -> None:
    ir = stim_text_to_ir("MPP[ancilla=cat] Z0*Z1*Z2 Z3*Z4\nMPP Z6*Z7*Z8")

    assert set(ir.mpp_legs) == {0, 1, 2}
    assert set(ir.mpp_cat_rings) == {0}
    assert stim_text_to_ir("MPP Z0*Z1*Z2").mpp_cat_rings == {}


# Qubits 0 to 3 go around a square.
_SQUARE_COORDS = "QUBIT_COORDS(0, 2) 0\nQUBIT_COORDS(2, 2) 1\nQUBIT_COORDS(2, 0) 2\nQUBIT_COORDS(0, 0) 3\n"


def test_cat_nodes_lie_halfway_between_the_single_ancilla_and_their_data_nodes() -> None:
    single = stim_text_to_ir(_SQUARE_COORDS + "MPP Z0*Z1*Z2*Z3")
    center = np.array(single.graph.coordinates[single.record_to_node[0]])
    ir = stim_text_to_ir(_SQUARE_COORDS + "MPP[ancilla=cat] Z0*Z1*Z2*Z3")
    coordinates = ir.graph.coordinates

    assert len(ir.mpp_legs[0]) == 4
    for cat_node, data in ir.mpp_legs[0]:
        assert np.allclose(coordinates[cat_node], (center + coordinates[data]) / 2)


def test_cat_connectors_lie_a_third_of_the_way_to_the_next_cat_node() -> None:
    ir = stim_text_to_ir(_SQUARE_COORDS + "MPP[ancilla=cat] Z0*Z1*Z2*Z3")
    coordinates = {node: np.array(coordinate) for node, coordinate in ir.graph.coordinates.items()}
    ring = ir.mpp_cat_rings[0]

    for position, connector in enumerate(ring.connectors):
        cat_node, next_cat_node = ring.cat_nodes[position], ring.cat_nodes[(position + 1) % 4]
        expected = coordinates[cat_node] + (coordinates[next_cat_node] - coordinates[cat_node]) / 3
        assert np.allclose(coordinates[connector], expected)


def _is_on_segment(point: NDArray[np.float64], start: NDArray[np.float64], end: NDArray[np.float64]) -> bool:
    offset, span = point - start, end - start
    along = float(offset @ span) / float(span @ span)
    return 0.0 <= along <= 1.0 and np.allclose(offset, along * span)


# The targets go around the square, or cross it between the second and third target.
@pytest.mark.parametrize("targets", ["Z0*Z1*Z2*Z3", "Z0*Z1*Z3*Z2"])
def test_no_cat_ring_node_is_drawn_on_an_edge_that_does_not_end_at_it(targets: str) -> None:
    ir = stim_text_to_ir(_SQUARE_COORDS + f"MPP[ancilla=cat] {targets}")
    coordinates = {node: np.array(coordinate) for node, coordinate in ir.graph.coordinates.items()}
    ring = ir.mpp_cat_rings[0]
    ring_nodes = (*ring.cat_nodes, *ring.connectors)

    assert len({tuple(coordinates[node]) for node in ring_nodes}) == len(ring_nodes)
    for edge in (*ring.edges, *ir.mpp_legs[0]):
        start, end = (coordinates[node] for node in edge)
        for node in set(ring_nodes) - set(edge):
            assert not _is_on_segment(coordinates[node], start, end), (node, edge)


def test_mpp_cat_rings_pair_each_flag_check_with_its_product_across_blocks() -> None:
    text = "R 0 1 2 3\nTICK\nMPP[ancilla=cat] Z0*Z1*Z2*Z3\nTICK\nMPP Z0*Z1\nTICK\nMPP[ancilla=cat] Z3*Z2*Z1"
    ir = stim_text_to_ir(text)
    feedforward = ir.feedforward

    assert set(ir.mpp_cat_rings) == {0, 2}
    flag_checks = [
        group
        for group, tag in zip(feedforward.parity_check_group, feedforward.parity_check_tags, strict=True)
        if tag == CAT_FLAG_TAG
    ]
    assert flag_checks == [{ir.mpp_cat_rings[0].flag_node}, {ir.mpp_cat_rings[2].flag_node}]
    edges = {frozenset(edge) for edge in ir.graph.edges}
    for record, ring in ir.mpp_cat_rings.items():
        assert ring.cat_nodes[-1] == ir.record_to_node[record]
        assert ring.cat_nodes == tuple(node for node, _ in ir.mpp_legs[record])
        assert all(frozenset(edge) in edges for edge in ring.edges)


def test_pattern_result_carries_the_legs_and_rings_of_the_ir() -> None:
    text = "RX 0 1 2 3\nTICK\nMPP Z2*Z0*Z3*Z1 X3*X1*X0*X2\nTICK\nMX 0 1 2 3"
    ir = stim_text_to_ir(text, mpp_ancilla="cat")
    result = stim_text_to_pattern(text, mpp_ancilla="cat")

    assert set(ir.mpp_cat_rings) == {0, 1}
    assert result.mpp_legs == ir.mpp_legs
    assert result.mpp_cat_rings == ir.mpp_cat_rings


def _entangle_slices(pattern: Pattern) -> dict[frozenset[int], int]:
    slices: dict[frozenset[int], int] = {}
    time = 0
    for command in pattern.commands:
        if isinstance(command, TICK):
            time += 1
        elif isinstance(command, E):
            slices[frozenset(command.nodes)] = time
    return slices


def test_mpp_path_assigns_factor_positions_to_an_open_chain_of_ancillas() -> None:
    text = _LINE_COORDS + "MPP[gq1.path|9=3,0|6=2|7=1] Z2*Z0*Z3*Z1"
    ir = stim_text_to_ir(text, mpp_ancilla="cat")
    path = ir.mpp_ancilla_paths[0]
    a, b, c = path.ancilla_nodes
    left, right = path.connectors
    assert path.labels == (9, 6, 7)
    assert path.leg_indices == ((3, 0), (2,), (1,))
    assert c == ir.record_to_node[0]
    assert _leg_qubits(ir, 0) == [2, 0, 3, 1]
    assert [node for node, _ in ir.mpp_legs[0]] == [a, c, b, a]
    assert ir.graph.neighbors(left) == {a, b}
    assert ir.graph.neighbors(right) == {b, c}
    assert all(starmap(ir.graph.has_edge, ir.mpp_legs[0]))
    assert ir.mpp_cat_rings == {}
    assert ir.feedforward.parity_check_group == []
    for node in (a, left, b, right):
        basis = ir.graph.meas_bases[node]
        assert isinstance(basis, AxisMeasBasis)
        assert (basis.axis, basis.sign) == (Axis.X, Sign.PLUS)


def test_mpp_path_separates_ancillas_even_when_their_data_groups_have_the_same_center() -> None:
    ir = stim_text_to_ir(_LINE_COORDS + "MPP[gq1.path|6=0,3|7=1,2] Z0*Z1*Z2*Z3")
    path = ir.mpp_ancilla_paths[0]
    a, b = path.ancilla_nodes
    (connector,) = path.connectors
    coords = ir.graph.coordinates
    assert coords[a][0] < coords[connector][0] < coords[b][0]


@pytest.mark.parametrize(
    "tag",
    [
        "gq1.path",
        "gq1.path|",
        "gq1.path|1=",
        "gq1.path|a=0,1",
        "gq1.path|0=0|0=1",
        "gq1.path|0=-1,0",
        "gq1.path|2=0",
        "gq1.path|2=0|3=0",
        "gq1.path|2=0,2",
    ],
)
def test_mpp_path_requires_unique_labels_and_exact_factor_coverage(tag: str) -> None:
    with pytest.raises(ValueError, match="MPP path"):
        stim_text_to_ir(f"MPP[{tag}] X0*X1")


def test_mpp_path_checks_every_product_in_the_instruction() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        stim_text_to_ir("MPP[gq1.path|6=0|7=1] X0*X1 X1*X2*X3")


def test_order_mpp_legs_only_orders_legs_on_the_same_ancilla() -> None:
    ir = stim_text_to_ir(
        "MPP[gq1.path|6=2,0|7=3,1] Z0*Z1*Z2*Z3\nMPP[ancilla=single] X2*X0*X1*X3\nMPP[ancilla=cat] Z2*Z0*Z1*Z3"
    )
    assert ir.make_scheduler().entangle_dag == {}
    scheduler = ir.make_scheduler(order_mpp_legs=True)
    expected = ir.make_scheduler()
    legs = ir.mpp_legs[0]
    expected.order_entanglement([[legs[2], legs[0]], [legs[3], legs[1]], ir.mpp_legs[1]])
    assert scheduler.entangle_dag == expected.entangle_dag
    assert scheduler.solve_schedule()


@pytest.mark.parametrize("config", [None, ScheduleConfig(Strategy.MINIMIZE_TIME, use_greedy=False)])
def test_mpp_path_orders_each_ancilla_through_pattern_import(tmp_path: Path, config: ScheduleConfig | None) -> None:
    text = "MPP[gq1.path|6=4,0,2|7=3,1] Z4*Z2*Z0*Z1*Z3"
    path = tmp_path / "path.stim"
    path.write_text(text, encoding="utf-8")
    result = stim_file_to_pattern(path, order_mpp_legs=True, schedule_config=config)
    assert result.mpp_ancilla_paths == stim_text_to_ir(text).mpp_ancilla_paths
    slices = _entangle_slices(result.pattern)
    times = [slices[frozenset(edge)] for edge in result.mpp_legs[0]]
    assert times[4] < times[0] < times[2]
    assert times[3] < times[1]


@pytest.mark.parametrize("foliation", list(YFoliation))
def test_mpp_path_preserves_signed_y_and_keeps_both_type_i_legs_together(foliation: YFoliation) -> None:
    text = "RX 0\nRY 1\nR 2\nMPP[gq1.path|6=2,1|7=0] !X0*Y1*Z2\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    result = stim_text_to_pattern(text, y_foliation=foliation, order_mpp_legs=True)
    expected = (3, 1, 2) if foliation is YFoliation.TYPE_I else (2, 1)
    assert result.mpp_ancilla_paths[0].leg_indices == (expected, (0,))
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert compiled.detector_error_model().num_errors == 0
    detectors, observables = compiled.reference_detector_and_observable_signs()
    assert detectors.tolist() == observables.tolist() == [True]


@pytest.mark.parametrize("products", [("Z0*Z1*Z2*Z3", "X0*X1*X2*X3"), ("X0*Z1*Z2*Z3", "X1*Z0*Z2*Z3")])
def test_mpp_paths_are_local_to_each_product_across_optimized_rounds(products: tuple[str, ...]) -> None:
    text = _two_round_mpp_circuit(products).replace("MPP ", "MPP[gq1.path|6=0,2|7=1,3] ")
    result = stim_text_to_pattern(text, order_mpp_legs=True, optimize_wire_teleportations=True)
    assert set(result.mpp_ancilla_paths) == {0, 1, 2, 3}
    nodes: set[int] = set()
    graph = result.pattern.frame.graphstate
    for record, path in result.mpp_ancilla_paths.items():
        a, b = path.ancilla_nodes
        (connector,) = path.connectors
        assert b == result.record_to_node[record]
        assert graph.neighbors(connector) == {a, b}
        assert all(starmap(graph.has_edge, result.mpp_legs[record]))
        nodes.update((a, b, connector))
    assert len(nodes) == 12
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert compiled.num_detectors == 2
    assert compiled.detector_error_model().num_errors == 0
    assert not compiled.reference_detector_and_observable_signs()[0].any()


@pytest.mark.parametrize("y_foliation", [YFoliation.TYPE_I, YFoliation.TYPE_II])
@pytest.mark.parametrize(
    "products",
    [
        pytest.param(("Z2*Z0*Z3*Z1", "X3*X2*X1*X0"), id="css-pair"),
        pytest.param(("Y0*Z1*X2", "Y0*X1*Z2"), id="yy-overlap-with-mixed-pair"),
        pytest.param(("Z0*X1*Z2", "X0*Z1*Z2*Z3"), id="twisted-ancilla-pair"),
        pytest.param(("!Y0*Y1*Z2", "Y1*Y2*X0"), id="signed-yy-overlap"),
    ],
)
def test_mpp_legs_ordered_as_chains_are_entangled_in_target_order(
    products: tuple[str, ...], y_foliation: YFoliation
) -> None:
    text = _two_round_mpp_circuit(products)
    ir = stim_text_to_ir(text, y_foliation=y_foliation)
    scheduler = ir.make_scheduler()
    scheduler.order_entanglement(ir.mpp_legs.values())
    assert scheduler.solve_schedule()
    pattern = ir.to_pattern(scheduler).pattern

    slices = _entangle_slices(pattern)
    assert len(ir.mpp_legs) == 2 * len(products)
    for legs in ir.mpp_legs.values():
        times = [slices[frozenset(leg)] for leg in legs]
        assert times == sorted(set(times))
    compiled = stim.Circuit(stim_compile(pattern))
    assert compiled.num_detectors == stim.Circuit(text).num_detectors
    assert not np.asarray(compiled.compile_detector_sampler(seed=5).sample(64)).any()


@pytest.mark.parametrize(
    ("product", "hook"),
    [("Z0*Z1*Z2*Z3", {1}), ("Z0*Z2*Z1*Z3", {0, 1, 2}), ("Z0*Z3*Z1*Z2", {0, 2}), ("Z3*Z2*Z0*Z1", {1})],
)
def test_ordered_single_ancilla_hook_error_is_the_last_two_targets(product: str, hook: set[int]) -> None:
    # Detectors 0, 1, 2 compare the X readouts of qubits (0, 1), (1, 2), (2, 3).
    text = (
        f"RX 0 1 2 3\nTICK\nMPP {product}\nTICK\nMX 0 1 2 3\n"
        "DETECTOR rec[-4] rec[-3]\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]"
    )
    ir = stim_text_to_ir(text)
    scheduler = ir.make_scheduler()
    scheduler.order_entanglement(ir.mpp_legs.values())
    assert scheduler.solve_schedule()
    noise = [DepolarizingNoiseModel(p1=1e-3, p2=1e-3), MeasurementFlipNoiseModel(p=1e-3)]
    compiled = stim.Circuit(stim_compile(ir.to_pattern(scheduler).pattern, noise_models=noise))
    signatures = {
        frozenset(target.val for target in instruction.targets_copy() if target.is_relative_detector_id())
        for instruction in compiled.detector_error_model().flattened()
        if instruction.type == "error"
    }

    # The Z errors on two wires, up to the measured product: Z0Z1, Z0Z3, Z0Z2.
    two_wire_errors = {frozenset({1}), frozenset({0, 2}), frozenset({0, 1, 2})}
    assert signatures & two_wire_errors == {frozenset(hook)}


def test_a_leg_order_other_than_the_target_order_is_a_chain_of_the_same_legs() -> None:
    ir = stim_text_to_ir("RX 0 1 2 3\nTICK\nMPP Z0*Z1*Z2*Z3\nTICK\nMX 0 1 2 3")
    legs = ir.mpp_legs[0]
    chain = [legs[index] for index in (3, 1, 0, 2)]
    scheduler = ir.make_scheduler()
    scheduler.order_entanglement([chain])
    assert scheduler.solve_schedule()

    slices = _entangle_slices(ir.to_pattern(scheduler).pattern)
    times = [slices[frozenset(leg)] for leg in chain]
    assert times == sorted(set(times))


def test_target_order_prepares_an_earlier_target_before_a_later_target_is_measured() -> None:
    ir = stim_text_to_ir("MPP X0*Z1")
    (ancilla, first), (_, second) = ir.mpp_legs[0]
    scheduler = ir.make_scheduler()
    order = [node for node in TopologicalSorter(inverse_dag_from_dag(scheduler.dag)).static_order() if node != second]
    measure_time = {node: time for time, node in enumerate([second, *order], start=1) if node in scheduler.measure_time}
    # A schedule by hand: the second target's data node is measured before the first target's data node exists.
    prepare_time = dict.fromkeys(scheduler.prepare_time, 0) | {first: measure_time[second]}
    assert measure_time[ancilla] > measure_time[second]
    scheduler.manual_schedule(prepare_time, measure_time)
    ir.to_pattern(scheduler)

    # With the target order that schedule has no slice for the second leg, and its times are not moved.
    scheduler.order_entanglement(ir.mpp_legs.values())
    scheduler.manual_schedule(prepare_time, measure_time, {})
    with pytest.raises(ValueError, match="is not before node"):
        ir.to_pattern(scheduler)

    # A solve chooses the preparation and measurement times together with the order.
    for config in (
        None,
        ScheduleConfig(Strategy.MINIMIZE_SPACE),
        ScheduleConfig(Strategy.MINIMIZE_TIME, use_greedy=False),
    ):
        assert scheduler.solve_schedule(config)
        slices = _entangle_slices(ir.to_pattern(scheduler).pattern)
        assert slices[frozenset((ancilla, first))] < slices[frozenset((ancilla, second))]
        prepared, measured = scheduler.prepare_time[first], scheduler.measure_time[second]
        assert prepared is not None
        assert measured is not None
        assert prepared < measured


def _ring_first_schedule(ir: importer.StimImportIR, record: int) -> Scheduler:
    """Prepare every node first, entangle the ring of one product before its legs, then measure."""
    scheduler = ir.make_scheduler()
    ring_edges = list(ir.mpp_cat_rings[record].edges)
    legs = list(ir.mpp_legs[record])
    placed = {frozenset(edge) for edge in (*ring_edges, *legs)}
    others = [edge for edge in sorted(ir.graph.edges) if frozenset(edge) not in placed]
    entangle_time = {edge: time for time, edge in enumerate((*others, *ring_edges, *legs), start=1)}
    order = TopologicalSorter(inverse_dag_from_dag(scheduler.dag)).static_order()
    measure_time = {
        node: time for time, node in enumerate(order, start=len(entangle_time) + 1) if node in scheduler.measure_time
    }
    scheduler.manual_schedule(dict.fromkeys(scheduler.prepare_time, 0), measure_time, entangle_time)
    return scheduler


def test_a_hand_set_cat_schedule_is_checked_against_the_entanglement_order() -> None:
    ir = stim_text_to_ir("RX 0 1 2 3\nTICK\nMPP[ancilla=cat] Z0*Z1*Z2*Z3\nMPP X0*X1*X2*X3\nTICK\nMX 0 1 2 3")
    assert set(ir.mpp_cat_rings) == {0}
    scheduler = _ring_first_schedule(ir, 0)
    ring_edges, cat_legs, single_legs = ir.mpp_cat_rings[0].edges, ir.mpp_legs[0], ir.mpp_legs[1]

    def order_of(edges: Sequence[tuple[int, int]]) -> list[int]:
        slices = _entangle_slices(ir.to_pattern(scheduler).pattern)
        return [slices[frozenset(edge)] for edge in edges]

    # The hand-set schedule follows this order, so it is lowered as it is.
    scheduler.order_entanglement([[*ring_edges, *cat_legs]])
    hand_set = order_of((*ring_edges, *cat_legs))
    assert hand_set == sorted(set(hand_set))

    # The opposite of the order in which it entangles the legs of the single ancilla is not followed.
    single_times = order_of(single_legs)
    opposite = [leg for _, leg in sorted(zip(single_times, single_legs, strict=True), reverse=True)]
    scheduler.order_entanglement([opposite])
    with pytest.raises(ValueError, match="Entanglement order violation"):
        ir.to_pattern(scheduler)

    # A solve follows both orders.
    assert scheduler.solve_schedule()
    for chain in ((*ring_edges, *cat_legs), opposite):
        solved = order_of(chain)
        assert solved == sorted(set(solved))


@pytest.mark.parametrize("legs_first", [False, True])
def test_cat_ring_edges_and_legs_are_ordered_per_cat_node(legs_first: bool) -> None:
    text = "RX 0 1 2 3\nTICK\nMPP Z0*Z1*Z2*Z3\nTICK\nMX 0 1 2 3\nDETECTOR rec[-4] rec[-3] rec[-2] rec[-1]"
    ir = stim_text_to_ir(text, mpp_ancilla="cat")
    ring = ir.mpp_cat_rings[0]
    chains = []
    for position, leg in enumerate(ir.mpp_legs[0]):
        cat_node = ring.cat_nodes[position]
        ring_edges = [(ring.connectors[position - 1], cat_node), (cat_node, ring.connectors[position])]
        chains.append([leg, *ring_edges] if legs_first else [*ring_edges, leg])
    scheduler = ir.make_scheduler()
    scheduler.order_entanglement(chains)
    assert scheduler.solve_schedule()
    pattern = ir.to_pattern(scheduler).pattern

    slices = _entangle_slices(pattern)
    for chain in chains:
        times = [slices[frozenset(edge)] for edge in chain]
        assert times == sorted(set(times))
    compiled = stim.Circuit(stim_compile(pattern))
    assert compiled.num_detectors == 2
    assert not np.asarray(compiled.compile_detector_sampler(seed=5).sample(64)).any()


@pytest.mark.parametrize("kind", ["single", "cat"])
def test_solving_again_after_a_hand_set_schedule_rebuilds_all_times(kind: Literal["single", "cat"]) -> None:
    ir = stim_text_to_ir("MPP Z0*Z1*Z2*Z3", mpp_ancilla=kind)
    scheduler = ir.make_scheduler()
    assert scheduler.solve_schedule()
    original = scheduler.timeline
    # One CZ per time slice, set by hand.
    entangle_time = {edge: time for time, edge in enumerate(sorted(ir.graph.edges), start=1)}
    order = TopologicalSorter(inverse_dag_from_dag(scheduler.dag)).static_order()
    measure_time = {
        node: time for time, node in enumerate(order, start=len(entangle_time) + 1) if node in scheduler.measure_time
    }
    scheduler.manual_schedule(dict.fromkeys(scheduler.prepare_time, 0), measure_time, entangle_time)
    assert scheduler.timeline != original

    assert scheduler.solve_schedule()
    assert scheduler.timeline == original
    scheduler.validate_schedule()
    ir.to_pattern(scheduler)


@pytest.mark.parametrize("kind", ["single", "cat"])
def test_every_solve_of_an_ordered_import_follows_the_leg_order(kind: Literal["single", "cat"]) -> None:
    ir = stim_text_to_ir("MPP Z0*Z1*Z2*Z3", mpp_ancilla=kind)
    scheduler = ir.make_scheduler()
    assert scheduler.solve_schedule()
    unordered = scheduler.num_slices()
    scheduler.order_entanglement(ir.mpp_legs.values())

    for _ in range(2):
        assert scheduler.solve_schedule()
        slices = _entangle_slices(ir.to_pattern(scheduler).pattern)
        times = [slices[frozenset(leg)] for leg in ir.mpp_legs[0]]
        assert times == sorted(set(times))
    # The legs of a single ancilla shared one time slice; those of a ring are on separate cat nodes.
    assert scheduler.num_slices() - unordered == (3 if kind == "single" else 0)


def test_cat_ring_feedforward_orders_only_the_measurements_it_corrects() -> None:
    ir = stim_text_to_ir("MPP Z0*Z1*Z2*Z3", mpp_ancilla="cat")
    ring = ir.mpp_cat_rings[0]
    legs = [data for _, data in ir.mpp_legs[0]]
    record_node = ir.record_to_node[0]
    dag = ir.make_scheduler().dag

    # The wire flow a_i -> c_i -> a_{i+1} without its X corrections on X-measured nodes: a cat outcome
    # flips the next cat node, a connector outcome the next connector and the data node of the next leg.
    # No cat node is ordered against a connector or a data node.
    for position, cat_node in enumerate(ring.cat_nodes[:-1]):
        assert dag[cat_node] == {ring.cat_nodes[position + 1]}
        assert dag[ring.connectors[position]] == {ring.connectors[position + 1], legs[position + 1]}
    assert ring.cat_nodes[-1] == record_node
    assert not dag[record_node]
    assert not dag[ring.flag_node]


def test_cat_ring_measurements_are_ordered_until_the_feedforward_is_backpropagated() -> None:
    text = "RX 0 1 2 3\nTICK\nMPP Z0*Z1*Z2*Z3\nTICK\nMX 0 1 2 3\nDETECTOR rec[-4] rec[-3] rec[-2] rec[-1]"
    ir = stim_text_to_ir(text, mpp_ancilla="cat")
    ring = ir.mpp_cat_rings[0]
    scheduler = ir.make_scheduler()
    assert scheduler.solve_schedule()

    def measured(node: int) -> int:
        time = scheduler.measure_time[node]
        assert time is not None
        return time

    # The cat nodes are measured in ring order and so are the connectors: w time slices each, where the
    # wire flow with its X corrections on X-measured nodes interleaved both chains into 2w - 1 slices.
    for ring_nodes in (ring.cat_nodes, ring.connectors):
        times = [measured(node) for node in ring_nodes]
        assert times == sorted(set(times))
    assert measured(ring.cat_nodes[-1]) - measured(ring.cat_nodes[0]) == 3

    backpropagated = replace(ir, feedforward=ir.feedforward.backpropagate(ir.graph))
    scheduler = backpropagated.make_scheduler()
    assert scheduler.solve_schedule()
    assert not any(scheduler.dag.values())
    assert set(scheduler.entangle_time.values()) == {0}
    # Chains order the edges that the schedule left in one time slice.
    scheduler.order_entanglement([ring.edges, backpropagated.mpp_legs[0]])
    assert scheduler.solve_schedule()
    result = backpropagated.to_pattern(scheduler)
    slices = _entangle_slices(result.pattern)
    for chain in (ring.edges, backpropagated.mpp_legs[0]):
        chain_times = [slices[frozenset(edge)] for edge in chain]
        assert chain_times == sorted(set(chain_times))
    compiled = stim.Circuit(stim_compile(result.pattern, backpropagate=False))
    assert not np.asarray(compiled.compile_detector_sampler(seed=5).sample(64)).any()


def test_cancel_hadamard_pairs_keeps_input_and_moves_quantum_output() -> None:
    graph = GraphState()
    # Neither node indices nor insertion order specify the wire direction.
    for node in (4, 1, 8, 3, 9):
        graph.add_node(node, coordinate=(0, 0, node))
    init = Initialization(axis=Axis.Y, tag="input")
    graph.register_input(9, 2, init=init)
    graph.register_output(1, 2)
    flow = {8: {3}, 4: {1}, 9: {8}, 3: {4}}
    for source, targets in flow.items():
        graph.add_edge(source, next(iter(targets)))
        graph.assign_meas_basis(source, PlannerMeasBasis(Plane.XY, 0))
    graph.assign_meas_basis(8, PlannerMeasBasis(Plane.XZ, math.pi / 2))
    graph.assign_meas_basis(3, PlannerMeasBasis(Plane.XY, math.tau))

    wire_flow = Feedforward(flow)
    assert importer._cancel_hadamard_pairs(graph, wire_flow, protected_nodes=set()) == {3: 9, 1: 9}
    graph.check_canonical_form()
    assert graph.nodes == {9}
    assert graph.coordinates == {9: (0, 0, 9)}
    assert graph.input_initializations == {9: init}
    assert graph.output_node_indices == graph.input_node_indices == {9: 2}
    assert graph.output_q_index_to_node == {2: 9}
    assert not graph.meas_bases
    assert not wire_flow.xflow
    assert importer._cancel_hadamard_pairs(graph, wire_flow, protected_nodes=set()) == {}


def test_cancel_hadamard_pairs_transfers_later_basis_and_interactions() -> None:
    later = PlannerMeasBasis(Plane.XY, math.pi / 4)
    graph, _ = GraphState.from_graph(
        range(6),
        [(0, 1), (1, 2), (2, 3), (0, 4), (2, 5)],
        inputs=[0, 4, 5],
        outputs=[3, 4, 5],
        meas_bases={0: AxisMeasBasis(Axis.X, Sign.PLUS), 1: PlannerMeasBasis(Plane.XY, 0), 2: later},
    )
    flow = {0: {1}, 1: {2}, 2: {3}}

    wire_flow = Feedforward(flow)
    assert importer._cancel_hadamard_pairs(graph, wire_flow, protected_nodes=set()) == {2: 0}
    assert graph.edges == {(0, 3), (0, 4), (0, 5)}
    assert graph.meas_bases == {0: later}
    assert wire_flow.xflow == {0: {3}}


@pytest.mark.parametrize(
    "barrier",
    ["negative", "rotation", "wrong_axis", "interaction", "shared_cz", "triangle", "protected", "extra_correction"],
)
def test_cancel_hadamard_pairs_skips_non_identity_or_referenced_steps(barrier: str) -> None:
    graph, _ = GraphState.from_graph(
        range(4),
        [(0, 1), (1, 2)],
        inputs=[0, 3],
        outputs=[2],
        meas_bases=dict.fromkeys([0, 1, 3], AxisMeasBasis(Axis.X, Sign.PLUS)),
    )
    flow = {0: {1}, 1: {2}}
    if barrier == "negative":
        graph.assign_meas_basis(1, AxisMeasBasis(Axis.X, Sign.MINUS))
    elif barrier == "rotation":
        graph.assign_meas_basis(0, PlannerMeasBasis(Plane.XY, 1e-12))
    elif barrier == "wrong_axis":
        graph.assign_meas_basis(0, AxisMeasBasis(Axis.Z, Sign.PLUS))
    elif barrier == "triangle":
        graph.add_edge(0, 2)
    elif barrier == "interaction":
        graph.add_edge(1, 3)
    elif barrier == "shared_cz":
        graph.add_edge(0, 3)
        graph.add_edge(2, 3)
    elif barrier == "extra_correction":
        flow[3] = {2}
    protected = {2} if barrier == "protected" else set()
    original_edges = graph.edges
    wire_flow = Feedforward(flow)

    assert importer._cancel_hadamard_pairs(graph, wire_flow, protected_nodes=protected) == {}
    assert graph.edges == original_edges
    assert wire_flow.xflow == flow


@pytest.mark.parametrize(
    ("wire_flow", "message"),
    [
        (Feedforward({0: {1}, 1: {2}, 3: {4}}), "outside the graph"),
        (Feedforward({0: {1}, 1: {2}}, zflow={0: {2}}), "unannotated"),
        (Feedforward({0: {1}, 1: {2}}, cflow={0: {2: clifford_algebra.S}}), "unannotated"),
        (Feedforward({0: {1}, 1: {2}}, parity_check_group=[{1}]), "unannotated"),
        (Feedforward({0: {1}, 1: {2}}, logical_observables={0: {1}}), "unannotated"),
    ],
)
def test_cancel_hadamard_pairs_validates_flow_before_mutating(wire_flow: Feedforward, message: str) -> None:
    graph, _ = GraphState.from_graph(
        range(3),
        [(0, 1), (1, 2)],
        inputs=[0],
        outputs=[2],
        meas_bases=dict.fromkeys([0, 1], AxisMeasBasis(Axis.X, Sign.PLUS)),
    )
    flow = {source: set(targets) for source, targets in wire_flow.xflow.items()}
    with pytest.raises(ValueError, match=message):
        importer._cancel_hadamard_pairs(graph, wire_flow, protected_nodes=set())
    assert graph.nodes == {0, 1, 2}
    assert wire_flow.xflow == flow


def test_optimize_wire_teleportations_shortens_transversal_cnot_between_mpps() -> None:
    # Two Bell checks per patch. The first control ZZ and target XX are
    # random, so the cross-patch detector parities exercise both CNOTs.
    text = """
        RX 0 1
        R 2 3
        TICK
        MPP X0*X1 Z0*Z1 X2*X3 Z2*Z3
        TICK
        CX 0 2 1 3
        TICK
        MPP X0*X1 Z0*Z1 X2*X3 Z2*Z3
        DETECTOR[type=flag] rec[-4] rec[-8] rec[-6]
        DETECTOR rec[-3] rec[-7]
        DETECTOR rec[-2] rec[-6]
        DETECTOR rec[-1] rec[-7] rec[-5]
        TICK
        M !0 1 2 3
        OBSERVABLE_INCLUDE(0) rec[-4] rec[-3] rec[-7]
    """
    original = stim_text_to_ir(text)
    ir = stim_text_to_ir(text, optimize_wire_teleportations=True)
    assert (original.graph.number_of_nodes(), original.graph.number_of_edges()) == (32, 38)
    assert (ir.graph.number_of_nodes(), ir.graph.number_of_edges()) == (28, 34)
    assert len(ir.mpp_extractions) == 2
    assert ir.mpp_legs == original.mpp_legs
    assert ir.record_to_node == original.record_to_node
    for i in range(2):
        c0, t0 = (ir.mpp_legs[row][i][1] for row in (0, 2))
        c3, t3 = (ir.mpp_legs[row][i][1] for row in (5, 7))
        assert ir.feedforward.xflow[c0] == {c3}
        assert ir.feedforward.xflow[t0] == {t3}
        assert ir.graph.has_edge(t0, c3)
        assert ir.feedforward.zflow is not None
        assert t0 in ir.feedforward.zflow[c0]

    scheduler = ir.make_scheduler()
    scheduler.order_entanglement(ir.mpp_legs.values())
    assert scheduler.solve_schedule()
    compiled = stim.Circuit(stim_compile(ir.to_pattern(scheduler).pattern))
    assert compiled.detector_error_model().num_errors == 0
    assert compiled.num_detectors == 4
    assert compiled.num_observables == 1
    assert "DETECTOR[type=flag]" in str(compiled)
    detectors, observable = compiled.reference_detector_and_observable_signs()
    assert not detectors.any()
    assert observable.tolist() == [True]


def test_optimized_import_remaps_mpp_legs_and_terminal_record(tmp_path: Path) -> None:
    text = "MPP Z0\nTICK\nMPP Z0\nTICK\nM 0\nDETECTOR rec[-2] rec[-1]"
    path = tmp_path / "wire.stim"
    path.write_text(text, encoding="utf-8")
    ir = stim_file_to_ir(path, optimize_wire_teleportations=True)
    data = ir.graph.input_q_index_to_node[0]
    assert ir.graph.output_q_index_to_node[0] == ir.record_to_node[2] == data
    assert ir.mpp_legs == {i: ((ir.record_to_node[i], data),) for i in (0, 1)}
    assert ir.graph.neighbors(data) == {ir.record_to_node[0], ir.record_to_node[1]}
    result = stim_file_to_pattern(path, optimize_wire_teleportations=True)
    assert result.mpp_legs == ir.mpp_legs
    assert result.record_to_node == ir.record_to_node
    assert stim.Circuit(stim_compile(result.pattern)).detector_error_model().num_errors == 0


def test_wire_optimization_respects_record_control_between_hadamards() -> None:
    text = "RX 0 1\nTICK\nM 1\nTICK\nH 0\nTICK\nCX rec[-1] 0\nTICK\nH 0\nTICK\nMX 0\nDETECTOR rec[-1] rec[-2]"
    result = stim_text_to_pattern(text, optimize_wire_teleportations=True)
    assert result.pattern.frame.graphstate.number_of_edges() == 2
    assert stim.Circuit(stim_compile(result.pattern)).detector_error_model().num_errors == 0


def test_wire_optimization_preserves_z_correction_on_reused_wire() -> None:
    text = "MX 0\nTICK\nH 0\nTICK\nH 0\nTICK\nMX 0\nDETECTOR rec[-1] rec[-2]"
    ir = stim_text_to_ir(text, optimize_wire_teleportations=True)
    source = ir.record_to_node[0]
    continuation = ir.graph.input_q_index_to_node[ir.stim_to_final_qubit[0]]
    assert ir.feedforward.zflow is not None
    assert ir.feedforward.zflow[source] == {continuation}
    assert ir.graph.number_of_edges() == 2
    result = stim_text_to_pattern(text, optimize_wire_teleportations=True)
    assert stim.Circuit(stim_compile(result.pattern)).detector_error_model().num_errors == 0


def test_wire_optimization_keeps_cat_ring_and_flag() -> None:
    text = "MPP[ancilla=cat] Z0*Z1*Z2\nTICK\nH 3\nTICK\nH 3"
    original = stim_text_to_ir(text)
    ir = stim_text_to_ir(text, optimize_wire_teleportations=True)
    assert ir.graph.number_of_nodes() == original.graph.number_of_nodes() - 2
    assert ir.mpp_cat_rings == original.mpp_cat_rings
    assert ir.mpp_legs == original.mpp_legs
    ring = ir.mpp_cat_rings[0]
    for edge in ring.edges:
        assert ir.graph.has_edge(*edge)
    assert ir.feedforward.parity_check_group == [{ring.flag_node}]
    assert ir.feedforward.parity_check_tags == [CAT_FLAG_TAG]

"""Behavioral checks for the two Clifford+T import paths."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from graphqomb.command import TICK, E, M, N
from graphqomb.common import Axis, AxisMeasBasis, Plane, PlannerMeasBasis, Sign, determine_pauli_axis
from graphqomb.graphstate import GraphState
from graphqomb.noise_model import DepolarizingNoiseModel
from graphqomb.ptn_format import dumps as ptn_dumps
from graphqomb.qompiler import qompile
from graphqomb.scheduler import Scheduler
from graphqomb.stim_glue import (
    CAT_FLAG_TAG,
    clifft_compile,
    clifft_file_to_ir,
    clifft_file_to_pattern,
    clifft_text_to_ir,
    clifft_text_to_pattern,
    stim_compile,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal


@pytest.mark.parametrize("mode", ["measurement", "injection"])
@pytest.mark.parametrize(
    ("gates", "readout", "expected"),
    [("T 0\nT 0", "MY", False), ("T_DAG 0\nT_DAG 0", "MY", True), ("T 0\nT_DAG 0", "MX", False)],
)
def test_t_signs_and_cancellation_in_every_sampled_branch(
    mode: Literal["measurement", "injection"], gates: str, readout: str, expected: bool
) -> None:
    clifft = pytest.importorskip("clifft")
    result = clifft_text_to_pattern(f"RX 0\n{gates}\n{readout} 0\nOBSERVABLE_INCLUDE(0) rec[-1]", t_mode=mode)
    text = clifft_compile(result.pattern, preparation_gates=result.preparation_gates)
    program = clifft.compile(text, runtime_frame="auto")
    sample = clifft.sample(program, shots=512, seed=9)
    assert np.all(np.asarray(sample.observables, dtype=bool)[:, 0] == expected)
    measured = [c.node for c in result.pattern if isinstance(c, M)]
    records = np.asarray(sample.measurements, dtype=bool)
    for magic in result.preparation_gates:
        probe = next(iter(result.pattern.frame.graphstate.neighbors(magic)))
        branches = records[:, [measured.index(probe), measured.index(magic)]]
        assert {tuple(row) for row in branches} == {(False, False), (False, True), (True, False), (True, True)}


@pytest.mark.parametrize("mode", ["measurement", "injection"])
@pytest.mark.parametrize("merge_safe_ticks", [False, True])
def test_joint_records_survive_entanglement_feedback_repeats_and_resets(
    mode: Literal["measurement", "injection"], merge_safe_ticks: bool
) -> None:
    clifft = pytest.importorskip("clifft")
    text = """RX 0
R 1
T 0
CX 0 1
H 0
T_DAG 1
MX 0
CZ rec[-1] 1
TICK
REPEAT 2 {
    T 1
    H 1
}
MR 1
RX 1
T_DAG 1
MX 1
OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]
"""
    imported = clifft_text_to_pattern(text, t_mode=mode, merge_safe_ticks=merge_safe_ticks)
    reference = clifft.sample(clifft.compile(text), shots=8192, seed=1)
    output = clifft_compile(imported.pattern, preparation_gates=imported.preparation_gates)
    sample = clifft.sample(clifft.compile(output, runtime_frame="auto"), shots=8192, seed=2)
    measured = [c.node for c in imported.pattern if isinstance(c, M)]
    columns = [measured.index(imported.record_to_node[index]) for index in range(3)]
    records = np.asarray(sample.measurements, dtype=bool)[:, columns]
    expected = np.asarray(reference.measurements, dtype=bool)
    weights = 2 ** np.arange(3)
    actual_hist = np.bincount(records @ weights, minlength=8) / len(records)
    expected_hist = np.bincount(expected @ weights, minlength=8) / len(expected)
    # Independent fixed-seed samples: 0.04 is over five worst-case standard errors.
    np.testing.assert_allclose(actual_hist, expected_hist, atol=0.04, rtol=0)
    np.testing.assert_array_equal(np.asarray(sample.observables)[:, 0], np.logical_xor.reduce(records, axis=1))


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_measurement_before_t_in_same_block_keeps_its_state(mode: Literal["measurement", "injection"]) -> None:
    clifft = pytest.importorskip("clifft")
    imported = clifft_text_to_pattern("R 0\nT 0\nH 0\nM 0\nT 0\nM 0", t_mode=mode)
    output = clifft_compile(imported.pattern, preparation_gates=imported.preparation_gates)
    sample = clifft.sample(clifft.compile(output, runtime_frame="auto"), shots=256, seed=4)
    measured = [c.node for c in imported.pattern if isinstance(c, M)]
    first, second = (measured.index(imported.record_to_node[index]) for index in range(2))
    records = np.asarray(sample.measurements, dtype=bool)
    np.testing.assert_array_equal(records[:, first], records[:, second])


def test_injection_has_pauli_measurements_and_scheduled_magic_resources() -> None:
    imported = clifft_text_to_pattern("RX 0\nT 0\nH 0\nT_DAG 0\nMX 0", t_mode="injection")
    pattern = imported.pattern
    assert len(imported.preparation_gates) == 2
    assert set(imported.preparation_gates.values()) == {"T", "T_DAG"}
    assert all(determine_pauli_axis(c.meas_basis) is not None for c in pattern if isinstance(c, M))
    assert not imported.preparation_gates.keys() & pattern.input_node_indices.keys()
    prepared = {c.node for c in pattern if isinstance(c, N)}
    assert imported.preparation_gates.keys() <= prepared
    measured = [c.node for c in pattern if isinstance(c, M)]
    for magic in imported.preparation_gates:
        probe = next(iter(pattern.frame.graphstate.neighbors(magic)))
        assert measured.index(probe) < measured.index(magic)


def test_measurement_mode_preserves_t_basis_and_stim_rejects_it() -> None:
    imported = clifft_text_to_pattern("RX 0\nT 0\nT_DAG 0\nMX 0")
    angles = [
        c.meas_basis.angle for c in imported.pattern if isinstance(c, M) and determine_pauli_axis(c.meas_basis) is None
    ]
    assert angles == [-math.pi / 4, math.pi / 4]
    assert not imported.preparation_gates
    with pytest.raises(ValueError, match="Unsupported measurement basis"):
        stim_compile(imported.pattern)


@pytest.mark.parametrize("turns", [1, 3, 5, 7, -1])
def test_clifford_observable_readout_matches_its_analytic_probability(turns: int) -> None:
    clifft = pytest.importorskip("clifft")
    graph = GraphState()
    node = graph.add_node()
    graph.register_input(node, 0)
    graph.assign_meas_basis(node, PlannerMeasBasis(Plane.XY, turns * math.pi / 4))
    pattern = qompile(graph, {}, logical_observables={0: {node}})
    sample = clifft.sample(clifft.compile(clifft_compile(pattern)), shots=4096, seed=3)
    probability = np.asarray(sample.observables, dtype=bool)[:, 0].mean()
    assert abs(probability - (1 - math.cos(turns * math.pi / 4)) / 2) < 0.04


def test_scheduled_magic_rotation_precedes_preparation_noise() -> None:
    imported = clifft_text_to_pattern("RX 0\nT 0\nMX 0", t_mode="injection")
    magic = next(iter(imported.preparation_gates))
    text = clifft_compile(
        imported.pattern, preparation_gates=imported.preparation_gates, noise_models=[DepolarizingNoiseModel(0.01)]
    )
    assert f"RX {magic}\nT {magic}\nDEPOLARIZE1(0.01) {magic}\n" in text


def test_file_import_and_private_tag_rejection(tmp_path: Path) -> None:
    path = tmp_path / "circuit.stim"
    path.write_text("RX 0\nT 0\nMX 0", encoding="utf-8")
    assert len(clifft_file_to_pattern(path).record_to_node) == 1
    with pytest.raises(ValueError, match="transport tags"):
        clifft_text_to_pattern("I[graphqomb.internal.T] 0")


def test_internal_preparation_gates_reject_input_nodes() -> None:
    graph = GraphState()
    node = graph.add_node()
    graph.register_input(node, 0)
    graph.assign_meas_basis(node, AxisMeasBasis(Axis.X, Sign.PLUS))
    with pytest.raises(ValueError, match="not an internal node"):
        clifft_compile(qompile(graph, {}), preparation_gates={node: "T"})


@pytest.mark.parametrize(("gate", "feedback"), [("T", "CS"), ("T_DAG", "CS_DAG")])
def test_injection_uses_a_single_record_controlled_phase(gate: str, feedback: str) -> None:
    imported = clifft_text_to_pattern(f"RX 0\n{gate} 0\nMX 0", t_mode="injection")
    output = clifft_compile(imported.pattern, preparation_gates=imported.preparation_gates)
    lines = output.splitlines()
    index = lines.index("MX 0")
    assert lines[index - 2 : index] == [f"{feedback} rec[-2] 0", "CZ rec[-1] 0"]
    assert [line for line in lines if line.startswith(("T ", "T_DAG "))] == [f"{gate} 3"]


def test_injection_ir_scheduler_keeps_probe_before_magic() -> None:
    with patch.object(Scheduler, "__init__", side_effect=AssertionError("IR import must not construct a Scheduler")):
        ir = clifft_text_to_ir("RX 0\nT 0\nH 0\nT_DAG 0\nMX 0", t_mode="injection")
    scheduler = ir.make_scheduler()

    # The two gadgets control T on node 0 and T_DAG on node 3, respectively.
    assert ir.preparation_gates == {6: "T", 8: "T_DAG"}
    assert ir.feedforward.cflow.keys() == {7, 9}
    assert ir.measurement_order == ((7, 6), (9, 8))
    assert all(time is None for time in scheduler.measure_time.values())
    for probe, magic in ir.measurement_order:
        assert magic in scheduler.dag[probe]
    assert scheduler.solve_schedule()
    result = ir.to_pattern(scheduler)
    measured = [c.node for c in result.pattern if isinstance(c, M)]
    for probe, magic in ir.measurement_order:
        assert measured.index(probe) < measured.index(magic)


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_clifft_pattern_wrapper_matches_explicit_ir_schedule(mode: Literal["measurement", "injection"]) -> None:
    text = "RX 0\nT 0\nH 0\nT_DAG 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    ir = clifft_text_to_ir(text, t_mode=mode)
    scheduler = ir.make_scheduler()
    assert scheduler.solve_schedule()
    explicit = ir.to_pattern(scheduler)
    wrapped = clifft_text_to_pattern(text, t_mode=mode)

    assert ptn_dumps(explicit.pattern) == ptn_dumps(wrapped.pattern)
    assert explicit.record_to_node == wrapped.record_to_node
    assert explicit.preparation_gates == wrapped.preparation_gates


def test_clifft_ir_file_entry_point(tmp_path: Path) -> None:
    path = tmp_path / "circuit.stim"
    path.write_text("RX 0\nT 0\nMX 0", encoding="utf-8")
    ir = clifft_file_to_ir(path, t_mode="injection")

    assert set(ir.record_to_node) == {0}
    assert list(ir.preparation_gates.values()) == ["T"]
    assert len(ir.measurement_order) == 1


def test_injection_ir_accepts_manual_magic_before_probe() -> None:
    ir = clifft_text_to_ir("RX 0\nT 0\nMX 0", t_mode="injection")
    ff = ir.feedforward
    scheduler = Scheduler(ir.graph, ff.xflow, ff.zflow, cflow=ff.cflow)
    probe, magic = ir.measurement_order[0]
    # The commuting magic readout can precede the probe in a custom schedule.
    assert scheduler.solve_schedule()
    measure_times = {node: time + 2 for node, time in scheduler.measure_time.items() if time is not None}
    measure_times[magic] = 1
    scheduler.manual_schedule(dict.fromkeys(scheduler.prepare_time, 0), measure_times, dict.fromkeys(ir.graph.edges, 0))
    result = ir.to_pattern(scheduler)
    measured = [c.node for c in result.pattern if isinstance(c, M)]
    assert measured.index(magic) < measured.index(probe)


@pytest.mark.parametrize(("mode", "nodes"), [("measurement", 6), ("injection", 10)])
def test_clifft_wire_optimization_is_opt_in(
    tmp_path: Path, mode: Literal["measurement", "injection"], nodes: int
) -> None:
    text = "RX 0\nT 0\nH 0\nT_DAG 0\nMX 0"
    path = tmp_path / "circuit.stim"
    path.write_text(text, encoding="utf-8")
    assert len(clifft_text_to_ir(text, t_mode=mode).graph.nodes) == nodes
    ir = clifft_text_to_ir(text, t_mode=mode, optimize_wire_teleportations=True)
    assert len(ir.graph.nodes) == nodes - 2
    assert clifft_file_to_ir(path, t_mode=mode, optimize_wire_teleportations=True).graph.edges == ir.graph.edges
    for result in (
        clifft_text_to_pattern(text, t_mode=mode, optimize_wire_teleportations=True),
        clifft_file_to_pattern(path, t_mode=mode, optimize_wire_teleportations=True),
    ):
        assert result.pattern.frame.graphstate.edges == ir.graph.edges
        assert result.record_to_node == ir.record_to_node
        assert result.preparation_gates == ir.preparation_gates


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_optimized_t_wire_preserves_observable(mode: Literal["measurement", "injection"]) -> None:
    clifft = pytest.importorskip("clifft")
    text = "RX 0\nT 0\nH 0\nTICK\nH 0\nT_DAG 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    result = clifft_text_to_pattern(text, t_mode=mode, optimize_wire_teleportations=True)
    output = clifft_compile(result.pattern, preparation_gates=result.preparation_gates)
    sample = clifft.sample(clifft.compile(output, normalize_syndromes=False, runtime_frame="auto"), shots=512, seed=9)
    assert not np.asarray(sample.observables)[:, 0].any()


def test_clifft_entry_points_accept_cat_ancillas(tmp_path: Path) -> None:
    text = "RX 0\nT 0\nTICK\nMPP Z0*Z1*Z2"
    path = tmp_path / "circuit.stim"
    path.write_text(text, encoding="utf-8")

    assert clifft_text_to_ir(text).feedforward.parity_check_tags == []
    assert clifft_text_to_ir(text, mpp_ancilla="cat").feedforward.parity_check_tags == [CAT_FLAG_TAG]
    assert clifft_file_to_ir(path, mpp_ancilla="cat").feedforward.parity_check_tags == [CAT_FLAG_TAG]
    assert clifft_text_to_pattern(text, mpp_ancilla="cat").pattern.frame.parity_check_tags == [CAT_FLAG_TAG]
    assert clifft_file_to_pattern(path, mpp_ancilla="cat").pattern.frame.parity_check_tags == [CAT_FLAG_TAG]


def test_clifft_injection_keeps_the_requested_order_within_each_mpp_ancilla(tmp_path: Path) -> None:
    path = tmp_path / "circuit.stim"
    path.write_text("RX 0\nT 0\nTICK\nMPP[gq1.path|6=2,0|7=1,3] Z0*Z1*Z2*Z3", encoding="utf-8")
    result = clifft_file_to_pattern(path, t_mode="injection", order_mpp_legs=True)
    assert result.preparation_gates
    assert result.mpp_ancilla_paths[0].labels == (6, 7)
    edges = [frozenset(leg) for leg in result.mpp_legs[0]]
    times: dict[frozenset[int], int] = {}
    time = 0
    for command in result.pattern.commands:
        if isinstance(command, TICK):
            time += 1
        elif isinstance(command, E):
            times[frozenset(command.nodes)] = time
    assert times[edges[2]] < times[edges[0]]
    assert times[edges[1]] < times[edges[3]]


def test_clifft_import_reads_the_mpp_ancilla_tag_and_target_order() -> None:
    text = "RX 0\nT 0\nTICK\nMPP[ancilla=cat] Z2*Z0*Z1\nTICK\nMPP[ancilla=single] X0*X1*X2"

    for t_mode in ("measurement", "injection"):
        ir = clifft_text_to_ir(text, t_mode=t_mode, mpp_ancilla="cat")
        assert ir.feedforward.parity_check_tags == [CAT_FLAG_TAG]
        assert set(ir.mpp_cat_rings) == {0}
        assert ir.mpp_cat_rings[0].cat_nodes == tuple(ancilla for ancilla, _ in ir.mpp_legs[0])
        assert [ancilla for ancilla, _ in ir.mpp_legs[1]] == [ir.record_to_node[1]] * 3
        scheduler = ir.make_scheduler()
        scheduler.order_entanglement(ir.mpp_legs.values())
        assert scheduler.solve_schedule()
        result = ir.to_pattern(scheduler)

        slices: dict[frozenset[int], int] = {}
        time = 0
        for command in result.pattern.commands:
            if isinstance(command, TICK):
                time += 1
            elif isinstance(command, E):
                slices[frozenset(command.nodes)] = time
        for legs in result.mpp_legs.values():
            times = [slices[frozenset(leg)] for leg in legs]
            assert len(times) == 3
            assert times == sorted(set(times))
        assert result.mpp_cat_rings == ir.mpp_cat_rings

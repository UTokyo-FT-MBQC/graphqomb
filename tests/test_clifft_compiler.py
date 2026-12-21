"""Tests for the Clifft compiler."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from examples.ftqc._support.steane import build_steane_pattern
from examples.ftqc._support.steane_noise import steane_encoder
from graphqomb import clifford_algebra as ca
from graphqomb.command import M
from graphqomb.common import Axis, AxisMeasBasis, Initialization, Sign
from graphqomb.graphstate import GraphState
from graphqomb.noise_model import DepolarizingNoiseModel
from graphqomb.qompiler import qompile
from graphqomb.scheduler import Scheduler
from graphqomb.stim_glue.clifft_compiler import _clifford, clifft_compile
from graphqomb.stim_glue.compiler import stim_compile

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from graphqomb.clifford_algebra import C1Element
    from graphqomb.pattern import Pattern

_ALL_CLIFFORDS = tuple(
    ca.C1Element(x_axis, x_sign, z_axis, z_sign)
    for x_axis, z_axis in itertools.permutations((Axis.X, Axis.Y, Axis.Z), 2)
    for x_sign, z_sign in itertools.product((1, -1), repeat=2)
)
_ONE_QUBIT: dict[str, NDArray[np.complex128]] = {
    "H": np.asarray([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2),
    "S": np.diag([1, 1j]).astype(np.complex128),
    "S_DAG": np.diag([1, -1j]).astype(np.complex128),
    "X": np.asarray([[0, 1], [1, 0]], dtype=np.complex128),
    "Z": np.diag([1, -1]).astype(np.complex128),
}


@pytest.mark.parametrize("element", _ALL_CLIFFORDS)
@pytest.mark.parametrize("record", [None, "rec[-3]"])
def test_clifford_instructions_apply_element_in_order(element: C1Element, record: str | None) -> None:
    unitary = np.eye(2, dtype=np.complex128)
    for op in _clifford(element, 1, record=record):
        if record is None:
            name, target = op.split()
        else:
            gate, control, target = op.split()
            assert control == record
            assert gate.startswith("C")
            name = gate[1:]
        assert target == "1"
        unitary = _ONE_QUBIT[name] @ unitary
    assert np.isclose(abs(np.trace(ca.to_matrix(element).conj().T @ unitary)), 2.0)


def _t_teleportation(
    readout: Axis | None = Axis.X,
) -> tuple[Pattern, int, int, int]:
    """Build ZZ-probe T teleportation with the S^p correction as cflow.

    Returns
    -------
    tuple
        The pattern and the data, magic, and probe nodes.
    """
    graph = GraphState()
    data, magic, probe = graph.add_node(), graph.add_node(), graph.add_node()
    graph.register_input(data, 0)
    graph.register_input(magic, 1)
    graph.register_output(data, 0)
    for node in (data, magic):
        graph.add_edge(probe, node)
    for node in (probe, magic):
        graph.assign_meas_basis(node, AxisMeasBasis(Axis.X, Sign.PLUS))
    measure_time = {probe: 1, magic: 2}
    observables = None
    if readout is not None:
        graph.assign_meas_basis(data, AxisMeasBasis(readout, Sign.PLUS))
        measure_time[data] = 3
        observables = {0: {data}}
    xflow: dict[int, set[int]] = {}
    zflow = {magic: {data}}
    cflow = {probe: {data: ca.S}}
    scheduler = Scheduler(graph, xflow, zflow, cflow=cflow)
    scheduler.manual_schedule(prepare_time={probe: 0}, measure_time=measure_time)
    pattern = qompile(graph, xflow, zflow, cflow, logical_observables=observables, scheduler=scheduler)
    return pattern, data, magic, probe


def test_input_gates_follow_the_reset_before_prepare_noise() -> None:
    pattern, data, magic, _ = _t_teleportation()
    text = clifft_compile(
        pattern, input_gates={magic: "T", data: ("H", "R_Z(0.25)")}, noise_models=[DepolarizingNoiseModel(0.01)]
    )
    assert f"RX {magic}\nT {magic}\nDEPOLARIZE1(0.01) {magic}\n" in text
    assert f"RX {data}\nH {data}\nR_Z(0.25) {data}\nDEPOLARIZE1(0.01) {data}\n" in text


def test_conditional_clifford_uses_probe_record_before_target_measurement() -> None:
    pattern, data, _, probe = _t_teleportation()
    lines = clifft_compile(pattern, input_circuit="H 7\nCX 0 7").splitlines()
    measure = lines.index(f"MX {data}")
    # The probe is measured before the magic qubit, so S precedes the Z correction.
    assert lines[measure - 2 : measure] == [f"CS rec[-2] {data}", f"CZ rec[-1] {data}"]
    assert not any(line.startswith(("R ", "T ", "T_DAG ")) for line in lines)
    assert lines.index("H 7") < lines.index(f"MX {probe}")


def test_unmeasured_output_receives_conditional_clifford_at_the_end() -> None:
    pattern, data, _, _ = _t_teleportation(readout=None)
    lines = clifft_compile(pattern).splitlines()
    assert lines[-2:] == [f"CS rec[-2] {data}", f"CZ rec[-1] {data}"]


@pytest.mark.parametrize("value", [False, True])
def test_fixed_control_replaces_every_feedback_of_its_source(value: bool) -> None:
    pattern, data, _, probe = _t_teleportation()
    fixed = clifft_compile(pattern, fixed_controls={probe: value}).splitlines()
    measure = fixed.index(f"MX {data}")
    # The probe's S is fixed; the magic qubit's Z feedback keeps its record.
    expected = [f"S {data}"] if value else []
    assert fixed[measure - len(expected) - 1 : measure] == [*expected, "CZ rec[-1] 0"]
    assert not any(line.startswith("CS ") for line in fixed)
    unfixed = clifft_compile(pattern).splitlines()
    start = unfixed.index(f"CS rec[-2] {data}")
    assert fixed[:start] == unfixed[:start]


def test_fixed_controls_reject_nodes_without_clifford_feedforward() -> None:
    pattern, _, magic, _ = _t_teleportation()
    with pytest.raises(ValueError, match="not a source of Clifford feedforward"):
        clifft_compile(pattern, fixed_controls={magic: True})


def test_clifft_text_omits_instruction_tags() -> None:
    graph = GraphState()
    node = graph.add_node()
    graph.register_input(node, 0, init=Initialization(Axis.Z, tag="prep"))
    graph.assign_meas_basis(node, AxisMeasBasis(Axis.Z, Sign.PLUS))
    pattern = qompile(graph, {}, {}, parity_check_group=[{node}], parity_check_tags=["type=flag"])
    assert "R[prep] 0" in stim_compile(pattern, backpropagate=False)
    assert clifft_compile(pattern).splitlines() == ["R 0", "MZ 0", "TICK", "DETECTOR rec[-1]"]


def test_stim_compile_still_rejects_clifford_feedforward() -> None:
    pattern, *_ = _t_teleportation()
    with pytest.raises(ValueError, match="cflow"):
        stim_compile(pattern, backpropagate=False)


@pytest.mark.parametrize(
    ("input_gates", "match"),
    [
        ({5: "T"}, "not an input node"),
        ({0: "M"}, "Unsupported input gate"),
        ({0: "CX"}, "Unsupported input gate"),
        ({0: "T T"}, "Unsupported input gate"),
        ({0: "R_Z"}, "Unsupported input gate"),
        ({0: "T(0.1)"}, "Unsupported input gate"),
    ],
)
def test_invalid_input_gates_are_rejected(input_gates: dict[int, str], match: str) -> None:
    pattern, *_ = _t_teleportation()
    with pytest.raises(ValueError, match=match):
        clifft_compile(pattern, input_gates=input_gates)


@pytest.mark.parametrize(
    "line", ["M 0", "MPP X0*X1", "DETECTOR(0) rec[-1]", "CX rec[-1] 0", "REPEAT 2 {", "HERALDED_ERASE(0.1) 0"]
)
def test_input_circuit_rejects_measurement_records(line: str) -> None:
    pattern, *_ = _t_teleportation()
    with pytest.raises(ValueError, match="measurement records"):
        clifft_compile(pattern, input_circuit=f"H 0\n{line}")


def _measurement_records(pattern: Pattern) -> list[int]:
    return [command.node for command in pattern if isinstance(command, M)]


@pytest.mark.parametrize("expected_bit", [False, True])
def test_clifft_t_teleportation_is_deterministic_in_all_branches(expected_bit: bool) -> None:
    clifft = pytest.importorskip("clifft")
    pattern, data, magic, probe = _t_teleportation()
    # T maps T^dagger |+/-> to |+/->, so the corrected X readout is deterministic.
    data_gates = ("Z", "T_DAG") if expected_bit else ("T_DAG",)
    result = clifft.sample(
        clifft.compile(clifft_compile(pattern, input_gates={data: data_gates, magic: "T"}), runtime_frame="auto"),
        shots=400,
        seed=1,
    )
    measurements = np.asarray(result.measurements, dtype=bool)
    records = _measurement_records(pattern)
    branches = {tuple(row) for row in measurements[:, [records.index(probe), records.index(magic)]]}
    assert branches == set(itertools.product((False, True), repeat=2))
    assert np.all(np.asarray(result.observables, dtype=bool)[:, 0] == expected_bit)


@pytest.mark.parametrize("value", [False, True])
def test_clifft_fixed_control_is_correct_when_the_record_agrees(value: bool) -> None:
    clifft = pytest.importorskip("clifft")
    pattern, data, magic, probe = _t_teleportation()
    text = clifft_compile(pattern, input_gates={data: "T_DAG", magic: "T"}, fixed_controls={probe: value})
    result = clifft.sample(clifft.compile(text), shots=400, seed=5)
    agrees = np.asarray(result.measurements, dtype=bool)[:, _measurement_records(pattern).index(probe)] == value
    observables = np.asarray(result.observables, dtype=bool)[:, 0]
    assert 0 < agrees.sum() < len(agrees)
    assert not observables[agrees].any()
    # Disagreeing shots apply the wrong S, so the X readout is random.
    assert observables[~agrees].any()


def test_clifft_noise_flips_the_t_teleportation_readout() -> None:
    clifft = pytest.importorskip("clifft")
    pattern, data, magic, _ = _t_teleportation()
    text = clifft_compile(pattern, input_gates={data: "T_DAG", magic: "T"}, noise_models=[DepolarizingNoiseModel(0.05)])
    result = clifft.sample(clifft.compile(text, runtime_frame="auto"), shots=2000, seed=2)
    assert 0.0 < np.asarray(result.observables, dtype=bool)[:, 0].mean() < 0.5


@pytest.mark.parametrize("element", _ALL_CLIFFORDS)
@pytest.mark.parametrize("input_axis", [Axis.X, Axis.Y, Axis.Z])
def test_clifft_conditional_clifford_matches_its_axis_action(element: C1Element, input_axis: Axis) -> None:
    clifft = pytest.importorskip("clifft")
    graph = GraphState()
    source, target = graph.add_node(), graph.add_node()
    graph.register_input(source, 0)
    graph.register_input(target, 1, init=Initialization(input_axis))
    # D maps the +1 eigenstate of P to the sign eigenstate of D P D^dagger.
    axis, sign = ca.act_on_axis(element, input_axis)
    # Z readout of the |+> source gives both correction branches.
    graph.assign_meas_basis(source, AxisMeasBasis(Axis.Z, Sign.PLUS))
    graph.assign_meas_basis(target, AxisMeasBasis(axis, Sign.PLUS))
    cflow = {source: {target: element}}
    scheduler = Scheduler(graph, {}, {}, cflow=cflow)
    scheduler.manual_schedule(prepare_time={}, measure_time={source: 0, target: 1})
    pattern = qompile(graph, {}, {}, cflow, scheduler=scheduler)
    result = clifft.sample(clifft.compile(clifft_compile(pattern), runtime_frame="auto"), shots=200, seed=3)
    measurements = np.asarray(result.measurements, dtype=bool)
    corrected = measurements[measurements[:, 0]]
    assert 0 < len(corrected) < len(measurements)
    if axis == input_axis:
        assert not measurements[~measurements[:, 0], 1].any()
    assert np.all(corrected[:, 1] == (sign == -1))


@pytest.mark.parametrize("readout", [Axis.X, Axis.Z])
@pytest.mark.parametrize("expected_bit", [False, True])
def test_clifft_encoded_steane_t_teleportation_has_silent_detectors(readout: Axis, expected_bit: bool) -> None:
    clifft = pytest.importorskip("clifft")
    steane = build_steane_pattern(readout)
    data_gates: tuple[str, ...]
    if readout == Axis.X:
        data_gates = ("H", "Z", "T_DAG") if expected_bit else ("H", "T_DAG")
    else:
        data_gates = ("X",) if expected_bit else ()
    input_circuit = "\n".join(
        (
            steane_encoder(steane.data_input_nodes, data_gates),
            steane_encoder(steane.magic_input_nodes, ("H", "T")),
        )
    )
    text = clifft_compile(steane.pattern, input_circuit=input_circuit)
    result = clifft.sample(clifft.compile(text, runtime_frame="auto"), shots=200, seed=4)
    measurements = np.asarray(result.measurements, dtype=bool)
    control = _measurement_records(steane.pattern).index(steane.control_node)
    assert set(measurements[:, control]) == {False, True}
    assert not np.asarray(result.detectors, dtype=bool).any()
    assert np.all(np.asarray(result.observables, dtype=bool)[:, 0] == expected_bit)

"""Clifft single-qubit Clifford controls across import and execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import stim

from graphqomb import clifford_algebra as ca
from graphqomb.command import M
from graphqomb.stim_glue import (
    UnsupportedInstructionError,
    clifft_compile,
    clifft_file_to_ir,
    clifft_file_to_pattern,
    clifft_text_to_ir,
    clifft_text_to_pattern,
    stim_text_to_ir,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from numpy.typing import NDArray


def _records(text: str, mode: Literal["measurement", "injection"] = "measurement") -> NDArray[np.bool_]:
    """Sample the original record columns in original order.

    Returns
    -------
    numpy.ndarray
        One row of corrected records per shot.
    """
    clifft = pytest.importorskip("clifft")
    result = clifft_text_to_pattern(text, t_mode=mode, merge_safe_ticks=True, optimize_wire_teleportations=True)
    measured = [cmd.node for cmd in result.pattern if isinstance(cmd, M)]
    columns = [measured.index(node) for _, node in sorted(result.record_to_node.items())]
    output = clifft_compile(result.pattern, preparation_gates=result.preparation_gates)
    program = clifft.compile(output, runtime_frame="auto", normalize_syndromes=False)
    sample = clifft.sample(program, shots=256, seed=351)
    return np.asarray(sample.measurements, dtype=bool)[:, columns]


@pytest.mark.parametrize("gate", ["CS", "CS_DAG", "CH"])
@pytest.mark.parametrize("readout", ["", "\nMX 1"])
def test_native_record_controls_survive_file_import(tmp_path: Path, gate: str, readout: str) -> None:
    path = tmp_path / "conditioned.stim"
    path.write_text(f"RX 0 1\nM 0\n{gate} rec[-1] 1{readout}", encoding="utf-8")
    ir = clifft_file_to_ir(path)
    assert len(ir.graph.nodes) == 2
    assert not ir.preparation_gates
    assert ir.record_to_node[0] in ir.feedforward.cflow
    result = clifft_file_to_pattern(path)
    output = clifft_compile(result.pattern)
    assert f"{gate} rec[-1] 1" in output.splitlines()
    assert "graphqomb.internal" not in output


@pytest.mark.parametrize(
    "gate", [n for n, g in stim.gate_data().items() if g.is_unitary and g.is_single_qubit_gate and n != "I"]
)
@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_all_conditional_cliffords_match_signed_axis_images(gate: str, axis: str) -> None:
    # An independent tableau gives the deterministic output axis in the active branch.
    image = stim.Tableau.from_named_gate(gate)(stim.PauliString(axis))
    readout = "XYZ"[image[0] - 1]
    records = _records(f"RX 0\nR{axis} 1\nM 0\nC{gate} rec[-1] 1\nM{readout} 1")
    active = records[:, 0]
    assert active.any()
    assert not active.all()
    assert (records[active, 1] == (image.sign.real < 0)).all()
    if axis == readout:
        assert not records[~active, 1].any()


def test_same_record_composes_in_circuit_order() -> None:
    for first, second, expected in (("CS", "CH", ca.HS), ("CH", "CS", ca.SH)):
        ir = clifft_text_to_ir(f"M 0\n{first} rec[-1] 1\n{second} rec[-1] 1\nMX 1")
        assert ir.feedforward.cflow == {ir.record_to_node[0]: {ir.record_to_node[1]: expected}}
    result = clifft_text_to_pattern("M 0\nCS rec[-1] 1\nCS rec[-1] 1\nMX 1")
    assert not result.pattern.frame.cflow
    assert "CZ rec[-1] 1" in clifft_compile(result.pattern)


@pytest.mark.parametrize("gate", ["CS", "CS_DAG"])
def test_diagonal_feedback_and_injection_share_target_without_extra_magic(gate: str) -> None:
    result = clifft_text_to_pattern(f"RX 0 1 2\nM 0\n{gate} rec[-1] 1\nCZ 1 2\nT 1\nMX 1 2", t_mode="injection")
    assert len(result.preparation_gates) == 1
    assert len(result.pattern.frame.cflow) == 2
    assert result.record_to_node[0] in result.pattern.frame.cflow


def test_only_the_control_that_cannot_cross_cz_is_decomposed() -> None:
    text = "RX 0 1 2\nM 0\nCS rec[-1] 1\nCH rec[-1] 2\nCZ 1 2\nMX 1 2"
    ir = clifft_text_to_ir(text, t_mode="injection")
    assert len(ir.preparation_gates) == 2
    assert ir.feedforward.cflow[ir.record_to_node[0]] == {ir.record_to_node[1]: ca.S}


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_conditional_h_precedes_entanglement(mode: Literal["measurement", "injection"]) -> None:
    # With control one, H prepares |0> and the neighbor stays |+>. If H
    # were moved past CZ the two qubits would remain entangled.
    records = _records("RX 0 1 2\nM 0\nCH rec[-1] 1\nCZ 1 2\nM 1\nMX 2", mode)
    active = records[:, 0]
    assert active.any()
    assert not active.all()
    assert not records[active, 1:].any()
    np.testing.assert_array_equal(records[~active, 1], records[~active, 2])
    assert records[~active, 1].any()


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_cz_pair_separated_by_feedback(mode: Literal["measurement", "injection"]) -> None:
    # CZ H_1 CZ |++> is (|00> - |11>)/sqrt(2) with opposite X outcomes.
    text = "RX 0 1 2\nM 0\nCZ 1 2\nCH rec[-1] 1\nCZ 1 2\nMX 1 2"
    records = _records(text, mode)
    assert records[:, 0].any()
    assert not records[~records[:, 0], 1:].any()
    np.testing.assert_array_equal(records[:, 1] ^ records[:, 2], records[:, 0])
    # A diagonal correction commutes through the same two CZs.
    diagonal = clifft_text_to_ir(text.replace("CH rec", "CS rec"), t_mode="injection")
    assert not diagonal.graph.edges
    assert not diagonal.preparation_gates


@pytest.mark.parametrize("mode", ["measurement", "injection"])
@pytest.mark.parametrize("h_first", [True, False])
def test_propagated_z_keeps_its_position_relative_to_h(
    h_first: bool, mode: Literal["measurement", "injection"]
) -> None:
    # CZ X_2 CZ = Z_1 X_2. For control one, ZH|+> = |0> and HZ|+> = |1>.
    h = "CH rec[-1] 1\n"
    pair = "CZ 1 2\nCX rec[-1] 2\nCZ 1 2\n"
    text = "R 0\nRX 1 2\nM !0\n" + (h + pair if h_first else pair + h) + "M 1"
    records = _records(text, mode)
    assert records[:, 0].all()
    assert (records[:, 1] == (not h_first)).all()


def test_disjoint_cat_ring_preserves_feedback_order_without_extra_magic() -> None:
    text = """RX 3 4 5 6
MPP[ancilla=cat] X3*Z4*Z5 X4*Z3*Z6
TICK
RX 0 1 2
M 0 1
CS rec[-1] 2
CX rec[-2] 2
MY 2"""
    result = clifft_text_to_pattern(text, t_mode="injection")
    assert not result.preparation_gates
    measured = [cmd.node for cmd in result.pattern if isinstance(cmd, M)]
    assert measured.index(result.record_to_node[3]) < measured.index(result.record_to_node[2])


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_noncommuting_feedback_uses_gate_order_not_record_order(mode: Literal["measurement", "injection"]) -> None:
    # X S |+> = |-i> whereas S X |+> = |+i>.
    text = "RX 0 1 2\nM 0 1\nCS rec[-1] 2\nCX rec[-2] 2\nMY 2"
    records = _records(text, mode)
    selected = records[records[:, 1]]
    assert set(selected[:, 0]) == {False, True}
    np.testing.assert_array_equal(selected[:, 2], selected[:, 0])


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_ordering_preserves_fixed_pauli_readout_without_extra_resources(axis: str) -> None:
    text = f"R{axis} 0\nRX 1 2\nM{axis} 0\nM 1\nCS rec[-1] 2\nCX rec[-2] 2\nMY 2"
    result = clifft_text_to_pattern(text, t_mode="injection")
    assert not result.preparation_gates
    assert len(result.pattern.frame.graphstate.nodes) == 3
    assert result.record_to_node[1] in result.pattern.frame.cflow
    measured = [cmd.node for cmd in result.pattern if isinstance(cmd, M)]
    assert measured == [result.record_to_node[i] for i in (1, 0, 2)]
    records = _records(text, "injection")
    assert records[:, 1].any()
    assert not records[:, 0].any()
    assert not records[records[:, 1], 2].any()


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_interleaved_controls_reject_conflicting_order(mode: Literal["measurement", "injection"]) -> None:
    # No ordering of two sources implements X^a S^b X^a by one gate per source.
    text = "RX 0 1 2\nM 0 1\nCX rec[-2] 2\nCS rec[-1] 2\nCX rec[-2] 2\nMY 2"
    with pytest.raises(UnsupportedInstructionError, match="Conflicting Clifford feedback orders"):
        clifft_text_to_ir(text, t_mode=mode)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("RX 0 1 2 3\nM 0\nCH rec[-1] 1\nM 1 2\nCS rec[-1] 3\nCX rec[-2] 3\nMY 3", "adaptive measurement"),
        ("RX 0 1\nM 0 1\nCS rec[-2] 1\nMY 1", "wire byproduct"),
    ],
)
def test_unsupported_source_order_fails_during_import(text: str, reason: str) -> None:
    with pytest.raises(UnsupportedInstructionError, match=reason):
        clifft_text_to_pattern(text)


def test_feedback_cycle_across_three_targets_is_rejected() -> None:
    text = """RX 0 1 2 3 4 5
M 0 1 2
CS rec[-3] 3
CX rec[-2] 3
CS rec[-2] 4
CX rec[-1] 4
CS rec[-1] 5
CX rec[-3] 5
MY 3 4 5"""
    with pytest.raises(ValueError, match="Cycle detected"):
        clifft_text_to_ir(text)


def test_only_last_repeat_needs_local_h_before_cz() -> None:
    body = "MRX 1\nCH rec[-1] 1\n"
    for middle in (f"REPEAT 8 {{\n{body}}}\n", body * 8):
        text = f"R 1\nRX 2\n{middle}CZ 1 2\nMX 1 2"
        ir = clifft_text_to_ir(text, t_mode="injection")
        assert len(ir.preparation_gates) == 2
        assert all(ir.record_to_node[i] in ir.feedforward.cflow for i in range(7))


def test_local_h_preserves_older_record_in_batched_controls() -> None:
    text = "R 0 1\nRX 2 3 4\nM !0 1\nCH rec[-2] 2 rec[-1] 3\nCZ 2 4\nM 2\nMX 3 4"
    ir = clifft_text_to_ir(text, t_mode="injection")
    assert len(ir.preparation_gates) == 2
    assert ir.feedforward.cflow[ir.record_to_node[1]] == {ir.record_to_node[3]: ca.H}
    records = _records(text, "injection")
    assert records[:, 0].all()
    assert not records[:, 1:].any()


@pytest.mark.parametrize("mode", ["measurement", "injection"])
def test_feedback_between_t_gates_preserves_wire_byproducts(mode: Literal["measurement", "injection"]) -> None:
    records = _records("RX 0 1\nM 0\nT 1\nCS_DAG rec[-1] 1\nT_DAG 1\nMY 1", mode)
    assert records[:, 0].any()
    assert records[records[:, 0], 1].all()


def test_inverted_controls_repeats_and_joint_record_mapping() -> None:
    records = _records("""REPEAT 2 {
    RX 0 1 2
    M 0
    CS !rec[-1] 1 rec[-1] 2
    MY 1 2
    CS_DAG !rec[-3] 1 rec[-3] 2
    MX 1 2
    DETECTOR rec[-5]
}""")
    assert records.shape == (256, 10)
    for offset in (0, 5):
        b = records[:, offset]
        assert b.any()
        assert not b.all()
        assert not records[~b, offset + 1].any()
        assert not records[b, offset + 2].any()
        assert not records[~b, offset + 3].any()
        assert not records[b, offset + 4].any()


def test_zero_padding_and_stim_tags_do_not_create_clifford_controls() -> None:
    ir = clifft_text_to_ir("MPAD 0\nCS rec[-1] 1\nMX 1")
    assert not ir.feedforward.cflow
    assert set(ir.record_to_node) == {1}
    ordinary = stim_text_to_ir("M 0\nCZ[graphqomb.internal.feedback.H] rec[-1] 1\nMX 1")
    assert not ordinary.feedforward.cflow
    assert ordinary.feedforward.zflow == {0: {1}}


@pytest.mark.parametrize(
    ("instruction", "reason"),
    [
        ("CH 0 1", "requires pairs"),
        ("CS rec[-1]", "requires pairs"),
        ("CS_DAG 1 rec[-1]", "requires pairs"),
        ("CS rec[-2] 1", "CS refers to measurement record -1 before the beginning"),
        ("CZ[graphqomb.internal.feedback.H] rec[-1] 1", "transport tags"),
        ("CT rec[-1] 1", "Gate not found"),
    ],
)
def test_malformed_or_unsupported_feedback_raises(instruction: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        clifft_text_to_ir(f"M 0\n{instruction}\nMX 1")

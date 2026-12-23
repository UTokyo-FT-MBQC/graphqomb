"""Import Clifford+T circuits with record-controlled single-qubit Cliffords.

This module provides:

- `clifft_text_to_ir`, `clifft_file_to_ir`: Import before scheduling and lowering.
- `clifft_text_to_pattern`, `clifft_file_to_pattern`: Import and lower with a solved schedule.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from graphqomb.circuit import CircuitScheduleStrategy, _validate_schedule_strategy
from graphqomb.qeccode import YFoliation
from graphqomb.stim_glue._clifford_feedback import (
    LocalFeedbackRequiredError,
    lower_local_feedback,
    parse_clifft_circuit,
)
from graphqomb.stim_glue.importer import StimImportIR, StimImportResult, _import_circuit_ir, _schedule_and_lower

if TYPE_CHECKING:
    from graphqomb.scheduler import ScheduleConfig


def clifft_text_to_ir(  # ruff:ignore[too-many-arguments]
    text: str,
    *,
    t_mode: Literal["measurement", "injection"] = "measurement",
    coord_dims: int = 2,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
) -> StimImportIR:
    r"""Import Clifft text into a resource graph and feedforward before scheduling.

    Write each T or record-controlled Clifford instruction on its own line,
    including inside REPEAT blocks. Corrections that can be deferred to a
    measurement or output use the frame. Other corrections are decomposed
    locally using Pauli feedback and additional Clifford+T gates, with T
    resources determined by t_mode. Source noise is removed. The other
    options are those of `stim_circuit_to_ir`.

    Parameters
    ----------
    text : `str`
        The supported Stim subset, T, T_DAG, and single-qubit Clifford
        feedback such as ``CS rec[-1] 2``, ``CS_DAG rec[-1] 2`` or ``CH rec[-1] 2``.
    t_mode : {"measurement", "injection"}, optional
        ``"measurement"`` lowers T to an XY measurement at -pi/4.
        ``"injection"`` consumes a scheduled T|+> resource through a ZZ probe
        and conditional S, so all measurements are Pauli. T_DAG uses the
        opposite signs. By default ``"measurement"``.
    optimize_wire_teleportations : `bool`, optional
        Cancel adjacent Hadamard teleportations on graph wires before T
        injection and scheduling. Defaults to False. This changes noise sites.

    Returns
    -------
    `StimImportIR`
        Imported graph, feedforward, source mappings, and injection measurement
        dependencies. Use ``ir.make_scheduler()`` to retain probe-before-magic
        order, then ``ir.to_pattern(scheduler)`` to lower. Pass the returned
        ``preparation_gates`` to `clifft_compile`.

    Raises
    ------
    ValueError
        If t_mode is unknown, or the text uses reserved transport tags or
        unsupported syntax.
    """
    if t_mode not in {"measurement", "injection"}:
        msg = f"Unknown T lowering mode: {t_mode!r}."
        raise ValueError(msg)
    # Stim handles the grammar, target validation, repeats and rec offsets.
    circuit = parse_clifft_circuit(text)
    while True:
        try:
            return _import_circuit_ir(
                circuit,
                t_mode=t_mode,
                coord_dims=coord_dims,
                y_foliation=y_foliation,
                mpp_ancilla=mpp_ancilla,
                merge_safe_ticks=merge_safe_ticks,
                optimize_wire_teleportations=optimize_wire_teleportations,
            )
        except LocalFeedbackRequiredError as exc:
            # Each retry eliminates at least one tagged instruction. New wire
            # byproducts can affect whether a later correction is deferrable.
            circuit = lower_local_feedback(circuit, exc.tags)


def clifft_file_to_ir(  # ruff:ignore[too-many-arguments]
    path: str | Path,
    *,
    t_mode: Literal["measurement", "injection"] = "measurement",
    coord_dims: int = 2,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
) -> StimImportIR:
    """Import a Clifft file without scheduling as in `clifft_text_to_ir`.

    Returns
    -------
    `StimImportIR`
        Resource graph, feedforward, and source mappings before scheduling.
    """
    return clifft_text_to_ir(
        Path(path).read_text(encoding="utf-8"),
        t_mode=t_mode,
        coord_dims=coord_dims,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
    )


def clifft_text_to_pattern(  # ruff:ignore[too-many-arguments]
    text: str,
    *,
    t_mode: Literal["measurement", "injection"] = "measurement",
    coord_dims: int = 2,
    schedule_strategy: CircuitScheduleStrategy = CircuitScheduleStrategy.PARALLEL,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
    order_mpp_legs: bool = False,
    schedule_config: ScheduleConfig | None = None,
    schedule_timeout: int = 60,
) -> StimImportResult:
    r"""Import Clifft text into a GraphQOMB pattern.

    Import options are those of `clifft_text_to_ir`. schedule_config and
    schedule_timeout select the pattern-level scheduler as in
    `stim_circuit_to_pattern`. schedule_strategy is retained for compatibility
    and does not affect scheduling.

    Parameters
    ----------
    text : `str`
        The supported Stim subset, T, T_DAG, and record-controlled
        single-qubit Cliffords as in `clifft_text_to_ir`.
    t_mode : {"measurement", "injection"}, optional
        ``"measurement"`` lowers T to an XY measurement at -pi/4.
        ``"injection"`` consumes a scheduled T|+> resource through a ZZ probe
        and conditional S, so all measurements are Pauli. T_DAG uses the
        opposite signs. By default ``"measurement"``.
    optimize_wire_teleportations : `bool`, optional
        Cancel adjacent Hadamard teleportations on graph wires before T
        injection and scheduling. Defaults to False. This changes noise sites.
    order_mpp_legs : `bool`, optional
        Order each ancilla's data legs as in `stim_circuit_to_pattern`.
        Defaults to False.

    Returns
    -------
    `StimImportResult`
        Imported pattern and source mappings. Pass its ``preparation_gates``
        to `clifft_compile`.

    Raises
    ------
    ValueError
        If t_mode is unknown, the text uses reserved transport tags or unsupported
        syntax, or scheduling fails with the requested schedule_config.
    """  # ruff:ignore[docstring-extraneous-exception]
    _validate_schedule_strategy(schedule_strategy)
    return _schedule_and_lower(
        clifft_text_to_ir(
            text,
            t_mode=t_mode,
            coord_dims=coord_dims,
            y_foliation=y_foliation,
            mpp_ancilla=mpp_ancilla,
            merge_safe_ticks=merge_safe_ticks,
            optimize_wire_teleportations=optimize_wire_teleportations,
        ),
        order_mpp_legs=order_mpp_legs,
        schedule_config=schedule_config,
        schedule_timeout=schedule_timeout,
    )


def clifft_file_to_pattern(  # ruff:ignore[too-many-arguments]
    path: str | Path,
    *,
    t_mode: Literal["measurement", "injection"] = "measurement",
    coord_dims: int = 2,
    schedule_strategy: CircuitScheduleStrategy = CircuitScheduleStrategy.PARALLEL,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
    order_mpp_legs: bool = False,
    schedule_config: ScheduleConfig | None = None,
    schedule_timeout: int = 60,
) -> StimImportResult:
    """Import a Clifft file as in `clifft_text_to_pattern`.

    Returns
    -------
    `StimImportResult`
        Imported pattern and record mapping.
    """
    return clifft_text_to_pattern(
        Path(path).read_text(encoding="utf-8"),
        t_mode=t_mode,
        coord_dims=coord_dims,
        schedule_strategy=schedule_strategy,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
        order_mpp_legs=order_mpp_legs,
        schedule_config=schedule_config,
        schedule_timeout=schedule_timeout,
    )

Clifft Compiler
===============

Install the optional Clifft integration (Clifft 0.15 or later, Python 3.12 or later):

.. code-block:: console

   uv add "graphqomb[clifft]"

:func:`graphqomb.stim_glue.clifft_compiler.clifft_compile` emits Stim syntax
extended with Clifft's non-Clifford gates. Unlike
:func:`graphqomb.stim_glue.compiler.stim_compile`, it accepts patterns with
Clifford feedforward (cflow) and non-stabilizer inputs such as
:math:`|T\rangle`. Use ``clifft.compile(text, runtime_frame="auto")`` to
enable non-Pauli feedback, then sample with ``clifft.sample``.

Clifford+T import
-----------------

The :mod:`graphqomb.stim_glue.clifft_importer` frontend extends the
Stim-import subset with ``T``, ``T_DAG`` and record-controlled single-qubit
Cliffords. It offers two ways to implement T gates.

* ``t_mode="measurement"`` uses XY-plane measurements at
  :math:`\pm\pi/4`, whose observables :math:`(X\pm Y)/\sqrt{2}` are Hermitian
  Cliffords. These are non-Pauli measurements. At export, ``clifft_compile``
  rotates by the negative measurement angle using T/T_DAG and measures X.
* ``t_mode="injection"`` uses Pauli measurements, scheduled magic resources,
  ZZ probes, and conditional S/S-dagger corrections. The exporter uses
  ``CS`` or ``CS_DAG`` with the reported probe record as the control.
  A flipped record selects the other branch. Preparation gates are
  returned separately and must be passed to ``clifft_compile``.

.. code-block:: python

   import clifft
   from graphqomb.stim_glue import clifft_file_to_pattern, clifft_compile

   imported = clifft_file_to_pattern("cultivation.stim", t_mode="injection")
   text = clifft_compile(
       imported.pattern, preparation_gates=imported.preparation_gates
   )
   program = clifft.compile(text, runtime_frame="auto")
   sample = clifft.sample(program, shots=4096, seed=17)

All four Clifford+T import functions accept
``optimize_wire_teleportations=True`` as in :doc:`importer`. The importer
cancels adjacent Hadamard teleportations after graph composition and
before T injection. For example, the final Hadamard of the T gadget can
cancel a following H while retaining the non-Pauli rotation. This option
defaults to ``False`` and is independent of ``merge_safe_ticks``. Rebuild
the schedule and re-evaluate noise on the shortened graph.

Write each T or feedback instruction on its own line, including inside REPEAT blocks.
Other Clifft extensions, such as arbitrary rotations, are not imported.
Source noise is removed by import. MBQC noise must be supplied separately
through ``noise_models``. T-basis readout rotations and record-controlled
corrections are ideal. Scheduled magic preparation gates run after
the reset and before any preparation noise. The injection scheduler orders
each ZZ probe before its magic X readout to avoid consuming all resources
at circuit start; this ordering does not change the ideal instrument.
For explicit scheduling, ``clifft_text_to_ir`` and ``clifft_file_to_ir``
follow the workflow in :doc:`importer`; ``ir.make_scheduler()`` includes
the probe-before-magic dependencies.
For a T-basis measurement, ``MeasureEvent.axis`` denotes the physical X
readout. BEFORE measurement noise acts before the ideal basis rotation;
measurement-flip noise acts on the resulting X record.

Clifft does not accept instruction tags on detectors or resets, so they are
omitted. Detector ``i`` corresponds to
``pattern.frame.parity_check_tags[i]``; for example, build a Clifft
post-selection mask with
``[int(tag == FLAG_DETECTOR_TAG) for tag in pattern.frame.parity_check_tags]``.

Importing Clifford feedforward
------------------------------

Prefix the canonical Stim name of a single-qubit Clifford with ``C`` and
give one or more record-qubit pairs. With ``rec[-1]``, the gate acts when
the most recent measurement reports 1. Use ``!rec[-1]`` to act when it
reports 0. In this example, the first measurement selects either S or its
inverse on qubit 1 and controls H on qubit 2.

.. code-block:: text

   RX 0 1 2
   M 0
   CS rec[-1] 1
   CS_DAG !rec[-1] 1
   CH rec[-1] 2
   MY 1
   M 2

When a correction can be deferred to a measurement or output, the importer
combines gates with the same control and target in circuit order. Pauli
factors go into ``xflow`` and ``zflow``, and the remaining Clifford goes into
``cflow``. For example, a conditional S can pass through a later CZ.

If corrections from two different records do not commute, the frame must
process their sources in gate order. The importer can enforce this order
when the second source has a fixed Pauli measurement P. Applying P to that
source conditioned on the first record adds a dependency and changes only
the phase of the measured branch. For instance, the exported circuit may
contain a conditional X immediately before an X measurement.

The importer plans local decompositions after expanding REPEAT and before
building the graph. For example, a conditional H followed by a CZ on its
target can require a local Clifford+T circuit with Pauli feedback. A
preceding wire teleportation can also require a local decomposition when
its X correction does not commute with the gate. Only the affected
occurrences consume additional T resources according to ``t_mode``.

The importer raises ``ValueError`` if the remaining corrections require
a cyclic source order, a new ordering constraint on an adaptive readout,
or an unsafe reordering with a wire byproduct. For example, the following
sequence would require each of the two records to precede the other.

.. code-block:: text

   M 0 1
   CX rec[-2] 2
   CS rec[-1] 2
   CX rec[-2] 2
   MY 2

The importer also rejects any remaining correction that would become
nonlocal across a CZ. Quantum-controlled S or H and record-controlled
multi-qubit operations remain unsupported.

Reimporting an exported circuit constructs a new schedule. Even if the T
count stays the same, scheduling many magic states at once can increase
Clifft's peak active width. To limit concurrent preparations, pass
``schedule_config=ScheduleConfig(Strategy.MINIMIZE_SPACE)`` to the pattern
importer. Both names are available from ``graphqomb.scheduler``.

Online decoding of Clifford feedforward
---------------------------------------

In fault-tolerant execution, a conditional Clifford is decided by a value
decoded online from the records measured before it, not by the raw record of
its cflow source: a wrong Clifford cannot be repaired by offline Pauli
decoding. For an external decoder, the ``fixed_controls`` option allows
sampling each branch separately.

1. For each value ``c`` of the source, compile with
   ``fixed_controls={source: c}``. Every correction event of the source is
   then applied unconditionally (``c=True``) or omitted (``c=False``), while
   the source is still measured and its record stays in the detectors.
2. Sample the same number of shots from each branch circuit.
3. Decode the control value from the records preceding the correction and
   keep the shots whose decoded value equals ``c``.

The branch circuits agree before the correction, so each branch keeps the
fraction of shots that the decoder sends into it, and the kept shots of all
branches together follow the online-decoded execution. This is exact
sampling, not physical post-selection; with ``k`` fixed sources it needs
``2**k`` circuits and keeps about ``2**-k`` of the shots. Decode the kept
shots of each branch with a detector error model of that branch, for example
from the Clifford circuit obtained by replacing non-stabilizer inputs with
stabilizer inputs that make the observable deterministic.

.. automodule:: graphqomb.stim_glue.clifft_compiler
   :members:
   :show-inheritance:

.. automodule:: graphqomb.stim_glue.clifft_importer
   :members:
   :show-inheritance:

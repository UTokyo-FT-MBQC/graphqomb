Round-preserving syndrome extraction
====================================

Use this pass when the resource graph must retain successive data chains and
measurement layers. It accepts a Stim circuit alone. It does not need a code
tableau, logical boundary, coordinate convention, or fixed data-qubit set.

.. code-block:: python

    import stim
    from graphqomb.stim_glue import rewrite_syndrome_rounds, stim_circuit_to_pattern

    source = stim.Circuit.from_file("experiment.stim")
    result = rewrite_syndrome_rounds(source.without_noise())
    imported = stim_circuit_to_pattern(result.circuit)

Noise removal is an explicit caller decision. This pass preserves the ideal
instrument, not a circuit-level noise model or fault-distance guarantee.

Contract and boundary policy
----------------------------

After expanding ``REPEAT``, the pass splits ``MR`` (also spelled ``MRZ``),
``MRX``, and ``MRY`` into a measurement and a reset on the same axis.
The measurement closes the current round and the reset can prepare the
probe for the next round. For example, the following circuit

.. code-block:: text

    R 2
    REPEAT 2 {
        CX 0 2 1 2
        MR 2
    }

becomes two successive ``MPP Z0*Z1`` measurements followed by ``R 2``,
with ``TICK`` instructions separating the measurements. The final reset
preserves the prepared state of qubit 2. Both halves keep the original
tag. A target inversion such as ``MR !2`` flips only the measurement record.

Resets are placed after the other readouts of the same group on disjoint
qubits, so tagged or mixed-axis probes can be extracted together. If the
same qubit is read again, its reset precedes that readout, even within
``MR 2 2``. This normalization also applies to windows that remain in gate form.

The pass collects the gates preceding each layer of ``M``, ``MX``, and
``MY`` readouts. One layer can contain several
instructions with different axes and tags. For example, ``M[a] 6`` followed
by ``M[b] 7`` exposes the same candidate probes as ``M 6 7``, and each
extracted product keeps its own tag. Record annotations between readouts
are remapped to their original outcomes.

A ``TICK`` after a readout starts a new layer, so terminal data readout can
be separated from syndrome readout. With ``interacting_probes=True``, the
probes of one window can be read in successive ticks. When a later tick
reads a probe prepared in the window, the consecutive readouts across ticks
are analyzed together first, and the layer alone if that group is rejected.
Otherwise the layer is analyzed first, and together with the readouts of
the later ticks if it is rejected.
A Pauli-target observable ends a readout group. Other record-producing
instructions (including ``MPP``, pair measurements, and ``MPAD``) and
the ``T`` and ``T_DAG`` transport gates flush the pending gates unchanged.
``rewritten_rounds`` counts accepted windows.

A layer is rewritten as a whole or, if it is rejected, in its leading part.
Data qubits that are reset in the window and read in the same layer, as in
a one-round experiment without that ``TICK``, are candidate probes too, and
the complete layer then fails. The default rule is retried on the readout
instructions before the first one whose candidate shares a gate with a
candidate read up to that instruction, and finally on the first readout
instruction alone. The remaining readouts are copied unchanged. For example,
after ``R 0 1 2 3 4`` and the ``CX`` gates of a repetition code, the readouts
``M[a] 3``, ``M[b] 4``, ``M 0 1 2`` become the two tagged products followed
by ``M 0 1 2``. Readouts of one instruction are not separated: ``M 3 4 0 1 2``
stays in gate form.

Candidate probes have an explicit reset inside the window, a measurement in
its readout group, and no further quantum use before another reset or circuit end.
They also share a gate with another qubit after their last reset in the
window. A gate before that reset, or a Pauli gate controlled by a
measurement record, does not count. A qubit that is reset and read without
such a gate, such as a reference qubit, is not a candidate. Its reset and
its readout are retained, wherever the readout is placed in the layer. For example, after ``R 6 7 8`` and ``CX`` gates from data qubits
onto qubits 6 and 7 only, the readouts ``M[a] 6``, ``M[b] 7``,
``M[reference] 8`` and the single instruction ``M 6 7 8`` both give the two
products followed by the readout of qubit 8.
All other coordinates are treated as arbitrary quantum inputs to the window.
The policy permits discarding the candidate probes' terminal states; it does
not infer a user's intended logical subsystem from detector annotations.

An accepted rewrite preserves the outcome-conditioned quantum map on every
remaining coordinate, together with every measurement record. In particular:

* Data preparation and readout remain actual operations.
* No known initial data stabilizer, detector parity, or previous-round outcome
  is used to delete a later check measurement.
* The same Pauli check in two rounds remains two MPP measurements.
* Native MPP instructions are retained, including their existing layer boundaries.
* ``M`` remains nondemolition. There is no ``M`` to ``MR`` replacement.
* Record-controlled Pauli gates are retained, with record references remapped.
  The ordinary graph importer lowers them into ``xflow``/``zflow``.
* Coordinate targets for eliminated probes are removed only when no operation
  or Pauli-target observable anywhere in the rewritten circuit references
  that qubit ID. IDs reused in retained lifetimes and originally coordinate-only
  wires keep their coordinates. This prevents eliminated probes from becoming
  isolated graph outputs. Record references and ``MPAD`` bits do not keep a
  quantum wire alive.

An arbitrary logical-channel compiler still requires logical boundary metadata.
This restricted pass instead exposes a structural, local discard policy. A
quantum output on an eliminated probe is explicitly outside its contract.

Constructive deletion rule
--------------------------

This section and the next describe the default rule. `Interacting probes`_
describes the windows that ``interacting_probes=True`` rewrites in addition.

The unitary body is factored algebraically as

.. math::

    U = L_A\,\Phi_A\,\left(\prod_a C_a(P_a)\right)V_D.

``V_D`` contains the retained data Clifford gates. ``L_A`` contains local probe
Cliffords. Each probe's interactions must share a single control axis in its
preparation coordinates. Moving data gates to ``V_D`` conjugates the accumulated
``P_a``. Exchanging controlled Paulis on different probes contributes a ``CZ``
to ``Phi_A`` when their data factors anticommute. Multiplying Pauli strings
retains their full complex phase, including minus signs.

The deletion rule applies when ``Phi_A`` cancels, each nontrivial ``P_a`` is
Hermitian, the final products commute, and each pulled-back readout matches
the prepared probe axis up to sign and is transverse to its control axis.
For each outcome its data Kraus operator is then the signed Pauli projector,
times the retained ``V_D``. The probe can be replaced by that MPP without any
channel-equivalence search. Probes are measured before any mixed data readout;
``record_map`` records the necessary permutation of source records. All
``DETECTOR``, ``OBSERVABLE_INCLUDE``, and feedback references are remapped.

The default rule does not call ``flow_generators`` or compare a candidate
channel against the source at runtime. Independent tests compare dense branch
Choi operators, including arbitrary data inputs, interleaved anticommuting
couplings, signed measurements, and residual quantum action.

Scope and retained blocks
-------------------------

Currently, probe interactions use ``CX``, ``CY``, or ``CZ`` with compatible
one-qubit Clifford frames. Under the default rule, probe-to-probe
interactions, changing control axes, uncancelled probe phases, trivial or
non-Hermitian data products, and a readout requiring a residual quantum
correction retain the original block.
Classical control inside a candidate window also retains that block. This
does not prevent the ordinary importer from handling the retained feedback.
Clifford feedforward is outside the supported scope.

For example, ``RX 1; CZ 1 0; S 1; MX 1`` is retained: its random outcome also
leaves ``S_DAG`` and a conditional ``Z`` on data. It cannot be replaced by just
a random bit. Special logical-Y transition windows may similarly stay in
gate form while ordinary extraction windows become MPPs.

This pass changes the implementation of measurements, not necessarily the
total number of graph vertices. The graph backend's MPP foliation may require
more vertices than its direct Clifford-gate construction. Compare complete
graph construction, not just the number of removed probe lifetimes.

The implementation flattens repeats, uses packed Stim Pauli strings per probe,
and checks pairwise commutation within each window. Its storage includes the
flattened input and output; it is not a bounded-memory streaming interface.

Interacting probes
------------------

``rewrite_syndrome_rounds(circuit, interacting_probes=True)`` also rewrites
windows whose probes interact with each other or change their control axis.
An example is superdense extraction, where the two probes of a plaquette
share a Bell pair and measure its X product and its Z product:

.. code-block:: python

    source = stim.Circuit("""
        RX 2
        R 3
        CX 2 3
        CX 0 2 1 3
        CX 2 0 3 1
        CX 2 3
        M 3
        MX 2
    """)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)

The result measures ``MPP Z0*Z1 X0*X1`` and then applies ``CX rec[-2] 1``.
The default rule keeps this window, because its probes interact.

For a hexagon, suppose the first probe touches 0, 1, 2 and the second
touches 3, 4, 5, alternating between probes. Reading probe 7 in Z and
then probe 6 in X in the following circuit gives two measurement records.

.. code-block:: python

    source = stim.Circuit("""
        RX 6
        R 7
        CX 6 7
        CX 0 6 3 7
        CX 1 6 4 7
        CX 2 6 5 7
        CX 6 0 7 3
        CX 6 1 7 4
        CX 6 2 7 5
        CX 6 7
        M 7
        MX 6
    """)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    imported = stim_circuit_to_pattern(result.circuit, order_mpp_legs=True)

Omitting ``TICK`` instructions, the rewritten circuit is

.. code-block:: text

    MPP Z0*Z3*Z1*Z4*Z2*Z5 X0*X3*X1*X4*X2*X5
    CX rec[-2] 3 rec[-2] 4 rec[-2] 5

The first record is the Z product. Its outcome controls the X correction
on qubits 3, 4 and 5. The second record is the X product. The importer
gives each product a separate ancilla by default. The rewriter does not
infer ancilla groups or recreate the shared Bell pair. To split the Z
product, label its readout ``M[gq1.path|6=0,2,4|7=1,3,5] 7``. The tag passes
to that product, assigning qubits 0, 1, 2 to one ancilla and 3, 4, 5 to
the other. A tag on ``MX 6`` would select a separate path for the X product.

The pass tries the independent-probe rule on the complete readout layer
first. If it fails, the pass uses ``stim.Circuit.flow_generators`` to analyze
the joint action on the probes and data:

* Leading data resets are emitted before the products. A reset instruction
  that prepares both data and probes is split by target. Probe preparations
  stay in the flow calculation, which treats the prepared data wires as
  arbitrary inputs. This also covers the first round of a memory experiment.
* Each probe record must measure a Pauli product of those inputs. The
  products are emitted before the remaining data operations.
* The remaining action must be the retained data operations followed by Pauli
  gates controlled by the probe records. These are emitted as
  record-controlled ``CX`` and ``CZ`` gates, which the importer lowers into
  ``xflow``/``zflow``.
* The rewrite is emitted only if ``stim.Circuit.has_all_flows`` confirms that
  its flow generators are flows of the source window and conversely. Both
  circuits then generate the same flow group, so the rewrite preserves the
  same instrument.

Every emitted ``MPP`` and every retained readout keeps the tag of the readout
instruction it comes from, as under the default rule.

If the flow analysis also rejects the layer, only the default rule is retried
on its leading readouts, as described in `Contract and boundary policy`_.
The flow analysis is not applied to a part of a layer, because it would turn
the probes left out of that part into data of the products.

A window outside this form is copied unchanged, and ``retained_reasons``
names the reason for a rejected candidate. A deterministic probe record or a
data reset later in the gate sequence can prevent the required factorization.

Target order
------------

The targets of each emitted ``MPP`` are listed in the order in which its
probe interacts with the data qubits, so ``R 4; CX 2 4; CX 0 4; CX 3 4;
CX 1 4; M 4`` becomes ``MPP Z2*Z0*Z3*Z1``. With ``interacting_probes=True``,
where several probes measure one product, the order is that in which the
data qubits first share a gate with any probe of the window. A factor that
only a data gate moved onto its qubit follows these in ascending qubit order.

The importer records target order in ``StimImportIR.mpp_legs``. Pass
``order_mpp_legs=True`` to ``stim_circuit_to_pattern`` or ``ir.make_scheduler()``
to order data legs on each ancilla. See :doc:`importer` for path tags.
The rewrite preserves the
ideal instrument of the window. It does not preserve the way a fault spreads
in the source extraction circuit, where the probe is a physical qubit.

Migration from the previous rewriter
-------------------------------------

The old ``rewrite_to_mpp`` API and its flow-generator-based contraction engine
have been removed. Use ``rewrite_syndrome_rounds(source).circuit`` as the
importer input. There is no ``foliation_circuit`` or global classical normal
form: the supported local rewrites retain the remaining quantum instrument,
and unsupported windows remain in gate form. If an application needs the
terminal states of candidate probes, import its original Stim circuit directly.

API
---

.. autofunction:: graphqomb.stim_glue.rewrite_syndrome_rounds

.. autoclass:: graphqomb.stim_glue.RoundRewriteResult
   :members:

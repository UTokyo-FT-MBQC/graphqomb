"""Stim interoperability for GraphQOMB.

Importing this package requires the optional ``stim`` dependency
(``pip install graphqomb[stim]``).

This package provides:

- `stim_compile`: Function to compile a pattern into Stim circuit text.
- `clifft_compile`: Function to compile a pattern into Clifft circuit text (``graphqomb[clifft]``).
- `clifft_text_to_pattern`, `clifft_file_to_pattern`: Clifford+T import with measurement or injection lowering.
- `clifft_text_to_ir`, `clifft_file_to_ir`: Clifford+T import before scheduling and lowering.
- `stim_circuit_to_ir`, `stim_text_to_ir`, `stim_file_to_ir`: Import a supported Stim circuit without scheduling.
- `stim_circuit_to_pattern`: Function to import a supported Stim circuit into a pattern.
- `stim_text_to_pattern`: Function to import supported Stim text into a pattern.
- `stim_file_to_pattern`: Function to import a supported Stim file into a pattern.
- `StimImportResult`: Result of importing a supported Stim circuit.
- `StimImportIR`: Graph, feedforward, source mappings, and injection measurement order before scheduling.
- `CAT_FLAG_TAG`: The detector tag of the flag checks added by ``mpp_ancilla="cat"``.
- `MppAncillaPath`: An open path of ancillas with ordered groups of MPP legs.
- `MppCatRing`: Cat nodes and connectors of a Pauli product imported with ``mpp_ancilla="cat"``.
- `transpile`: Function to transpile a Stim Clifford circuit into the Clifford J/CZ basis.
- `optimize_j_cz`: Function to remove redundant Clifford J and CZ gates.
- `STIM_GATE_J_ANGLES`: Mapping from single-qubit basis gates to J angles.
- `UnsupportedInstructionError`: Error for instructions outside the supported basis.
- `rewrite_syndrome_rounds`: Local MPP extraction preserving successive data instruments.
- `RoundRewriteResult`: Rewritten circuit, record permutation, and extraction statistics.
- `stabilizer_code_from_stim_text`: Function to build a stabilizer code from Stim MPP text.
- `stabilizer_code_from_stim_file`: Function to build a stabilizer code from a Stim file.
- `StimMppExtraction`: Stabilizer-code data extracted from Stim MPP products.
- `FLAG_DETECTOR_TAG`: The Stim instruction tag marking a post-selection flag detector.
- `flag_detector_indices`: Function to list the detector indices carrying a tag in a Stim circuit.
- `flag_postselection_mask`: Function to build a sinter post-selection mask from tagged detectors.
"""

from graphqomb.stim_glue._parse import StimMppExtraction
from graphqomb.stim_glue.clifft_compiler import clifft_compile
from graphqomb.stim_glue.clifft_importer import (
    clifft_file_to_ir,
    clifft_file_to_pattern,
    clifft_text_to_ir,
    clifft_text_to_pattern,
)
from graphqomb.stim_glue.compiler import stim_compile
from graphqomb.stim_glue.importer import (
    CAT_FLAG_TAG,
    MppAncillaPath,
    MppCatRing,
    StimImportIR,
    StimImportResult,
    stim_circuit_to_ir,
    stim_circuit_to_pattern,
    stim_file_to_ir,
    stim_file_to_pattern,
    stim_text_to_ir,
    stim_text_to_pattern,
)
from graphqomb.stim_glue.mpp import stabilizer_code_from_stim_file, stabilizer_code_from_stim_text
from graphqomb.stim_glue.postselect import FLAG_DETECTOR_TAG, flag_detector_indices, flag_postselection_mask
from graphqomb.stim_glue.round_rewriter import RoundRewriteResult, rewrite_syndrome_rounds
from graphqomb.stim_glue.transpiler import (
    STIM_GATE_J_ANGLES,
    UnsupportedInstructionError,
    optimize_j_cz,
    transpile,
)

__all__ = [
    "CAT_FLAG_TAG",
    "FLAG_DETECTOR_TAG",
    "STIM_GATE_J_ANGLES",
    "MppAncillaPath",
    "MppCatRing",
    "RoundRewriteResult",
    "StimImportIR",
    "StimImportResult",
    "StimMppExtraction",
    "UnsupportedInstructionError",
    "clifft_compile",
    "clifft_file_to_ir",
    "clifft_file_to_pattern",
    "clifft_text_to_ir",
    "clifft_text_to_pattern",
    "flag_detector_indices",
    "flag_postselection_mask",
    "optimize_j_cz",
    "rewrite_syndrome_rounds",
    "stabilizer_code_from_stim_file",
    "stabilizer_code_from_stim_text",
    "stim_circuit_to_ir",
    "stim_circuit_to_pattern",
    "stim_compile",
    "stim_file_to_ir",
    "stim_file_to_pattern",
    "stim_text_to_ir",
    "stim_text_to_pattern",
    "transpile",
]

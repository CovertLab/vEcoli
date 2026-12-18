"""
Protein-level gene knockouts and knockdowns.

Knocking out a gene sets the translation efficiency of every monomer encoded by
that gene to zero. Transcription of the gene's transcription units (and
therefore expression of any co-transcribed genes) is unchanged, which mimics an
in-frame deletion such as those in the Keio collection rather than a polar
insertion. Because initial protein counts are computed from translation
efficiencies (see
:py:func:`~ecoli.library.initial_conditions.initialize_protein_monomers`),
first-generation cells start without the protein and without any complexes that
contain it.

Partial knockdowns (e.g. to mimic CRISPRi) multiply translation efficiencies by
``factor`` instead. If ``shift_gen`` is given, the perturbation is applied only
from that generation on, so the protein made before the shift is diluted by
growth and division (a depletion time course).
"""

from typing import Any, TYPE_CHECKING

import numpy as np

from ecoli.variants.condition import apply_variant as condition_variant

if TYPE_CHECKING:
    from reconstruction.ecoli.simulation_data import SimulationDataEcoli


def get_monomer_indices(
    sim_data: "SimulationDataEcoli", genes: list[str]
) -> tuple[list[int], list[str]]:
    """
    Get indices in ``monomer_data`` of monomers encoded by the given genes.

    Args:
        sim_data: Simulation data
        genes: EcoCyc gene IDs (e.g. ``EG10001``) or gene symbols (e.g. ``alr``)

    Returns:
        Tuple of monomer indices and list of genes that encode no monomer
        (e.g. RNA genes or unknown names)
    """
    gene_data = sim_data.process.replication.gene_data
    cistron_by_gene = {}
    for name, symbol, cistron in zip(
        gene_data["name"], gene_data["symbol"], gene_data["cistron_id"]
    ):
        cistron_by_gene[str(name)] = str(cistron)
        cistron_by_gene[str(symbol)] = str(cistron)
    monomer_cistrons = np.array(
        [str(c) for c in sim_data.process.translation.monomer_data["cistron_id"]]
    )

    indices: list[int] = []
    missing: list[str] = []
    for gene in genes:
        cistron_id = cistron_by_gene.get(gene)
        idx = (
            np.where(monomer_cistrons == cistron_id)[0]
            if cistron_id is not None
            else []
        )
        if len(idx) == 0:
            missing.append(gene)
            continue
        indices.extend(int(i) for i in idx)
    return indices, missing


def scale_translation_efficiency(
    sim_data: "SimulationDataEcoli", monomer_indices: list[int], factor: float
):
    """Multiply translation efficiencies of the given monomers by ``factor``."""
    trl_eff = sim_data.process.translation.translation_efficiencies_by_monomer
    trl_eff[monomer_indices] = trl_eff[monomer_indices] * factor


def get_tu_indices(sim_data: "SimulationDataEcoli", genes: list[str]) -> list[int]:
    """Get indices in ``rna_data`` of every transcription unit containing the genes."""
    gene_data = sim_data.process.replication.gene_data
    cistron_by_gene = {}
    for name, symbol, cistron in zip(
        gene_data["name"], gene_data["symbol"], gene_data["cistron_id"]
    ):
        cistron_by_gene[str(name)] = str(cistron)
        cistron_by_gene[str(symbol)] = str(cistron)
    transcription = sim_data.process.transcription
    mapping = transcription.cistron_tu_mapping_matrix.tocsr()
    tu_indices: set[int] = set()
    for gene in genes:
        cistron_id = cistron_by_gene.get(gene)
        if cistron_id is None:
            raise ValueError(f"Unknown gene: {gene}")
        cistron_idx = transcription._cistron_id_to_index[cistron_id]
        tu_indices |= set(mapping[cistron_idx].indices.tolist())
    return sorted(tu_indices)


def scale_tu_synthesis(
    sim_data: "SimulationDataEcoli", tu_indices: list[int], factor: float
):
    """
    Multiply every synthesis parameter of the given transcription units by
    ``factor`` (CRISPRi-like, polar knockdown that keeps regulation intact):
    condition synthesis probabilities and expression, ppGpp-free and
    ppGpp-bound expression, regulatory basal probability, TF delta
    probabilities, and attenuation adjustments.
    """
    transcription = sim_data.process.transcription
    regulation = sim_data.process.transcription_regulation
    idx = np.array(tu_indices, dtype=int)
    for synth_prob in transcription.rna_synth_prob.values():
        synth_prob[idx] *= factor
    for exp in transcription.rna_expression.values():
        exp[idx] *= factor
    transcription.exp_free[idx] *= factor
    transcription.exp_ppgpp[idx] *= factor
    regulation.basal_prob[idx] *= factor
    delta_mask = np.isin(np.asarray(regulation.delta_prob["deltaI"]), idx)
    regulation.delta_prob["deltaV"] = np.asarray(
        regulation.delta_prob["deltaV"], dtype=float
    )
    regulation.delta_prob["deltaV"][delta_mask] *= factor
    att_mask = np.isin(transcription.attenuated_rna_indices, idx)
    if att_mask.any():
        transcription.attenuation_basal_prob_adjustments[att_mask] *= factor


def apply_variant(
    sim_data: "SimulationDataEcoli", params: dict[str, Any]
) -> "SimulationDataEcoli":
    """
    Knock out or knock down one or more genes at the protein level.

    Args:
        sim_data: Simulation data to modify
        params: Parameter dictionary of the following format::

            {
                # Gene symbols or EcoCyc gene IDs to perturb together
                # (a single string is also accepted)
                "genes": list[str],
                # Optional: multiply translation efficiency by this factor
                # (default 0, a full knockout)
                "factor": float,
                # Optional: "translation" (default; non-polar, protein-level,
                # like an in-frame deletion) or "transcription_unit" (scale
                # synthesis of every TU containing the gene; polar, like CRISPRi)
                "mode": str,
                # Optional: first generation to apply the perturbation
                # (default 1, i.e. from the start of the lineage)
                "shift_gen": int,
                # Optional environmental condition: "basal", "with_aa",
                # "acetate", "succinate", "no_oxygen"
                "condition": str,
            }

    Returns:
        Simulation data with the following attributes modified::

            sim_data.process.translation.translation_efficiencies_by_monomer
                (mode "translation")
            TU synthesis parameters, see :py:func:`scale_tu_synthesis`
                (mode "transcription_unit")
            sim_data.condition (if condition given)
            sim_data.external_state.current_timeline_id (if condition given)
            sim_data.internal_shift_dict (if shift_gen > 1)
    """
    if "condition" in params:
        sim_data = condition_variant(sim_data, params)

    genes = params["genes"]
    if isinstance(genes, str):
        genes = [genes]
    factor = float(params.get("factor", 0.0))
    shift_gen = int(params.get("shift_gen", 1))
    mode = params.get("mode", "translation")
    if mode == "translation":
        indices, missing = get_monomer_indices(sim_data, genes)
        if missing:
            raise ValueError(f"No monomers found for genes: {missing}")
        func = scale_translation_efficiency
    elif mode == "transcription_unit":
        indices = get_tu_indices(sim_data, genes)
        func = scale_tu_synthesis
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if shift_gen <= 1:
        func(sim_data, indices, factor)
    else:
        sim_data.internal_shift_dict = {  # type: ignore[attr-defined]
            shift_gen: (func, (indices, factor))
        }
    return sim_data

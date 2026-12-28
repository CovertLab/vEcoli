"""
SimulationData for translation process
"""

import numpy as np

from .replication import MAX_TIMESTEP
from .transcription import RNA_SEQ_ANALYSIS

from wholecell.utils import data, units
from wholecell.utils.unit_struct_array import UnitStructArray
from wholecell.utils.polymerize import polymerize
from wholecell.utils.random import make_elongation_rates

# Below this many measured translation efficiencies with a matching mRNA
# abundance, fall back to filling every gap with their unconditional mean
MIN_GENES_FOR_TRL_EFF_FIT = 100


class Translation(object):
    """Translation"""

    def __init__(self, raw_data, sim_data):
        self.next_aa_pad = (
            1  # Need an extra amino acid in sequences lengths to find next one
        )

        self._build_monomer_data(raw_data, sim_data)
        self._build_translation(raw_data, sim_data)
        self._build_translation_efficiency(raw_data, sim_data)
        self._build_elongation_rates(raw_data, sim_data)

    def __getstate__(self):
        """Return the state to pickle with translationSequences removed and
        only storing data from translationSequences with pad values stripped.
        """

        state = data.dissoc_strict(self.__dict__, ("translation_sequences",))
        state["sequences"] = np.array(
            [seq[seq != polymerize.PAD_VALUE] for seq in self.translation_sequences],
            dtype=object,
        )
        state["sequence_shape"] = self.translation_sequences.shape
        return state

    def __setstate__(self, state):
        """Restore translationSequences and remove processed versions of the data."""
        sequences = state.pop("sequences")
        sequence_shape = state.pop("sequence_shape")
        self.__dict__.update(state)

        self.translation_sequences = np.full(
            sequence_shape, polymerize.PAD_VALUE, dtype=np.int8
        )
        for i, seq in enumerate(sequences):
            self.translation_sequences[i, : len(seq)] = seq

    def _build_monomer_data(self, raw_data, sim_data):
        # Get set of all cistrons IDs with an associated gene and right and left
        # end positions
        rna_id_to_gene_id = {gene["rna_ids"][0]: gene["id"] for gene in raw_data.genes}
        gene_id_to_left_end_pos = {
            gene["id"]: gene["left_end_pos"] for gene in raw_data.genes
        }
        gene_id_to_right_end_pos = {
            gene["id"]: gene["right_end_pos"] for gene in raw_data.genes
        }

        all_mRNA_cistrons = {
            rna["id"]
            for rna in raw_data.rnas
            if rna["id"] in rna_id_to_gene_id
            and gene_id_to_left_end_pos[rna_id_to_gene_id[rna["id"]]] is not None
            and gene_id_to_right_end_pos[rna_id_to_gene_id[rna["id"]]] is not None
            and rna["type"] == "mRNA"
        }

        # Get mappings from monomer IDs to cistron IDs
        # TODO (ggsun): Handle cistrons with two or more associated proteins
        monomer_id_to_cistron_id = {
            rna["monomer_ids"][0]: rna["id"]
            for rna in raw_data.rnas
            if len(rna["monomer_ids"]) > 0
        }

        # Select proteins with valid sequences and mappings to valid mRNAs
        all_proteins = []
        for protein in raw_data.proteins:
            if sim_data.getter.is_valid_molecule(protein["id"]):
                try:
                    rna_id = monomer_id_to_cistron_id[protein["id"]]
                except KeyError:
                    continue
                if rna_id in all_mRNA_cistrons:
                    all_proteins.append(protein)

        # Get protein IDs with compartments
        protein_ids = [protein["id"] for protein in all_proteins]
        protein_compartments = sim_data.getter.get_compartments(protein_ids)
        assert all([len(loc) == 1 for loc in protein_compartments])
        protein_ids_with_compartments = [
            f"{protein_id}[{loc[0]}]"
            for (protein_id, loc) in zip(protein_ids, protein_compartments)
        ]
        n_proteins = len(protein_ids)

        # Get cistron IDs associated to each monomer
        cistron_ids = [
            monomer_id_to_cistron_id[protein["id"]] for protein in all_proteins
        ]

        # Get lengths and amino acids counts of each protein
        protein_seqs = sim_data.getter.get_sequences(protein_ids)
        lengths = [len(seq) for seq in protein_seqs]
        aa_counts = [
            [seq.count(aa) for aa in sim_data.amino_acid_code_to_id_ordered.keys()]
            for seq in protein_seqs
        ]
        n_amino_acids = len(sim_data.amino_acid_code_to_id_ordered)

        # Get molecular weights
        mws = sim_data.getter.get_masses(protein_ids).asNumber(units.g / units.mol)

        # Calculate degradation rates based on the N-rule (Tobias et al. 1991)
        deg_rate_units = 1 / units.s
        n_end_rule_deg_rates = {
            row["aa_code"]: (np.log(2) / (row["half life"])).asNumber(deg_rate_units)
            for row in raw_data.protein_half_lives_n_end_rule
        }

        # Get degradation rates from measured data (Macklin et al. 2020)
        measured_deg_rates = {
            p["id"]: (np.log(2) / p["half life"]).asNumber(deg_rate_units)
            for p in raw_data.protein_half_lives_measured
        }

        # Get degradation rates from pulsed-SILAC data (Nagar et al. 2021)
        pulsed_silac_deg_rates = {
            p["id"]: (np.log(2) / p["half_life"]).asNumber(deg_rate_units)
            for p in raw_data.protein_half_lives_pulsed_silac
        }

        # Get degradation rate for MurD from carbon-limited data (Gupta et al. 2024)
        modified_deg_rates = {
            p["id"]: (np.log(2) / p["half life"]).asNumber(deg_rate_units)
            for p in raw_data.protein_half_lives_modified
        }

        # With directional mRNA decay, use only measured rates (Macklin et al.
        # 2020) and the N-end rule. The MurD override only protected MurD from
        # its unstable pulsed-SILAC value, so both are dropped together.
        if getattr(raw_data, "directional_mrna_decay", False):
            pulsed_silac_deg_rates = {}
            modified_deg_rates = {}

        deg_rate = np.zeros(len(all_proteins))
        for i, protein in enumerate(all_proteins):
            # Note: modified_deg_rates is used to override the
            # pulsed_silac_deg_rate for MurD. Do not change order of
            # degradation rate selection without intention, as this may result
            # in MurD being reassigned to an unstable half-life value.
            if protein["id"] in modified_deg_rates:
                deg_rate[i] = modified_deg_rates[protein["id"]]
            # Use measured degradation rates if available:
            elif protein["id"] in measured_deg_rates:
                deg_rate[i] = measured_deg_rates[protein["id"]]
            # Use pulsed-SILAC degradation rates if available:
            elif protein["id"] in pulsed_silac_deg_rates:
                deg_rate[i] = pulsed_silac_deg_rates[protein["id"]]
            # If measured rates are unavailable, use N-end rule:
            else:
                seq = protein["seq"]
                assert (
                    seq[0] == "M"
                )  # All protein sequences should start with methionine

                # Set N-end residue as second amino acid if initial methionine
                # is cleaved
                n_end_residue = seq[protein["cleavage_of_initial_methionine"]]
                deg_rate[i] = n_end_rule_deg_rates[n_end_residue]

        max_protein_id_length = max(
            len(protein_id) for protein_id in protein_ids_with_compartments
        )
        max_cistron_id_length = max(len(cistron_id) for cistron_id in cistron_ids)
        monomer_data = np.zeros(
            n_proteins,
            dtype=[
                ("id", "U{}".format(max_protein_id_length)),
                ("cistron_id", "U{}".format(max_cistron_id_length)),
                ("deg_rate", "f8"),
                ("length", "i8"),
                ("aa_counts", "{}i8".format(n_amino_acids)),
                ("mw", "f8"),
            ],
        )

        monomer_data["id"] = protein_ids_with_compartments
        monomer_data["cistron_id"] = cistron_ids
        monomer_data["deg_rate"] = deg_rate
        monomer_data["length"] = lengths
        monomer_data["aa_counts"] = aa_counts
        monomer_data["mw"] = mws

        field_units = {
            "id": None,
            "cistron_id": None,
            "deg_rate": deg_rate_units,
            "length": units.aa,
            "aa_counts": units.aa,
            "mw": units.g / units.mol,
        }

        self.monomer_data = UnitStructArray(monomer_data, field_units)
        self.n_monomers = len(self.monomer_data)

    def _build_translation(self, raw_data, sim_data):
        sequences = sim_data.getter.get_sequences(
            [protein_id[:-3] for protein_id in self.monomer_data["id"]]
        )

        max_len = (
            np.int64(
                self.monomer_data["length"].asNumber().max()
                # Add buffer to account for elongation by max timestep
                + MAX_TIMESTEP
                * sim_data.constants.ribosome_elongation_rate_max.asNumber(
                    units.aa / units.s
                )
            )
            + self.next_aa_pad
        )

        self.translation_sequences = np.full(
            (len(sequences), max_len), polymerize.PAD_VALUE, dtype=np.int8
        )
        aa_ids_single_letter = sim_data.amino_acid_code_to_id_ordered.keys()
        aaMapping = {aa: i for i, aa in enumerate(aa_ids_single_letter)}
        for i, sequence in enumerate(sequences):
            for j, letter in enumerate(sequence):
                self.translation_sequences[i, j] = aaMapping[letter]

        aaIDs = list(sim_data.amino_acid_code_to_id_ordered.values())

        self.translation_monomer_weights = (
            (
                sim_data.getter.get_masses(aaIDs)
                - sim_data.getter.get_masses([sim_data.molecule_ids.water])
            )
            / sim_data.constants.n_avogadro
        ).asNumber(units.fg)
        self.translation_end_weight = (
            sim_data.getter.get_masses([sim_data.molecule_ids.water])
            / sim_data.constants.n_avogadro
        ).asNumber(units.fg)

        # Load active ribosome footprint on RNA
        molecule_id_to_footprint_sizes = {
            row["molecule_id"]: row["footprint_size"]
            for row in raw_data.footprint_sizes
        }
        try:
            self.active_ribosome_footprint_size = molecule_id_to_footprint_sizes[
                "active_ribosome"
            ]
        except KeyError:
            raise ValueError("RNA footprint size for ribosomes not found.")

    def _build_translation_efficiency(self, raw_data, sim_data):
        monomer_ids = [protein_id[:-3] for protein_id in self.monomer_data["id"]]

        # Get mappings from monomer IDs to gene IDs
        monomer_id_to_rna_id = {
            rna["monomer_ids"][0]: rna["id"]
            for rna in raw_data.rnas
            if len(rna["monomer_ids"]) > 0
        }
        rna_id_to_gene_id = {gene["rna_ids"][0]: gene["id"] for gene in raw_data.genes}
        monomer_id_to_gene_id = {
            monomer_id: rna_id_to_gene_id[monomer_id_to_rna_id[monomer_id]]
            for monomer_id in monomer_ids
        }

        # Get mappings from gene IDs to translation efficiencies
        gene_id_to_trl_eff = {
            x["geneId"]: x["translationEfficiency"]
            for x in raw_data.translation_efficiency
            if isinstance(x["translationEfficiency"], float)
        }

        trl_effs = []
        for monomer_id in monomer_ids:
            gene_id = monomer_id_to_gene_id[monomer_id]

            if gene_id in gene_id_to_trl_eff:
                trl_effs.append(gene_id_to_trl_eff[gene_id])
            else:
                trl_effs.append(np.nan)

        self.translation_efficiencies_by_monomer = np.array(trl_effs)
        self._fill_missing_translation_efficiencies(
            raw_data, sim_data, monomer_ids, monomer_id_to_gene_id
        )

    def _fill_missing_translation_efficiencies(
        self, raw_data, sim_data, monomer_ids, monomer_id_to_gene_id
    ):
        """Fill in the translation efficiencies that Li et al. 2014 does not
        measure, in place in ``translation_efficiencies_by_monomer``.

        About 45% of monomers have no measurement, and they are not a random
        sample: Li et al. report NA when a gene has too few reads, so the gap is
        concentrated in the low-expression genes (97% of the lowest expression
        quintile). Measured efficiency rises with mRNA abundance (Spearman 0.37),
        so filling every gap with the population mean overestimates almost every
        gene that receives it, by roughly 1.7x for a typical one.

        Instead, fit measured efficiency against mRNA abundance and read the fill
        off that trend. The fit is a Gamma GLM with a log link, which models the
        conditional arithmetic mean of the efficiency directly: translation
        efficiency multiplies mRNA counts to set the initiation probability, so
        the summary that preserves a group of genes' total output is the
        arithmetic mean. Least squares on log efficiency would instead give the
        geometric mean, about 1.37x lower here. Coefficients are fit at build
        time rather than hardcoded so that they follow the flat files.

        Genes with no RNA-seq measurement, or an abundance of zero, keep the
        unconditional mean of the measured efficiencies: nothing is known about
        their abundance, so the trend has nothing to say about them.

        Args:
            raw_data: knowledge base, for the RNA-seq abundance table
            sim_data: simulation data, for ``basal_expression_condition``
            monomer_ids: monomer IDs, in the order of
                ``translation_efficiencies_by_monomer``
            monomer_id_to_gene_id: mapping from monomer ID to gene ID
        """
        import statsmodels.api as sm

        trl_effs = self.translation_efficiencies_by_monomer
        missing = np.isnan(trl_effs)
        if not missing.any():
            return
        # Computed before any filling, so the fallback stays the mean of the
        # measured values alone
        mean_trl_eff = np.nanmean(trl_effs)

        gene_id_to_tpm = {
            x["Gene"]: x[sim_data.basal_expression_condition]
            for x in getattr(raw_data.rna_seq_data, f"rnaseq_{RNA_SEQ_ANALYSIS}_mean")
        }
        tpm = np.array(
            [
                gene_id_to_tpm.get(monomer_id_to_gene_id[monomer_id], np.nan)
                for monomer_id in monomer_ids
            ],
            dtype=np.float64,
        )
        has_tpm = np.isfinite(tpm) & (tpm > 0)

        fit_from = has_tpm & ~missing
        fill_to = has_tpm & missing
        if fit_from.sum() >= MIN_GENES_FOR_TRL_EFF_FIT and fill_to.any():
            log_tpm = np.log10(tpm, where=has_tpm, out=np.zeros_like(tpm))
            fit = sm.GLM(
                trl_effs[fit_from],
                sm.add_constant(log_tpm[fit_from]),
                family=sm.families.Gamma(sm.families.links.Log()),
            ).fit()
            intercept, slope = fit.params
            trl_effs[fill_to] = np.exp(intercept + slope * log_tpm[fill_to])

        # No usable abundance, or too few measurements to fit
        trl_effs[np.isnan(trl_effs)] = mean_trl_eff

    def _build_elongation_rates(self, raw_data, sim_data):
        protein_ids = self.monomer_data["id"]
        ribosomal_protein_ids = sim_data.molecule_groups.ribosomal_proteins

        protein_indexes = {protein: index for index, protein in enumerate(protein_ids)}

        ribosomal_proteins = {
            rprotein: protein_indexes.get(rprotein, -1)
            for rprotein in ribosomal_protein_ids
        }

        self.ribosomal_protein_indexes = np.array(
            [index for index in sorted(ribosomal_proteins.values()) if index >= 0],
            dtype=np.int64,
        )

        self.basal_elongation_rate = (
            sim_data.constants.ribosome_elongation_rate_basal.asNumber(
                units.aa / units.s
            )
        )
        self.max_elongation_rate = (
            sim_data.constants.ribosome_elongation_rate_max.asNumber(units.aa / units.s)
        )
        self.elongation_rates = np.full(
            self.n_monomers, self.basal_elongation_rate, dtype=np.int64
        )

        self.elongation_rates[self.ribosomal_protein_indexes] = self.max_elongation_rate

    def make_elongation_rates(self, random, base, time_step, variable_elongation=False):
        return make_elongation_rates(
            random,
            self.n_monomers,
            base,
            self.ribosomal_protein_indexes,
            self.max_elongation_rate,
            time_step,
            variable_elongation,
        )

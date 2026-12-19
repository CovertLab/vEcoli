---
name: rich-medium-runs
description: Run vEcoli in minimal (M9 glucose) and rich (M9 glucose + amino acids) medium with the rich condition driven by the lab's bulk RNA-seq (GSE85472), with or without directional mRNA decay + keep-mRNAs-with-active-ribosomes. Use when someone asks to run the rich-medium / bulk-data / data-driven-condition simulations, or to compare them.
---

# Rich-medium runs driven by bulk RNA-seq

This file is for lab members (and their Claude Code) who want to run the rich-medium
simulations. It is also plain Markdown, so you can follow it by hand.

## What these runs are

The standard model reaches rich medium through ppGpp and transcription-factor rules that
were fit to minimal-medium data. Here the ParCa instead reads the lab's own bulk RNA-seq
for both media (Macklin et al. 2020, GEO GSE85472, already in the repo) and sets each
gene's rich-medium transcription directly from the measured rich/minimal fold change.

| Dataset ID | Medium | File |
|---|---|---|
| `ref_0001` | M9 + 0.4% glucose | `reconstruction/ecoli/experimental_data/rnaseq/ref_0001.tsv` |
| `ref_0002` | same + 5X Supplement EZ amino acids (model condition `with_aa`) | `.../ref_0002.tsv` |

There are two setups. Each runs both media, 3 seeds each.

| Config | What it adds | Generations | Use it for |
|---|---|---|---|
| `configs/rich_bulk.json` | Bulk data drives the rich condition | 6 | The baseline result (generations 2–4 are the cleanest) |
| `configs/rich_bulk_dirdecay.json` | Also turns on `directional_mrna_decay` (with its ParCa refit) and `keep_mrnas_with_active_ribosomes` | 8 | Longer lineages: fixes the rich-medium RNA-polymerase drift |

Both configs set `ppgpp_regulation: false`, `trna_charging: false` and
`condition_synth_prob: true`. These are required: in this mode, transcription comes from
the measured data, not from ppGpp or TF rules. They also set
`mechanistic_aa_transport: false`: with charging off, the default (`true`) pins the uptake of
every amino acid in the medium to zero, so rich-medium cells would make all 20 from glucose
and NH4 (see issue #456).

## Getting the code

The code is on the `data-driven-conditions` branch of CovertLab/vEcoli, not on master.

```bash
git clone https://github.com/CovertLab/vEcoli.git   # or: git fetch, in an existing clone
cd vEcoli
git checkout data-driven-conditions
uv sync --frozen --extra dev
```

You also need `nextflow` on your PATH and a `.env` file at the repo root. Follow the
README's installation section, and check your setup with
`uv run --env-file .env runscripts/workflow.py --config configs/test_installation.json`.

## Running

Each command runs the ParCa (with the bulk data) and then all of the simulations and
analyses:

```bash
uv run --env-file .env runscripts/workflow.py --config configs/rich_bulk.json
uv run --env-file .env runscripts/workflow.py --config configs/rich_bulk_dirdecay.json
```

Timing on an 8-core laptop:
- ParCa: about 6 min (`rich_bulk`) or 9 min (`rich_bulk_dirdecay`)
- simulations: about 1 h (`rich_bulk`) or 1.5 h (`rich_bulk_dirdecay`)

Runs go faster if you raise `parca_options.cpus` (default 4) in a copy of the config.

To save time on a rerun, point `sim_data_path` at an existing ParCa output instead of
`null`: `out/<experiment_id>/parca/kb/simData.cPickle`. Do **not** reuse a sim_data
between the two setups. `rich_bulk_dirdecay` needs its own ParCa, because
`directional_mrna_decay` changes the fit.

If you want only one medium, edit `variants.condition.condition.value`.

## Where the output goes

Output goes to `out/<experiment_id>/`:
- `history/`: Parquet output for each timestep, read with DuckDB through `ecoli/library/parquet_emitter.py`
- `analyses/`: plots, including `multiseed/doubling_time_trajectories` (doubling time per generation and seed)
- `parca/kb/simData.cPickle`: the fitted sim_data
- `nextflow/<id>_report.html`: timing and failures

Variant numbering: because `skip_baseline` is true, **variant 1 = minimal (`basal`)
and variant 2 = rich (`with_aa`)**.

Useful columns:
- `listeners__mass__dry_mass`
- `listeners__mass__cell_mass`
- `listeners__rna_counts__mRNA_counts` (per gene; IDs come from sim_data)
- `listeners__unique_molecule_counts__active_RNAP`

## What to expect

These numbers are the means over 3 seeds from our runs. Use them to check that your run worked.

| | Minimal | Rich |
|---|---|---|
| `rich_bulk`: division interval / mass doubling, gens 4–6 | ~42 / 44 min | ~24 / 26 min |
| `rich_bulk`: total RNAP per fg, rich, gen 1 → 6 | | 11.4 → 7.0 (drifts down) |
| `rich_bulk_dirdecay`: division interval / mass doubling, gens 3–8 | ~43 / 43 min, steady | ~24 / 24 min, steady |
| `rich_bulk_dirdecay`: total RNAP per fg, gens 3–8 | ~6.8–7.2, steady | ~8.9–9.5, steady |

Expression agreement in `rich_bulk`, generations 2–4:
- Simulated vs bulk rich/minimal log2 fold change: Spearman 0.82.
- 97% of the 380 bulk-DE genes shift in the right direction.

The original model (no rich bulk input) gives 0.09 and 64%.

## Caveats (read before interpreting results)

1. **ppGpp and tRNA charging are off.** These runs show what the measured expression does
   to the cell, not how the cell reaches that expression. Don't use them to study
   regulation.
2. **The bulk rich medium is not the single-cell rich medium.** Bulk: M9 + amino acids.
   Single-cell: MOPS EZ Rich, which adds Fe, nucleobases and vitamins and has low
   sulfate. The Fur, CysB, pyrimidine and NtrC genes go opposite ways in the two
   experiments for medium reasons, not model reasons.
3. **The single-cell RNA-seq is held out.** It was never used as ParCa input. Keep it
   that way, so any comparison to it stays a fair test.
4. **`rich_bulk` drifts in rich medium after ~3 generations.** RNA polymerase per fg
   falls, and growth slows. The limiting subunit is β′ (rpoC, last gene of its operon).
   Use generations 2–4, or use `rich_bulk_dirdecay`.
5. **`rich_bulk_dirdecay` caveats:**
   - In minimal medium, RNAP per fg settles lower than in the default run (~7 vs ~8.5) but
     stays steady, and growth is unchanged.
   - Its ParCa refit also brings other corrections from PR #454, so the fix isn't yet
     attributed to the decay mechanism alone.
   - `keep_mrnas_with_active_ribosomes` *without* the refit did not fix the drift.
6. **Low-expression genes are noisy.** In the single-cell data, the median gene has
   <0.01 UMI per cell. In the simulations, genes below ~0.1 mRNA per cell are also
   noisy. Compare well-measured genes, or pool by regulon or category.

## Questions

Analysis scripts from the original study are not in the repo. If you want to reproduce
the comparison figures, ask whoever pointed you here.

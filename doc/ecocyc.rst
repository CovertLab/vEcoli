===============
Updating EcoCyc
===============

Much of the raw data used by the ParCa comes from `EcoCyc <https://ecocyc.org/>`_,
SRI International's curated database of *E. coli* K-12 MG1655. Eleven flat files under
``reconstruction/ecoli/flat`` are exported directly from EcoCyc and should be
refreshed whenever a new EcoCyc release comes out:

- ``complexation_reactions.tsv``
- ``dna_sites.tsv``
- ``equilibrium_reactions.tsv``
- ``genes.tsv``
- ``metabolic_reactions.tsv``
- ``metabolites.tsv``
- ``proteins.tsv``
- ``rnas.tsv``
- ``transcription_units.tsv``
- ``trna_charging_reactions.tsv``
- ``gene_fragments.tsv``

Each file starts with a header recording the EcoCyc version and export date
(``# Version: 29.1``). Every other file in ``reconstruction/ecoli/flat`` is curated
by hand and is **not** overwritten by the update.

.. note::
   EcoCyc releases are listed on the `EcoCyc release notes
   <https://ecocyc.org/release-notes.shtml>`_ page. Use a separate branch and pull
   request for each update so that the data change can be reviewed on its own.

Credentials
===========

The BioCyc web services require you to log in with a BioCyc account. Requests
without a login get an HTTP 403 response with a browser check page. Create a free
account at `biocyc.org <https://biocyc.org/>`_, or use the lab's subscription
account, and export your credentials as environment variables:

.. code-block:: bash

   export BIOCYC_EMAIL="you@example.com"
   read -s BIOCYC_PASSWORD && export BIOCYC_PASSWORD

``read -s`` keeps the password out of your shell history. To pull files from SRI's
preview server (``--preview``, for EcoCyc data that has not been released yet),
set ``BIOCYC_PREVIEW_USER`` and ``BIOCYC_PREVIEW_PASSWORD`` instead. SRI provides
these on request. **Never commit any of these credentials.**

Update procedure
================

1. **Create a branch** from the latest ``master``:

   .. code-block:: bash

      git checkout master && git pull
      git checkout -b ecocyc-<version>

2. **Download the latest files** with
   :py:mod:`~reconstruction.ecoli.scripts.update_biocyc_files`:

   .. code-block:: bash

      uv run reconstruction/ecoli/scripts/update_biocyc_files.py

   The script logs in, downloads all eleven files, and checks that each one is an
   EcoCyc export from the same version. It writes the files only if every
   download succeeds, so a failure part way through never leaves a mix of
   versions behind. Add ``--preview`` to use the preview server.

3. **Review the diff.** ``git diff --stat reconstruction/ecoli/flat`` gives a quick
   overview. Look out for:

   - IDs that were **renamed or removed** (metabolites, proteins, complexes,
     reactions). Hand-curated flat files and Python code refer to EcoCyc IDs
     directly, so these are the most common cause of failures.
   - **Compartment changes**, such as a protein moving from ``[i]`` to ``[p]``,
     or a new compartment code.
   - Reactions that were removed from EcoCyc but that the model needs.

4. **Run the ParCa** and fix any errors (see `Common fixes`_):

   .. code-block:: bash

      uv run --env-file .env runscripts/parca.py --config configs/gha_pytest.json

   To iterate faster, save intermediates once with ``--save-intermediates`` and
   then restart from the failing step with ``--load-intermediate <function_name>``.
   ``--debug-parca`` fits only a subset of transcription factors.

5. **Check hard-coded molecule IDs.** Code, configs and tests refer to bulk
   molecules by ID and compartment (e.g. ``"CPLX0-7717[i]"``). These break
   silently in the ParCa and only fail when a simulation or test runs. EcoCyc
   often moves proteins between compartments (``[p]`` periplasm, ``[i]`` inner
   membrane, ``[o]`` outer membrane, ``[m]`` cell envelope, ...). Find every
   stale reference with
   :py:mod:`~reconstruction.ecoli.scripts.check_molecule_ids`, passing the new
   ``simData.cPickle`` and, optionally, one built from ``master`` so that only
   IDs broken by the update are reported:

   .. code-block:: bash

      uv run reconstruction/ecoli/scripts/check_molecule_ids.py \
          out/kb/simData.cPickle /path/to/master/out/kb/simData.cPickle

   When only the compartment changed, the script suggests the new ID (for
   example ``CPLX0-7717[p] (now CPLX0-7717[i]?)``). Check that the new
   compartment makes biological sense, then update every reference, including
   ``configs/*.json``, analysis scripts, comments, and the column headers of
   CSV/TSV files under ``data/`` (e.g. the cell wall test rig timeline in
   ``data/cell_wall/``), which the script also checks.

6. **Regenerate the saved simulation states.** Several tests start from states
   saved in ``data/``, most importantly ``data/vivecoli_t<time>.json``: the
   last timestep of seed 0's first generation before it divides, used by the
   division tests. A saved state only contains the bulk molecules that existed
   when it was saved, so tests fail with ``ValueError: Names not found in
   bulk_names: [...]`` once an update adds molecules. To regenerate it:

   a. Find ``<T>``, the **last timestep before division** of the first
      generation for seed 0. After running the two-generation workflow (step 7),
      query its output:

      .. code-block:: bash

         uv run python -c "import duckdb; print(duckdb.sql(\"select lineage_seed, generation, max(time) from read_parquet('out/two_generations/history/**/*.pq', hive_partitioning=true) group by all order by all\"))"

      ``<T>`` is ``max(time)`` for ``lineage_seed = 0, generation = 1``.

      .. warning::
         The state must be saved at exactly this timestep, so that division
         happens on the **first** timestep after loading it.
         ``test_division`` compares the mother's last emit with the two
         daughters' first emit, and other tests read processes that only
         initialize once the daughters have taken a step. Saving even one
         second earlier makes these tests fail with errors such as
         ``IndexError: list index out of range`` or ``'PolypeptideElongation'
         object has no attribute 'charging_molecule_idx'``.

   b. Save the state at ``<T>`` with a temporary config:

      .. code-block:: bash

         cat > /tmp/save_state.json <<'JSON'
         {
             "sim_data_path": "out/two_generations/parca/kb/simData.cPickle",
             "max_duration": <T>,
             "save": true,
             "save_times": [<T>]
         }
         JSON
         uv run --env-file .env ecoli/experiments/ecoli_master_sim.py --config /tmp/save_state.json

      This takes a few minutes and writes ``data/vivecoli_t<T>.json``.

   c. If ``<T>`` differs from the previous file's time, ``git rm`` the old file
      and update every reference to it (``git grep vivecoli_t``). Then rerun the
      tests that use it:

      .. code-block:: bash

         uv run --env-file .env pytest ecoli/composites/ecoli_master_tests.py \
             ecoli/experiments/ecoli_master_sim_tests.py \
             ecoli/experiments/antibiotics_tests.py \
             ecoli/processes/antibiotics/test_cell_wall_division.py

7. **Run a simulation and the test suite**, then compare doubling time and
   growth with ``master`` (see :doc:`ci`). Large changes in growth rate or mass
   fractions should be explained in the pull request.

   .. code-block:: bash

      uv run --env-file .env data/marA_binding/get_TU_ID.py -s out/kb/simData.cPickle
      uv run --env-file .env pytest
      uv run --env-file .env runscripts/workflow.py --config configs/two_generations.json

   ``two_generations.json`` is the workflow the ``Two generations`` check in CI
   runs: the ParCa, two seeds of two generations each, and their analyses. The
   :py:mod:`~ecoli.analysis.single.centralCarbonMetabolismScatter` and
   :py:mod:`~ecoli.analysis.multiseed.ecocyc_table` analyses are especially
   useful for comparing metabolism before and after an update.

8. **Open a pull request** titled ``EcoCyc <version>``. In the description, list
   the IDs you remapped, the reactions you added back, any compartment changes,
   whether the saved states were regenerated, and any code changes.

Common fixes
============

Hand-curated files override or extend the EcoCyc data. When the ParCa fails
after an update, the fix usually belongs in one of these files rather than in the
downloaded files, which are overwritten by every update:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Typical fix
   * - ``ValueError: Transcription unit <TU> includes genes that encode for two
       or more different types of RNAs``
     - EcoCyc added a non-coding RNA gene (often a 3' UTR-derived sRNA) to an
       mRNA transcription unit. Check that every gene in the TU is still covered
       by another TU (``grep`` the gene IDs in ``transcription_units.tsv``), then
       add the TU to ``transcription_units_removed.tsv`` with the comment
       ``"Transcription unit type not supported (mRNA-miscRNA)"``. Only TUs the
       model deliberately supports are listed in ``MRNA_MISCRNA_HYBRID_TU_IDS``
       in :py:mod:`~reconstruction.ecoli.dataclasses.getter_functions`.
   * - ``InvalidProteinComplexError: Complex <ID> is not being produced by any
       complexation or equilibrium reaction``
     - A reaction uses a ligand with an unknown (``null``) stoichiometry, such as
       an iron-sulfur cluster (``CPD-6``, ``CPD-7``), so its molecular weight
       can't be computed. Add the reaction to the matching ``*_removed.tsv``
       file, e.g. ``"Molecular weight of CPD-6 unknown"``. If the complex is a
       transcription factor's active form in ``transcription_factors.tsv``,
       check that a similar factor is already handled this way (e.g. IscR's
       ``CPLX0-8083_RXN``).
   * - ``AssertionError`` on ``np.max(np.absolute(massBalanceArray)) < 1e-9`` in
       :py:mod:`~reconstruction.ecoli.dataclasses.process.equilibrium`
     - Two or more equilibrium reactions produce the same complex from
       different ligands, so its mass can't balance all of them. FadR
       (``MONOMER-51``) is the usual culprit: EcoCyc keeps adding acyl-CoA
       ligands. Keep one reaction and add the new ones to
       ``equilibrium_reactions_removed.tsv`` with ``"Multiple reactions produce
       the same compound (<ID>)"``.
   * - ``Exception: Invalid biochemical reaction: <ID>, {...: 1}``
     - The reaction's reactant and product are identical, so they cancel out.
       Add it to ``metabolic_reactions_removed.tsv`` with ``"Reactant and
       product are identical."``
   * - ``KeyError`` for an unknown compartment code (e.g. ``'CCI-CYTOSOL-GN'``)
     - Check which molecules use it (``grep`` the flat files), then add the code
       to ``UNDEFINED_COMPARTMENT_IDS_TO_ABBREVS`` in
       :py:mod:`~reconstruction.ecoli.dataclasses.getter_functions`.
   * - ``KeyError`` for a metabolite ID that EcoCyc renamed
     - Replace the old ID everywhere it appears. Check
       ``condition/environment_molecules.tsv``, ``secretions.tsv``,
       ``gene_fragments.tsv``, ``metabolite_concentrations*.tsv``, the
       ``*_added.tsv`` / ``*_modified.tsv`` files, and Python code
       (``git grep <old_id>``).
   * - A reaction the model needs was removed from EcoCyc
     - Add it back in ``metabolic_reactions_added.tsv`` (or the matching
       ``complexation_``/``equilibrium_``/``trna_charging_reactions_added.tsv``).
   * - A complex has a subunit that is missing from the model
     - Add the complexation reaction to ``complexation_reactions_removed.tsv``,
       e.g. ``"Subunit <ID> missing from model"``.
   * - ``ValueError: Names not found in bulk_names: ['<ID>[x]']`` in a
       simulation or test, where ``<ID>`` exists with another compartment tag
     - A protein changed compartment. Run
       :py:mod:`~reconstruction.ecoli.scripts.check_molecule_ids` and update
       the hard-coded IDs. In EcoCyc 30.1, PBP1A (``CPLX0-7717``) moved
       ``[p]`` → ``[i]``, Lpp (``EG10544-MONOMER``) ``[m]`` → ``[o]`` and
       AcrAB-TolC (``TRANS-CPLX-201``) ``[m]`` → ``[i]``, which mostly affected
       the antibiotic processes in ``ecoli/processes/antibiotics`` and
       ``configs/antibiotics.json``.
   * - ``ValueError: Names not found in bulk_names: [...]`` listing many new
       molecules when a test loads a saved state
     - The saved state predates the update. Regenerate it (step 6 of the
       update procedure).
   * - Division tests fail with ``IndexError`` or a missing ``*_idx``
       attribute right after regenerating the saved state
     - The state was not saved at the last timestep before division. Check
       ``<T>`` again (step 6a).
   * - Transcription unit structure changed
     - Adjust ``transcription_units_added.tsv``, ``_modified.tsv`` or
       ``_removed.tsv``.
   * - Fitting fails to converge
     - Look for a newly added or removed reaction that disconnects a metabolite
       before adjusting ``FITNESS_THRESHOLD`` or ``MAX_FITTING_ITERATIONS`` in
       :py:mod:`~reconstruction.ecoli.fit_sim_data_1`.

The ParCa stops at the first error, so expect to repeat the run, fix, rerun loop
several times. Most errors happen while ``sim_data`` is being initialized, in the
first minute of the run.

Learning from wcEcoli
---------------------

`wcEcoli <https://github.com/CovertLab/wcEcoli>`_, the predecessor of this model,
shares the same flat files and is often updated to new EcoCyc releases first.
Its EcoCyc update pull requests (search for ``EcoCyc in:title``) show which
fixes each release needed. You can often port them directly, for example by
comparing the ``*_removed.tsv`` files:

.. code-block:: bash

   gh pr list -R CovertLab/wcEcoli --state merged --search "EcoCyc in:title"
   gh api repos/CovertLab/wcEcoli/contents/reconstruction/ecoli/flat/equilibrium_reactions_removed.tsv \
       -H "Accept: application/vnd.github.raw" | diff reconstruction/ecoli/flat/equilibrium_reactions_removed.tsv -

Don't copy wcEcoli's files wholesale. vEcoli deliberately differs in places: it
models the murD mRNA-miscRNA transcription units (``TU0-941``, ``TU0-14439``,
``TU0-14443``, ``TU0-14445``) that wcEcoli removes, and it has replaced
``CPD-12261`` with ``C6``. Port only the fixes that the ParCa run actually needs,
and check ``git log -S <ID>`` before re-adding anything vEcoli removed.


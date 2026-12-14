===============
Updating EcoCyc
===============

Much of the raw data used by the ParCa comes from `EcoCyc <https://ecocyc.org/>`_,
SRI International's curated database of *E. coli* K-12 MG1655. Ten flat files under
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

   The script logs in, downloads all ten files, and checks that each one is an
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

5. **Run a simulation and the test suite**, then compare doubling time and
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

6. **Open a pull request** titled ``EcoCyc <version>``. In the description, list
   the IDs you remapped, the reactions you added back, and any code changes.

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
   * - ``KeyError`` for a metabolite ID that EcoCyc renamed
     - Replace the old ID everywhere it appears. Check
       ``condition/environment_molecules.tsv``, ``secretions.tsv``,
       ``gene_fragments.tsv``, ``metabolite_concentrations*.tsv``, the
       ``*_added.tsv`` / ``*_modified.tsv`` files, and Python code
       (``git grep <old_id>``).
   * - A reaction the model needs was removed from EcoCyc
     - Add it back in ``metabolic_reactions_added.tsv`` (or the matching
       ``complexation_``/``equilibrium_``/``trna_charging_reactions_added.tsv``).
   * - A new EcoCyc reaction or complex breaks fitting
     - List it in the matching ``*_removed.tsv`` file, with a comment explaining
       why.
   * - ``KeyError`` for an unknown compartment code
     - Add the code to the compartment mapping in
       :py:mod:`~reconstruction.ecoli.dataclasses.getter_functions`.
   * - A protein changed compartment, so a ``[x]`` molecule ID is missing
     - Update hard-coded IDs in processes and tests (e.g. the antibiotic
       processes in ``ecoli/processes/antibiotics``) to the new compartment.
   * - Transcription unit structure changed
     - Adjust ``transcription_units_added.tsv``, ``_modified.tsv`` or
       ``_removed.tsv``.
   * - Fitting fails to converge
     - Look for a newly added or removed reaction that disconnects a metabolite
       before adjusting ``FITNESS_THRESHOLD`` or ``MAX_FITTING_ITERATIONS`` in
       :py:mod:`~reconstruction.ecoli.fit_sim_data_1`.

After fixing the ParCa, also re-save any saved simulation states that tests
depend on (for example, the division test save state), since molecule IDs and
counts may have changed.

======================
Continuous Integration
======================

On the vEcoli GitHub website, there is a badge next to certain commits that is
either a red "X" or a green checkmark. Clicking on this badge reveals a set of
continuous integration (CI) tests that are automatically run to ensure the
model continues to work as expected. Some of these tests are run entirely through
a GitHub service called GitHub Actions. Others are run via a Jenkins instance
that is constantly running on the Sherlock cluster.

--------------
GitHub Actions
--------------

The tests that are run through GitHub Actions are configured by the files in
``.github/workflows``. Some of these "tests" can be more accurately described
as maintenance tasks, like publishing the updated documentation website. These
tasks are:

- ``docs_deploy.yml``: ``deploy-docs`` job updates the documentation
  website every time the ``master`` branch changes (push, PR merge)
- ``docs_test.yml``: ``test-docs`` job ensures that the documentation
  builds properly (Sphinx) on PRs and changes to ``master``
- ``pr_tests.yml``: tests that run on PRs and changes to ``master``
  
  - ``Reproducibility`` ensures that two runs of the ParCa and simulation
    with the same settings produce the same output
  - ``two-gens`` runs a two-generation workflow on glucose minimal media
- ``pytest.yml``: code quality and functionality tests that run on PRs and changes
  to master
  
  - ``Pytest`` runs ``pytest`` (all functions with ``test_`` prefix)
  - ``Mypy`` checks types with ``mypy``
  - ``Lint`` checks code style and formatting with ``ruff``

.. tip::
    If you are still actively working on a pull request, add ``[skip ci]``
    on a new line in your commit message to skip the CI tests.

.. warning::
    The ``Reproducibility`` and ``two-gens`` tests can take a long time
    to complete. To avoid excessive usage of GitHub Actions minutes, these
    tests will only run if the PR has the ``long ci`` label on GitHub. See
    GitHub documentation on
    `adding labels <https://docs.github.com/en/issues/using-labels-and-milestones-to-track-work/managing-labels#applying-a-label>`_.
    Make sure to only add this label when your PR is ready to merge.

Logs from these tests can be viewed on the GitHub website and you are
required to get all of these tests passing before merging a PR.

We would appreciate if you added tests as part of your pull requests.
This could be as simple as a Python function with the ``test_`` prefix that ensures
the code added or modified in your PR works as intended using a few test cases.

Updating GitHub Actions
=======================

.. note::
  Usually, there should be no need to update GitHub Actions workflows unless a vulnerability
  is found or a new version of an action is released that has important bug fixes or features.
  The vEcoli repository has CodeQL set up to automatically scan for vulnerabilities in GitHub
  Actions workflows and will alert maintainers if any are found. 

For security purposes, all GitHub Actions steps are pinned to a specific version of the action
using a commit hash. To update an action, navigate to the GitHub repository for the action (search
by name), click on "Releases" in the right sidebar, and find the latest release. Click on the release
and copy the commit hash for that release. Then, replace the old commit hash with the new one in the
relevant workflow file(s) in ``.github/workflows`` and push the change to GitHub.

Python Vulnerability Scanning
=============================

The ``.github/workflows/pip_audit.yml`` workflow runs the ``pip-audit`` tool to check for known
vulnerabilities in the Python dependencies of vEcoli. This workflow is scheduled to run daily,
and also on changes to ``master``. When vulnerabilities are detected that have
available fixes, the workflow will automatically open a PR to update the relevant dependencies.

The body of the PR will contain information about vulnerabilities found, including the severity
and CVE identifiers, as well as the fixed versions of the affected dependencies. Since the PR
is opened by a bot, the required CI checks will not run until a user manually closes and reopens
the PR. If new vulnerabilities are detected after the PR is opened, the pip-audit workflow will
update the PR with the new information and available fixes.

Carefully review the vulnerability information in the PR body and ensure the affected dependencies
are correctly updated to fixed versions. Once all checks are passing, the PR can be merged.

.. note::
  Unlike :py:mod:`runscripts.update_uv` (see below), this workflow does not apply a minimum
  package age. It only upgrades vulnerable packages, each to the lowest version that fixes the
  vulnerability, and a fix is usually only a few days old, so waiting would leave a known
  vulnerability in place for longer. Since no age is enforced here, the PR review is the
  safeguard: check each fixed version against the advisory listed in the PR body.
  :py:mod:`runscripts.update_uv` never downgrades packages that this workflow has upgraded.

Container Vulnerability Scanning
================================

The ``.github/workflows/docker_security.yml`` workflow builds a Docker image using
``runscripts/container/Dockerfile`` and scans it for vulnerabilities using
`Grype <https://github.com/anchore/grype>`_. This workflow is scheduled to run daily, and also
runs on PRs and changes to ``master``. Only vulnerabilities with available fixes are reported.

When run on PRs from branches in the main vEcoli repository, a comment will be added (and updated
on later pushes) with a summary of the critical, high, and medium severity vulnerabilities found,
including their identifiers and fixed versions. We strongly recommend that you review this
information and update the base container image (see below) if any vulnerabilities are found with
available fixes.

The daily runs on the ``master`` branch will generate a report that can be viewed by clicking on the
"Actions" tab, "Docker Build and Security Scan" in the left sidebar, then a particular workflow run.
Alternatively, members of the lab can view all detected vulnerabilities by clicking on the "Security
and quality" tab, then "Code scanning" in the left sidebar.

.. note::
  PRs from forks are also scanned, but because they only receive a read-only token, the results
  are only shown in the workflow run summary (no PR comment or code scanning upload). Be wary of
  Docker image or dependency changes in PRs from forks and check the run summary before merging.

Grype is installed from a pinned release whose SHA256 checksum is hardcoded in the workflow,
rather than through a third-party action. To upgrade it, choose a release that has been public
for at least a week or two, verify the Sigstore signature of ``grype_<version>_checksums.txt``
(signed by ``https://github.com/anchore/grype/.github/workflows/release.yaml@refs/heads/main``),
then update ``GRYPE_VERSION`` and ``GRYPE_SHA256`` with the ``linux_amd64.tar.gz`` checksum.

Update uv, Container Images, and Python
=======================================

The uv version is pinned in three places that must stay in sync: the
``version`` of every ``astral-sh/setup-uv`` step in ``.github/workflows``, and the
``ghcr.io/astral-sh/uv`` base image (pinned by digest) in
``runscripts/container/Dockerfile`` and ``runscripts/container/Singularity``. The
exact Python version is pinned by ``requires-python`` in ``pyproject.toml``.
:py:mod:`runscripts.update_uv` updates all of them at once:

.. code-block:: bash

   # Newest uv release that is at least 7 days old
   uv run runscripts/update_uv.py --dry-run
   uv run runscripts/update_uv.py

   # Also move to the newest patch of the pinned Python minor version and
   # regenerate uv.lock with the new uv, upgrading all packages to versions
   # that are at least 7 days old
   uv run runscripts/update_uv.py --python latest --upgrade

   # Same, but allow package versions released at any time
   uv run runscripts/update_uv.py --python latest --upgrade --package-min-age-days 0

The script:

- picks the newest uv release published at least ``--min-age-days`` days ago
  (default 7) to avoid adopting a release before regressions are found, or uses
  the version given with ``--uv``,
- looks up the digest of the multi-architecture ``<version>-debian-slim`` image
  through the GitHub Container Registry API (Docker is not needed),
- updates the workflows and both container files,
- with ``--python <X.Y.Z>`` or ``--python latest``, updates ``requires-python``.
  ``latest`` picks the newest CPython patch release of the currently pinned minor
  version that the new uv can install,
- with ``--lock`` or ``--upgrade``, regenerates ``uv.lock`` using the new uv (run
  through ``uvx``, so your installed uv is not modified). ``--lock`` keeps
  package versions where possible, while ``--upgrade`` upgrades every package.
- when regenerating the lock, only adopts package versions uploaded at least
  ``--package-min-age-days`` days ago (default 7, the same gate used to pick the
  uv version), by passing a UTC cutoff timestamp to uv's ``--exclude-newer``.
  This gives the community time to catch broken or malicious releases before
  we adopt them. Use ``--package-min-age-days 0`` to allow the newest versions
  of every package, e.g. to pick up an urgent security fix that the pip-audit
  workflow has not applied yet.
- never downgrades a package to satisfy the age gate. A package that is already
  locked at a version newer than the cutoff is held at that version (using uv's
  ``--exclude-newer-package``) and the script lists the packages it held. This
  matters because the pip-audit workflow (see above) has no age gate, so the
  security fixes it applies are usually less than a week old when the script
  next runs. Without this, re-locking would silently roll them back to the
  vulnerable versions.

.. note::
  uv records the cutoffs in ``uv.lock`` under ``[options]``, which makes
  ``uv lock --check`` fail since the project does not configure them. After
  locking, the script runs a plain ``uv lock`` to remove them. This keeps the
  locked versions.

Pass ``--dry-run`` to see what would change without writing anything. With
``--lock`` or ``--upgrade``, this also previews the package changes (unless
``requires-python`` is also being changed). Afterwards,
update your local uv with ``uv self update <version>`` and reinstall the
environment with ``uv sync --frozen --extra dev``. Run the test suite (and, if
packages were upgraded, the ParCa and a simulation), then commit the changes to a
new branch and open a PR.

.. note::
  To move to a new Python *minor* version (e.g. 3.14 to 3.15), edit
  ``requires-python`` by hand first, then run the script with ``--python latest
  --upgrade``. Check that every dependency publishes wheels for the new version:
  packages that only ship a source distribution must be compiled during
  installation, which can require extra system libraries in the containers and
  CI.


Merge Queue
===========

If there are 3 or more PRs that are ready to be merged, we recommend turning on
the GitHub merge queue feature to reduce the time and number of CI runs required
to get all the PRs merged. To do this, a user with admin privileges on the repository
can go to the "Settings" tab, then "Rules" in the left sidebar, and "Rulesets" under
that. From there, click on the "master" ruleset, and look for the "Require merge queue"
setting. In addition to enabling that, also disable "Require branches to be up to date
before merging" under "Require status checks to pass" to avoid redundant CI runs.

.. warning::
  The merge queue feature is only faster and more efficient when there are 3+ PRs
  ready to be merged. For fewer PRs, do not turn merge queue on and just merge
  them as normal. Remember to re-enable "Require branches to be up to date
  before merging" when disabling "Require merge queue".

-------
Jenkins
-------

Longer running CI tests that are not compatible with the free tier of GitHub
Actions are run using Jenkins on Sherlock. For information about this setup
(e.g. for troubleshooting or to replicate it on another cluster), please
refer to :ref:`jenkins-setup`.

Each test has an associated Jenkinsfile in ``runscripts/jenkins/Jenkinsfile``
that, in essence, runs one or more workflows using the JSON configuration
files located in ``runscripts/jenkins/configs``. These tests are designed to
run daily (cron) on the latest commit of the ``master`` branch.

The logs for **failed** tests are publicly viewable on the repository website by
clicking on the relevant commit status badges. Upon doing so, you
will be brought to a page with logs and a link to ``View more details on Jenkins vEcoli``.
This link requires access to the Covert Lab's Sherlock partition.


Connecting to Jenkins
=====================

First, connect to Sherlock and run the following command:

.. code-block:: bash

  squeue -p mcovert -o '%.10i %.9P %.50j %.8u %.2t %.10M %.3C %.6D %.20R %k'

.. tip::
  Create an alias ``sqp`` for the command above by adding
  ``alias sqp="{insert command here}"`` to your ``~/.bashrc``.

Look for a job called ``jenkins_new``. Under the ``COMMENT`` column, there
should be a login node of the format ``shXX-lnXX``. Close your SSH connection
and run the following command, replacing as appropriate:

.. code-block:: bash

  ssh {username}@{login node}.sherlock.stanford.edu -L 8080:localhost:8080

With that SSH connection open, the ``View more details on Jenkins vEcoli`` link
will pull up the details of the failing job in the Jenkins interface.

Additionally, you can open the Jenkins web interface by going to
``http://localhost:8080`` in your web browser. From here, you can
see the status of all jobs, start and stop jobs, add and modify jobs,
and do other administrative tasks.

.. note::
  Jenkins is set-up as a persistent job on Sherlock that automatically resubmits
  itself every ~5 days. If this fails, it can be restarted by running ``sbatch
  --mail-user={your email here} runscripts/jenkins/jenkins_vecoli.sh``.

Modifying Tests
===============

Any modifications to the existing Jenkinsfiles in ``runscripts/jenkins/Jenkinsfile``
will modify the behavior of the corresponding tests. To add a new test, you will
need to create a new Jenkinsfile and (with administrator Jenkins privileges)
add a new multibranch pipeline job (see below).


Adding New Jenkins Jobs
=======================

First, create a new branch and push a commit to GitHub with your new Jenkinsfile. Refer
to the existing Jenkinsfiles in ``runscripts/jenkins/Jenkinsfile`` for examples.

From the main Jenkins dashboard, click ``New Item`` in the left sidebar and
select ``Multibranch Pipeline``.

Under ``Branch Sources``:

1. Select ``GitHub``.
2. Select the GitHub App credential added in :ref:`jenkins-setup`.
3. Enter the vEcoli repository URL.

Under ``Behaviors``:

1. Add the ``Filter by name (with wildcards)`` behavior and set ``Include`` to ``master``.
   To test the pipeline, you can temporarily add the name of your new branch, then save the
   pipeline. Jenkins should recognize the Jenkinsfile on your branch and trigger the pipeline
   (including setting GitHub commit statuses). Make sure to remove your branch from this
   section, and save the pipeline again when you are done testing.
2. Add the ``Status Checks Properties`` behavior, give it an informative name, and
   tick ``Skip GitHub Branch Source notifications``.

Under ``Build Configuration``:

1. Replace ``Jenkinsfile`` with the path to the Jenkinsfile for the pipeline relative
   to the root of the repository (e.g. ``runscripts/jenkins/Jenkinsfile/anaerobic``).

Click ``Save`` to create the pipeline, scan the repository for branches that match the filter
and contain the Jenkinsfile, and trigger the pipeline as appropriate.


Diagnosing Failed Jobs
======================

There are three main ways that a properly configured Jenkins job can fail:

1. An underlying error in the simulation workflow (ParCa, simulation, analyses)
2. The SLURM job running Jenkins is terminated and restarted
3. The Covert Lab Sherlock node is experiencing issues

If the failure is due to (1), the end of the logs for the test should contain
the error message(s) from the simulation workflow. From there, you can debug
the issue as you would any other error in the code (see :ref:`make_and_test`).

Situation (2) can happen if a test is running right when the Jenkins SLURM job is
about to reach its time limit (5 days). The Jenkins SLURM job automatically
resubmits itself, but running jobs will fail with the following log messages:

.. code-block:: text

    wrapper script does not seem to be touching the log file in {path to Jenkins workspace}
    (JENKINS-48300: if on an extremely laggy filesystem, consider -Dorg.jenkinsci.plugins.durabletask.BourneShellScript.HEARTBEAT_CHECK_INTERVAL=86400)

Failures due to (2) can usually be ignored if the test passes the next time it runs.

Situation (3) is less common but often causes all Jenkins tests to fail due to
timeouts (example: 15 hours for ``runscripts/jenkins/Jenkinsfile/glucose``).
Check the status of the node with ``sinfo -p mcovert``. If the node is in a
``boot^`` or ``drain`` state, the user who started the Jenkins SLURM job should
cancel it and any related pending jobs using ``scancel {job ID}``. Then, requeue
the Jenkins SLURM job with
``sbatch --mail-user={your email here} runscripts/jenkins/jenkins_vecoli.sh``.
Once the issues with the node are resolved, the Jenkins SLURM job will start
and tests should run as normal (tests running at the time of node issues will
report as failed when the new Jenkins SLURM job starts).


.. _jenkins-setup:

Jenkins Setup
=============

.. note::
  This section is intended for people who want to set up their own Jenkins instance
  on a non-Sherlock cluster or for troubleshooting purposes. Members of the Covert Lab
  should already have a functioning Jenkins instance on Sherlock.

The following describes the steps taken to set up Jenkins on Sherlock to run
long continuous integration tests on the ``master`` branch of vEcoli.

Request an interactive session on Sherlock, taking note of the login node. Once
the interactive session is started, run the following command to forward
the port used by Jenkins to the login node:

.. code-block:: bash

    ssh -nNT {username}@{login node} -R 8080:localhost:8080 &

In this same session, download the latest WAR file from the Jenkins website,
load the Java and fontconfig modules, then run Jenkins:

.. code-block:: bash

    wget https://get.jenkins.io/war-stable/latest/jenkins.war
    module load java/17.0.4 fontconfig
    JENKINS_HOME=$GROUP_HOME/jenkins_vecoli java -jar jenkins.war --httpPort=8080

In a new terminal, open a new SSH connection to the previously noted login node
with port forwarding:

.. code-block:: bash

    ssh {username}@{login node}.sherlock.stanford.edu -L 8080:localhost:8080

On a local machine, open a web browser and navigate to ``localhost:8080``. Proceed
with the post-installation setup wizard (see `Jenkins documentation <https://www.jenkins.io/doc/book/installing/#setup-wizard>`_).

Manually select the following basic plugins to install:
Folders, OWASP Markup Formatter, Build Timeout, Credentials Binding,
Timestamper, Workspace Cleanup, Pipeline, GitHub Branch Source,
Pipeline: GitHub Groovy Libraries, Pipeline Graph View, Git, GitHub,
Matrix Authorization, Email Extension, Mailer, and Dark Theme.

Create an admin user with a username and password of your choice, and keep the
default web URL of ``localhost:8080``. After setup is complete, click on
``Manage Jenkins`` in the left sidebar, then ``Plugins``. Click ``Available Plugins``
in the left sidebar, then search for and install the ``GitHub Checks`` plugin.

Follow the `linked instructions <https://docs.cloudbees.com/docs/cloudbees-ci/latest/cloud-admin-guide/github-app-auth>`_
to create a GitHub App for the Covert Lab organization,
install it on the vEcoli repository, and add it as a credential in Jenkins.

Stop the Jenkins server by pressing ``Ctrl+C`` in the terminal where it is running.
Then, move the ``jenkins.war`` file to the ``$GROUP_HOME/jenkins_vecoli`` directory.
Copy ``runscripts/jenkins/jenkins_vecoli.sh`` to the same directory.

Finally, create a directory called ``slurm_logs`` in ``$GROUP_HOME/jenkins_vecoli`` and
``cd`` into it. From here, launch Jenkins with ``sbatch --mail-user={your email here} ../jenkins_vecoli.sh``.
This will queue a persistent Jenkins job that should run indefinitely, resubmitting itself
every 5 days. The stdout and stderr from these jobs will be written to the directory in which
you ran the ``sbatch`` command. Remember to run ``sbatch`` in ``slurm_logs`` to keep all logs
in a consistent location accessible to all members of the lab. You will get an email if any of
these jobs fail, in which case you should review the most recent logs and resubmit with ``sbatch``.

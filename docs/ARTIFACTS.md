# Research artifacts

The [research archive](https://github.com/weixiubo/PoL-BFL/releases/tag/research-artifacts-2026-10-17-r3)
provides source versions, published experiment records, supporting inputs,
final manuscript material and figures. Maintained source and installation
instructions are available on the main branch.

## Download and verification

Use Git and Python on Linux or WSL. Project execution uses the Python version
and dependencies specified by the repository. Select an empty destination
for a different archive edition.

```sh
git clone https://github.com/weixiubo/PoL-BFL.git
cd PoL-BFL
python3 scripts/artifacts.py restore --root "$PWD/../PoL-BFL-materials"
python3 scripts/artifacts.py verify --root "$PWD/../PoL-BFL-materials"
```

The six archive parts total 5.79 GiB. A fresh restore retains about 11.81 GiB
of compressed parts and verified blobs in the cache and writes about 6.21 GiB
of archived files to the destination. When both are on the same volume,
allow more than 18 GiB for those files, plus space for Git history and
filesystem overhead.

The cache defaults to `.artifact-cache` under the restoration root. To use a
separate volume or reuse an existing cache, pass
`--cache-dir /path/to/polbfl-cache` to `restore`. The `verify` command checks the
restored files without downloading the archive.

Downloads require no GitHub account. The verifier checks file paths, sizes,
SHA-256 identities, permissions, links and declared source-history references.
Repeated restoration reuses verified files. Modified files, damaged parts or
unexpected Git references stop restoration. `--offline` uses already
downloaded and verified parts. If a file copy fails (for example, because the
volume runs out of space), free space and rerun the same restore command.
Completed files are retained, and an incomplete copy is not published at its
final path. Use a Linux filesystem that supports hard links and symbolic links.

## Publication scope

The archive manifest lists 5,085 regular files, 408 directories, and five
symbolic links. It covers the manuscript and figures, source snapshots and
history, reference implementations, experiment data and logs, and archived
proof artifacts. [Experiment records](EXPERIMENT_RECORDS.md) explains which
studies have completed measurements and which entries are execution plans.

The included dataset files are for FEMNIST and MNIST. Obtain CIFAR-10 and
CIFAR-100 separately using the [dataset guide](DATASETS.md).

## Source versions

Restoration creates a standalone bare Git repository and checks its object
storage and references against the catalog. Inspect the complete set of
archived references in the bare repository, or clone it for a working tree at
the archived default branch:

```sh
git -C ../PoL-BFL-materials/source-history/research.git for-each-ref
git clone ../PoL-BFL-materials/source-history/research.git historical-source
```

Historical revisions document their original interfaces. Use the main branch
for the maintained installation and reproduction instructions.

## Validation and external resources

Archive verification checks the integrity of the restored files and history.
It does not rerun training or verify experimental results independently.
See the [reproduction guide](REPRODUCING.md) for training, proving, and
aggregation commands and their prerequisites.

Restoration writes `resources.env` with the dataset root and
`POLBFL_LEGACY_ZK_BUILD` for the archived parameter-update circuit.
That directory is not the formal production circuit: prepare the production
build separately and set `POLBFL_ZK_BUILD` as described in the reproduction
guide.

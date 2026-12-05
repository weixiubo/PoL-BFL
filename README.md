# PoL-BFL

PoL-BFL is the reference implementation accompanying
*PoL-BFL: Towards Trustworthy Federated Learning with Zero-Knowledge Proofs and
Verifiable Incentives*. The paper appears in the Proceedings of the 32nd ACM
SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD 2026),
DOI [10.1145/3770855.3817739](https://doi.org/10.1145/3770855.3817739).

The project provides a blockchain-assisted federated learning framework that
combines Proof-of-Learning verification, zero-knowledge proofs, robust
aggregation, Sybil detection, and incentive mechanisms.

<img src="docs/assets/polbfl-overview.png" width="1000"
alt="System architecture diagram showing three defensive layers filtering client updates: Layer 1 uses zero-knowledge proofs to verify computation, Layer 2 applies robust aggregation to filter malicious updates, and Layer 3 enforces economic penalties through stake slashing.">

*Figure 1. The three-layer defense architecture of PoL-BFL ([paper](https://doi.org/10.1145/3770855.3817739)).*

## Features

- Proof-of-Learning trace generation and verification
- BN254 Groth16 zero-knowledge proof integration
- Authenticated verifier committees and signed quorum receipts
- Robust aggregation with reputation and Sybil screening
- Stake, reward, reputation, timeout, and slashing mechanisms
- Solidity contracts for protocol settlement
- Evaluation workloads for CIFAR-10, CIFAR-100, and FEMNIST
- Security experiments covering free-riding, Byzantine, poisoning, replacement,
  and Sybil attacks

## Repository structure

```text
polbfl/                     core protocol and cryptographic components
client/                     federated learning clients and evidence generation
server/                     aggregation and verifier-node components
dataset/                    dataset interfaces
model/                      neural network architectures
chainEnv/contracts/         Solidity contracts
circuits/final/             Circom circuits and proof interfaces
experiments/final/          experiment configurations and runners
experiments/reproducibility/  configuration and result-verification utilities
analysis/                   analysis and measurement utilities
config/                     protocol and toolchain configuration
scripts/                    build and execution utilities
docs/                       technical documentation
tests/                      automated tests
```

## Inspect the experiment matrix

From the repository root, use Python 3.13 to print the published experiment
matrix without installing dependencies or launching training:

```bash
python3.13 -m experiments.final.run_matrix
```

This lists the configured runs. It does not reproduce paper results. To run
an experiment, follow [the reproduction guide](docs/REPRODUCING.md); to inspect
the recorded results, see [the experiment records](docs/EXPERIMENT_RECORDS.md).

## Requirements

- Python 3.13
- Node.js 24.14.0
- CUDA-enabled PyTorch for GPU execution
- Circom and snarkjs for zero-knowledge proof workflows
- Solidity-compatible tooling and Ganache for blockchain workflows

Exact dependency versions are recorded in `requirements-final.txt`,
`package-lock.json`, and `config/toolchain.lock.json`.

## Installation

```bash
git clone https://github.com/weixiubo/PoL-BFL.git
cd PoL-BFL

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-final.txt
npm ci
```

## Datasets

The repository includes dataset interfaces and experiment configurations for
CIFAR-10, CIFAR-100, and FEMNIST. Preparation procedures are provided in
[docs/DATASETS.md](docs/DATASETS.md).

## Verification

For CPU-only development, create a separate Python 3.13 environment from a
fresh checkout. Install the maintained CPU dependencies rather than the
CUDA reproduction requirements:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
npm ci
python -m pytest -q
```

The CPU environment does not replace the pinned setup for paper experiments.
Tests that require a GPU or additional native tooling may be skipped.

## Experiments

Experiment definitions are stored in
`experiments/final/paper_matrix.json`. The configured experiment matrix can be
inspected with:

```bash
python -m experiments.final.run_matrix
```

## Documentation

- [Implementation specification](docs/FINAL_IMPLEMENTATION_SPEC.md)
- [Dataset preparation](docs/DATASETS.md)
- [Experiment reproduction](docs/REPRODUCING.md)
- [Paper-to-code correspondence](docs/PAPER_TRACEABILITY.md)
- [Zero-knowledge proof and blockchain components](docs/ZKP_AND_BLOCKCHAIN.md)

## Citation

```bibtex
@inproceedings{wei2026polbfl,
  title     = {PoL-BFL: Towards Trustworthy Federated Learning with
               Zero-Knowledge Proofs and Verifiable Incentives},
  author    = {Wei, Xiubo and Chen, Yahong and Hu, Jiahui and Sun, Zhe and
               Wang, Tao and Niu, Ben},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge
               Discovery and Data Mining V.2},
  year      = {2026},
  doi       = {10.1145/3770855.3817739}
}
```

## License

PoL-BFL is distributed under the MIT License. Third-party components retain
their respective licenses.

## Research artifacts

Archived source versions, paper materials, experiment records and dataset inputs
are available in the [research release](https://github.com/weixiubo/PoL-BFL/releases/tag/research-artifacts-2026-10-17-r3).
[Artifact download and verification](docs/ARTIFACTS.md) describes retrieval and
CPU execution. [Experiment records](docs/EXPERIMENT_RECORDS.md) describes the
recorded source versions and study coverage.

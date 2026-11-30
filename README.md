<h2 align="center"><b>The complete code repository will be made public after the paper is accepted.<br>Readers are welcome to download and cite it.</b></h2>

---

# CLEAR — Data and Evaluation Utilities

This repository accompanies the manuscript *CLEAR: A Lightweight and Explainable
Artifact-Removal Framework with a Causal Neural Backbone for Wearable ECG
Monitoring*, currently under review. It provides the data-construction and
validation utilities used in the study, together with the evaluation metrics and
the protocol definitions needed to understand how the benchmark is built.

The package is intentionally partial. To respect the review process, the model
implementation, the training schedule, the released checkpoints and the
supplementary analysis scripts are withheld until the paper is accepted. What is
provided here is sufficient to rebuild the data protocol described in the paper,
but not to reproduce the reported model.

## Contents

```
.
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── src/
│   ├── data/        preprocessing, contamination synthesis, patient splits
│   ├── eval/        metrics, tables, reference methods, V2 analyses
│   ├── models/      dataset loader only
│   └── utils/
├── scripts/         data construction and validation
├── configs/         data and noise configuration
└── tests/           tests for the released components
```

### Included

| Area | Description |
|---|---|
| Preprocessing | resampling, 1–45 Hz zero-phase band-pass, robust scaling, quality flags |
| Splits | deterministic patient-level partition with a leakage audit |
| Contamination | MA/EM/BW mixing at specified SNR, plus industrial augmentations |
| Four-view expansion | independent contamination views per SNR for each source record |
| Quality dataset | window extraction and label handling for BUT QDB |
| External sets | paired test construction for QTDB, MITDB and ECG-ID |
| Metrics | fidelity, morphology, localization, selective inference, efficiency |
| Validation | assertion-based acceptance checks for each dataset stage |

### Not included yet

- the CLEAR network implementation and the baseline architectures
- loss composition, training schedule and augmentation policy in code
- trained weights and the two-stage training configuration
- the supplementary analyses reported in the paper

These components will be released in full upon acceptance.

## Data preparation

All commands are run from the repository root. Outputs are written under
`data/processed/`.

Raw recordings are not redistributed. Download them from PhysioNet and place them
under `data/raw/`:

| Source | Directory | Role |
|---|---|---|
| PTB-XL 1.0.3 (records500) | `data/raw/ptb-xl/` | clean source waveforms, Lead II |
| MIT-BIH Noise Stress Test | `data/raw/nstdb/` | MA / EM / BW noise library |
| BUT QDB | `data/raw/but-qdb/` | human quality annotations |
| QTDB / MITDB / ECG-ID | `data/raw/{qtdb,mitdb,ecg-id}/` | external transfer tests |

### Build the base dataset

```bash
python scripts/build_records_index.py
python scripts/build_noise_library.py
python scripts/make_splits.py --config configs/data.yaml --seed 0
python scripts/build_dataset.py --seed 0
```

Expected outcome: 21,799 Lead-II source records with no processing failures, and
15,159 / 3,324 / 3,316 windows for training, validation and test.

The split manifest records the patient identifier, the partition and an audit of
cross-split patients (the audit must report zero).

### Expand to four contamination views

```bash
python scripts/build_v2_dataset.py --source-dir data/processed/run_seed0 \
    --seed 0 --out-dir data/processed/run_v2_seed0
python scripts/validate_v2.py
```

Expected outcome: 77,248 windows. The test waveforms are copied byte for byte and
verified by replay assertions, so every method and seed consumes identical inputs.

### External and quality datasets

```bash
python scripts/build_external_test.py
python scripts/build_butqdb.py
```

### Fixed normalization statistics

The deployable variant replaces per-record scaling with a single pair of
statistics computed from the training split only:

```bash
python scripts/compute_fixed_stats.py --config configs/data.yaml --leads II \
    --out configs/fixed_train_stats.json
python scripts/build_dataset.py --seed 0 --stats-source fixed_train \
    --fixed-stats-file configs/fixed_train_stats.json
```

Validation and test records never enter the statistic computation.

## Requirements

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip check
```

Validated with Python 3.11, NumPy 2.4.6, SciPy 1.17.1 and pandas 3.1.1.

## Tests

```bash
python -m unittest discover -s tests -v
```

The released tests cover preprocessing, the external-set pairing logic and the
fixed-statistics normalization. Tests for the withheld model components are not
part of this package.

## Protocol notes

- Every partition is derived from a deterministic hash of the patient identifier;
  the audit reports the number of patients that appear in more than one split.
- The noise library is split chronologically into 80 / 10 / 10 portions, so no
  noise interval is shared between fitting and evaluation.
- The fixed test set is generated once and frozen.
- Seeds control data construction and augmentation; reported standard deviations
  describe run-to-run variation on unchanged inputs, not patient-level uncertainty.

## Citation

BibTeX entry and machine-readable metadata:

```bibtex
@article{li2026clear,
  author  = {Li, Bowen and Lu, Yu and Deng, Qingrui and Wu, Liangyu and Hao, Zhengyang},
  title   = {{CLEAR}: A Causal, Lightweight, and Explainable Artifact Removal
             Framework for Wearable {ECG} Monitoring},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {under review}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE). Machine-readable citation
metadata is provided in [CITATION.cff](CITATION.cff).

Third-party datasets follow their original PhysioNet terms; BUT QDB may require a
data-use agreement.

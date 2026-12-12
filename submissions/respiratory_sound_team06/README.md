# Respiratory sound classification on ICBHI 2017: device generalization (team06, class 176060, group N06)

Four-class classification of respiratory cycles (Normal / Crackle / Wheeze / Both) with five model families
(Logistic Regression, SVM-RBF, Random Forest on a 90-d hand-crafted vector; CNN and CRNN on log-Mel), evaluated on the
**official 60/40 split** and with **leave-one-device-out (LODO)** folds (4 devices, patient-disjoint training).
Members: Trần Sơn Tùng (20233986), Nguyễn Thế Anh (20233952). Instructor: Ph.D Hoàng Quang Huy (HUST).

## Files

| File | Purpose |
|---|---|
| `icbhi_train.py` | Whole pipeline: loading, preprocessing, features (cached), folds, 5 models, metrics, `--summary` |
| `run_official_disjoint.py` | Same pipeline, protocol `official_disjoint` (official split minus patients 156/218 in train) |
| `run_ablation.sh` | The preprocessing ablations (no band-pass, peak norm, COPD-only, 3.5 s) for the classical models |
| `make_figures.py` | Four figures from `results.csv` (score by fold, per-class recall, AUC/calibration, SpecAugment ablation) |
| `make_synthetic_data.py` | Tiny fake dataset for a 1-minute smoke test (no scientific meaning) |
| `print_versions.py` | Prints the exact package versions of the current runtime |
| `requirements.txt` / `requirements-lock.txt` | Pinned direct dependencies / full `pip freeze` |
| `icbhi_deep_eda.py` | EDA script that produced the EDA tables/figures (keep your copy in the repo) |

## 1. Environment

Python 3.13 was used for the tested environment below; Colab's Python 3.10–3.12 should also work.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact versions; requirements-lock.txt = full freeze
```

Version notes (please read):
- The pins were tested with the **classical** pipeline, `run_official_disjoint.py`, `--summary` and `make_figures.py` on the synthetic dataset.
- `torch` (CNN/CRNN) is **not** verified by the packager: the pinned `2.15.0` is just the latest on PyPI. The reported CNN/CRNN
  numbers came from the torch preinstalled on Colab. Run `python print_versions.py` in that runtime and copy its lines into `requirements.txt`.
- The reported numbers were produced on Colab, not in this exact environment. Classical models are deterministic given the data,
  but a different scikit-learn version can change them slightly.

## 2. Data

Download the Kaggle copy (version 2) of the ICBHI 2017 Respiratory Sound Database and the official split file from the
challenge page (`bhichallenge.med.auth.gr`, file `ICBHI_challenge_train_test.txt`).

```bash
# credentials from environment variables or Colab Secrets, NEVER written in code or committed
kaggle datasets download -d vbookshelf/respiratory-sound-database
sha256sum respiratory-sound-database.zip ICBHI_challenge_train_test.txt   # record these in the datasheet (appendix 7.1)
```

`--data` must point to a folder that contains (anywhere below it):
`audio_and_txt_files/*.wav + *.txt`, `ICBHI_Challenge_diagnosis.txt` (or `patient_diagnosis.csv`) and `ICBHI_challenge_train_test.txt`.
Without the split file the protocol `official` is skipped. Licence: not specified by the host (Kaggle API: `unknown`).
Do not commit audio files.

Expected log lines: 920 recordings, 126 patients, 6,898 cycles; official split 4,131 train + 2,756 test cycles matched (11 train cycles unmatched, this is normal).

## 3. Smoke test (about 1 minute, no real data)

```bash
python make_synthetic_data.py synth
python icbhi_train.py --data synth --out runs_smoke --models logreg,svm,rf --protocols lodo,official --seeds 1
python run_official_disjoint.py --data synth --out runs_smoke --models logreg --protocols official_disjoint
python icbhi_train.py --summary --out runs_smoke
```

## 4. Reproduce the reported results

Final results = folder `runs_team06_v2`, tag `norm=none,bp=1,copd=0,spec=1`, seed 0, default hyper-parameters
(30 epochs, patience 8, batch 64, lr 1e-3, sr 4000 Hz, 5.0 s, 64 Mel bands). `DATA=/content/respiratory_data` is an example path.

```bash
DATA=/content/respiratory_data ; OUT=runs_team06_v2

# (a) classical models, both protocols (SVM with probability=True is slow: allow tens of minutes)
python icbhi_train.py --data $DATA --out $OUT --models logreg,svm,rf --protocols lodo,official --seeds 1

# (b) CNN / CRNN with SpecAugment (use a GPU runtime)
python icbhi_train.py --data $DATA --out $OUT --models cnn,crnn --protocols lodo,official --seeds 1

# (c) SpecAugment ablation (adds rows with tag ...,spec=0)
python icbhi_train.py --data $DATA --out $OUT --models cnn,crnn --protocols lodo,official --seeds 1 --no_specaugment

# (d) patients 156/218 removed from the official train set (result for appendix 7.2)
python run_official_disjoint.py --data $DATA --out $OUT --models logreg,svm,rf,cnn,crnn --protocols official_disjoint --seeds 1

# (e) summary table and figures
python icbhi_train.py --summary --out $OUT
python make_figures.py --csv $OUT/results.csv --out figs
```

Preprocessing ablations (classical models, LODO only), each is a different tag in the same `results.csv`:

```bash
python icbhi_train.py --data $DATA --out $OUT --models logreg,svm,rf --protocols lodo --seeds 1 --no_bandpass
python icbhi_train.py --data $DATA --out $OUT --models logreg,svm,rf --protocols lodo --seeds 1 --norm peak
python icbhi_train.py --data $DATA --out $OUT --models logreg,svm,rf --protocols lodo --seeds 1 --copd_only
# 3.5 s segments: the tag does NOT contain --dur, so use a SEPARATE output folder or the rows are skipped as "done"
python icbhi_train.py --data $DATA --out runs_team06_dur35 --models logreg,svm,rf --protocols lodo --seeds 1 --dur 3.5
```

`run_ablation.sh` runs the same four commands (edit `DATA_DIR`/`OUT_DIR` first and give the 3.5 s run its own folder).

## 5. Outputs and how to read them

- `OUT/feat_*.npz`: cached features (delete to recompute). `OUT/results.csv`: one row per (tag, model, fold, seed).
- Key columns: `icbhi` (= (Se+Sp)/2), `se`, `sp`, `macro_f1`, `ci_lo`/`ci_hi` (95% patient-level bootstrap, 200 resamples),
  `auc_macro_ovr`, `brier`, `calib_slope_abnormal`, `calib_intercept_abnormal`, `n_train`, `n_test`, `n_removed_from_train`.
- Folds: `official`, `official_disjoint`, `lodo_AKGC417L`, `lodo_Litt3200`, `lodo_LittC2SE`, `lodo_Meditron`.
- A run already present in `results.csv` (same tag, model, fold, seed) is skipped, so an interrupted Colab run resumes by repeating the same command.
  Old rows whose tag has no `spec=` are not recognised by the current script.

## 6. Reproducibility limits

- One seed (0), no hyper-parameter tuning. CIs come from patient bootstrap only and do not include run-to-run variance.
- Classical models: deterministic. CNN/CRNN on GPU: not bit-reproducible; repeated runs of the same configuration differed by up to about 6 points per fold,
  so differences of a few points between deep models are not conclusive. Use `--seeds 3` for a variance estimate.
- Cycle boundaries are the manual annotations (not available in a deployed system).
- Device is confounded with patient cohort (AKGC417L and Litt3200 patients are all COPD); see the report appendix 7.

## 7. Security

Never put a Kaggle token or any credential in code, notebooks or commits. If one was ever pasted into a chat or a notebook, revoke it in the Kaggle account settings and create a new one.


# eegnet-fl-scz

Research scaffold for one question:

> Does an EEGNet trained **only** to classify schizophrenia from the
> button-tone paradigm independently rediscover the N100 corollary-discharge
> signature (attenuated self-generated-tone suppression in SCZ), without ever
> being told what N100 is?

If it does, the model doubles as a mechanism probe, which is a stronger claim
than another point of accuracy. If it does not, that is also a result.

**Status: pipeline verified end-to-end on the real data (81 subjects).**

Trial-averaged ERPs, subject-grouped 5-fold CV (2026-11-10): EEGNet AUC
0.447 +/- 0.074, BarrosCNN 0.516 +/- 0.081 - chance level, as the dataset author
himself predicted for averaged-waveform diagnosis.

The classical N100 suppression contrast (no ML) does replicate, once measured the
way the dataset's authors measure it - 80-100 ms mean, button-only condition
subtracted: HC -2.21 uV vs SZ -0.88 uV, Welch p=0.0056, Cohen d=-0.61
(`scripts/n100_canonical.py`). A crude peak metric with no subtraction shows
nothing (+1.80 / +1.63 uV, p=0.61), which is what earlier runs reported before
the metric was corrected - see AUDIT.md Addendum 3. Note that d=-0.61 is
equivalent to AUC 0.668, exactly the minimum detectable AUC at 80% power here:
the effect and the detection floor coincide.

Single trials, all 81 subjects, 23,201 trials (2026-11-11/12). The same metric
recomputed straight from the raw files is identical to two decimals, so the
released single-trial data *is* the data behind the paper:

| decoder | protocol | subject-level AUC |
|---|---|---|
| 1 feature (80-100 ms mean, 7,836 trials) | subject-grouped 10-fold | 0.617 [0.486, 0.741] |
| EEGNet, 5 midline channels x 500 ms | subject-grouped 10-fold | 0.376 [0.260, 0.501] |
| EEGNet, same input | leave-one-subject-out, 81 folds | 0.373 [0.255, 0.500] |

Removing the trial averaging does not rescue the diagnostic claim: at n=81 no
subject-level decoder reaches significance under grouped CV, the network
collapses onto the 0.60 base rate, and ICC(1)=0.04 means trial count buys
reliability but not sample size. What survives is the mechanism claim, not a
classifier claim - the full argument, with the condition-code mapping and the
community-notebook audit, is in [`DATASETS.md`](DATASETS.md) section 8. See also
[`AUDIT.md`](AUDIT.md) and [`D1_PLAYBOOK.md`](D1_PLAYBOOK.md).

**Provenance.** Every number above was first computed on a third-party Zenodo
copy and afterwards re-checked against the official Kaggle release. All three
input files are byte-identical (`scripts/check_hashes.py`; digests in
D1_PLAYBOOK section 1a), so these results describe the official data.

## Layout

```
configs/default.yaml       hyper-parameters
src/data.py                button-tone-sz loader (labels from CSV, fails loudly)
src/protocol.py            subject-grouped CV + cluster-bootstrap metrics
src/eegnet.py              EEGNet (Lawhern 2018) with measured feature length
src/barros_cnn.py          1D-CNN baseline, approximation of Barros 2022
src/mechanism_loss.py      condition-difference regularizer (W2, not yet valid)
src/train.py               training entrypoint, writes a run manifest
xai_dissect.py             kernel FFT / spatial weights / virtual ERP
scripts/n100_canonical.py  the authors' own N100 recipe (80-100 ms, -button-only)
scripts/download_single_trial.py   resumable, CRC-checked per-subject fetcher
scripts/single_trial_features.py   condition-code mapping + single-feature baseline
scripts/single_trial_full.py       subject-grouped 10-fold / LOSO over all 81
tests/                     guards that encode the audit findings
```

## Install

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# CPU-only torch (much smaller than the default wheel):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest tests/ -v
```

## Data

`button-tone-sz` (Kaggle, **`broach/button-tone-sz`**, 81 subjects: 49 SCZ +
32 controls, CC BY-NC-SA 4.0) is **not** in the repo. `ERPdata.csv` provides
trial-averaged ERPs at nine sites (Fz FCz Cz FC3 C3 CP3 FC4 C4 CP4) for all
subjects. Single-trial 64-channel files exist for **all 81** subjects, split
across two mirrors: `broach/button-tone-sz` (subjects 1-24, 66-81) and
`broach/buttontonesz2` (subjects 25-65), ~210 MiB zipped each, 17 GiB total.
Build the trial-averaged dataset with `scripts/build_dataset.py` - see
[`D1_PLAYBOOK.md`](D1_PLAYBOOK.md) - or pull the single trials with
`scripts/download_single_trial.py`. Expected layout:

```
data/
  selfsz/       selfsz_<subject>.parquet   # or .npy, (channels, time)
  passivesz/    passivesz_<subject>.parquet
  buttonsz/     buttonsz_<subject>.parquet
labels.csv                                   # subject_id,label  (1=SCZ, 0=control)
```

Labels are **never** inferred from filenames: every condition name in this
dataset contains `sz`, so any filename heuristic labels the whole cohort SCZ.
Without `labels.csv` the loader raises.

## Run

```bash
python -m src.train --condition selfsz --model eegnet --labels labels.csv
python -m src.train --condition selfsz --model barros_cnn --labels labels.csv

python xai_dissect.py --condition selfsz --labels labels.csv \
    --checkpoint results/selfsz_eegnet_fold4.pt \
    --scaler results/selfsz_eegnet_scaler_fold4.npz \
    --holdout-subjects s12,s19,s31        # a fold's held-out subjects
```

Outputs land in `results/` (per-fold metrics, scaler, weights, a JSON manifest
with git sha / config / versions) and `xai_results/` (three figures).

## Design commitments

1. **No subject appears in both train and test.** Enforced by construction and by
   an explicit overlap check that raises; a subject carrying two different
   labels is treated as a data fault.
2. **Confidence intervals resample subjects, not epochs.** Ten epochs from one
   subject are not ten independent observations.
3. **Standardisation is fitted on the training fold only** and persisted so XAI
   sees exactly the same transform.
4. **Fail loudly.** Every unresolved constant (`CHANNELS`, `FS`, subject-id
   grammar) raises instead of defaulting to something plausible.

## Not done (D1 checklist)

- [x] confirm file format, channel names/order, sampling rate - resolved
      2026-11-10: 9 sites, fs derived from the real time column into
      `dataset_meta.json`, no more constants
- [x] confirm the subject-id grammar - `<cond>_<subject>` enforced by
      `parse_stem`; the Kaggle subject ids plug in via `build_dataset.py`
- [x] build `labels.csv` from ground-truth metadata - automated from
      `demographic.csv`
- [ ] transcribe Barros 2022's exact architecture into `barros_cnn.py`
- [ ] first real 5-fold run -> first honest AUC  (commands: D1_PLAYBOOK.md)
- [ ] two-site federated extension (FedAvg + DP), week 4

## License

MIT (see `LICENSE`).

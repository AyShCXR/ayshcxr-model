# AyShCXR

**Multi-label chest X-ray screening for rural Primary Health Centres, with quality-conditioned per-finding abstention.**

Subhrakant Sethi & Ayush Singh — Thapar Institute of Engineering and Technology, Patiala

> **Conference paper (AIDL-HCSY 2027, Paper ID 313):** All evaluation scripts (`evaluation/eval_quality_policies.py`, `evaluation/eval_real_quality.py`, `evaluation/site_calibrate_quality.py`, `evaluation/threshold_overlap.py`, `evaluation/make_figures.py`) and the result CSVs behind **Table I** and **Fig. 3 / Fig. 4** (`results/quality_policy_*.csv`, `results/real_quality_*.csv`) are now on `main` as well as the [`paper/robustness`](https://github.com/AyShCXR/ayshcxr-model/tree/paper/robustness) branch cited in the paper. See **[Reproducing the Paper](#paper-quality-conditioned-per-finding-abstention-aidl-hcsy-2027)** below.

---

## What this is

India has roughly one radiologist per 100,000 people. Rural Primary Health Centres take chest X-rays but have nobody qualified to read them. AyShCXR is a decision-support system that reads the film on-site, combines it with the patient's reported symptoms and history, and produces a triage decision — refer today, review in two weeks, or routine care.

It runs entirely offline. No image leaves the device.

## What makes it different

Most chest X-ray systems report every finding with a confidence score, or abstain only when the *model* is uncertain. AyShCXR separates two distinct failure modes:

1. **Film-level technical faults (the AIDL-HCSY 2027 paper's method — quality-conditioned per-finding abstention):** Before reporting a positive finding, a lightweight image-statistics module checks each radiograph for **rotation**, **over/under-exposure**, and **blur** (calibrated on unlabeled local training films) and withholds *only* positive calls for the findings that the detected fault physically corrupts (`"cannot confirm on this film"`), leaving unaffected findings intact.
2. **Dataset-level finding suppression (in the standalone web app):** In the offline clinical web interface (`core/app.py`), findings that failed to reach an overall validation bar of AUC ≥ 0.70 across 21 candidate labels (14 retained, 5 withheld) are also suppressed rather than shown as diagnoses:

> *"This X-ray shows a pattern that may indicate Pleural Thickening, but AyShCXR cannot assess it reliably. In our validation it performed no better than chance (AUC 0.50 on 146 tested cases), so we do not report it as a diagnosis. Please have a doctor review this film."*

## Paper: Quality-Conditioned Per-Finding Abstention (AIDL-HCSY 2027)

Technical faults on rural radiographs (rotation, bad exposure, motion blur) can manufacture false positives on which all ensemble members confidently agree, causing uncertainty-only selective prediction to miss them. Our training-free policy combines ensemble uncertainty (within-model MC-dropout spread + between-model spread across the 4-model ensemble) with a fixed **fault-to-finding map** and withholds unsupported **positive** calls (`Combined, positive`).

- **Controlled degradations (Table I & policy curve, held-out Pile B = 198 NIH test films, 556 degradation-induced errors):** At **90.7%** coverage, `Combined, positive` catches **201 / 556 (36.2%)** induced errors versus **22 / 556 (4.0%)** for uncertainty-ranked abstention at matched coverage, lowering residual risk among reported findings from **0.233 to 0.212** (Δ = −0.021, 95% film-bootstrap CI `[−0.025, −0.017]`) while withholding **6.0%** of findings on clean films.
- **Real NIH radiographs (Fig. 4 / `paper/figs/fig_real_pa.pdf`, 25,176 test films after excluding the 420 threshold-tuning overlap films):** On PA views, significant AUC drops on flagged vs. clean films concentrate in the pre-specified fault-to-finding pairs (**5 / 12** mapped vs. **1 / 26** unmapped pairs; one-sided Fisher *p* = 0.008).

### Reproducing Table I and the paper figures

All summary tables and raw per-film evaluation caches are committed in `results/` (no model weights or 44 GB image downloads needed to verify the numbers and regenerate the plots):

- `results/quality_policy_records_site_summary.csv` — exact rows of **Table I** (`split == "B"`), plus Pile A (`split == "A"`) and pooled (`split == "ALL"`).
- `results/quality_policy_records_site.csv` (`results/quality_policy_records.csv` for uncalibrated VinDr cutoffs) — per-film, per-fault ensemble probabilities, uncertainties, and quality severities.
- `results/real_quality_summary_site.csv` (`results/real_quality_summary.csv` for VinDr cutoffs) — per-finding, per-check clean vs. flagged AUCs and 95% patient-bootstrap CIs behind **Fig. 4** (`paper/figs/fig_real_pa.pdf`).
- `results/real_quality_checks_site.csv` & `results/real_quality_preds.csv` — per-film quality flags and 4-model ensemble predictions across the NIH test split.
- `results/quality_thresholds_nih.json` — site-calibrated quality percentile thresholds derived from unlabeled NIH `train_val` films.

**1. Instant offline reproduction from committed caches (CPU, runs in seconds):**

```bash
# Recompute Table I, per-fault breakdown, and 1000-rep film-bootstrap 95% CIs
python evaluation/eval_quality_policies.py --cache results/quality_policy_records_site.csv --analyze-only

# Regenerate the paper figures (policy curve + real-film PA/AP AUC-drop plots -> paper/figs/)
python evaluation/make_figures.py --policy-cache results/quality_policy_records_site.csv --real results/real_quality_summary_site.csv
```

**2. Full end-to-end regeneration from raw NIH ChestX-ray14 images and the 4 model checkpoints:**

```bash
# Verify the 420 threshold-tuning films excluded from the 25,596 official NIH test films (= 25,176)
python evaluation/threshold_overlap.py

# Calibrate quality percentile thresholds on unlabeled NIH train_val films
python evaluation/site_calibrate_quality.py

# Controlled degradations (GPU pass + site-calibrated quality re-scoring -> Table I)
python evaluation/eval_quality_policies.py --n 300
python evaluation/eval_quality_policies.py --requality results/quality_thresholds_nih.json

# Real-film evaluation across 25,176 NIH test films (-> Fig. 4 summary CSV)
python evaluation/eval_real_quality.py --stage quality --thresholds results/quality_thresholds_nih.json
python evaluation/eval_real_quality.py --stage predict
python evaluation/eval_real_quality.py --stage analyze --thresholds results/quality_thresholds_nih.json
```

## Results

**Ensemble models** — the paper combines **four** frozen classifiers across CheXpert Plus (`impression_fixed` labels) and NIH ChestX-ray14 (`core/disease_ontology.py`, `results/CheXpert_Model_Comparison.csv`) with patient-level splits:

| Model | Trained on | Val AUC | Held-out Test AUC |
|---|---|---|---|
| DenseNet-121 (dual GAP+GMP pooling) | CheXpert Plus | 0.8281 | 0.8273 |
| RAD-DINO (ViT) | CheXpert Plus | 0.8238 | 0.8208 |
| EfficientNet-B4 (dual GAP+GMP pooling) | CheXpert Plus | 0.8226 | 0.8199 |
| *3-model CheXpert ensemble* | *CheXpert Plus* | *0.8401* | *0.8377* |
| DenseNet-121 (NIH member) | NIH ChestX-ray14 | — | 0.8031 |

*(All four models above are merged by canonical finding name with weights proportional to validation/member AUC and calibrated via per-finding temperature scaling.)*

**External validation** — zero-shot on NIH, never seen in training: **0.809 AUC** across the 7 shared findings.

**Per-finding detection**, measured on stratified NIH films:

| | AUC | | AUC |
|---|---|---|---|
| Emphysema | 0.911 | Effusion | 0.829 |
| Hernia | 0.911 | Mass | 0.812 |
| Cardiomegaly | 0.914 | Atelectasis | 0.791 |
| Pneumothorax | 0.896 | Nodule | 0.776 |
| Edema | 0.883 | Pneumonia | 0.745 |
| | | **Pleural Thickening** | **0.497 — withheld** |

**Edge deployment** — DenseNet-121 exported to ONNX and INT8-quantised:

| | Size | Latency (4 CPU threads, no GPU) |
|---|---|---|
| PyTorch | 29.2 MB | 210 ms |
| ONNX FP32 | 28.9 MB | 101 ms |
| ONNX INT8 | **8.0 MB** | 192 ms |

Quantisation shifts probabilities by 0.033 on average; the top finding changes on 20% of images, and 83% of those had an original top-1/top-2 margin below 0.05 — near-ties, not confident predictions being overturned.

## Safety behaviours

- **Input validation** — rejects images that are not frontal chest radiographs (checks size, colour, contrast, and the bright-spine/dark-lung signature)
- **Quality assessment** — flags rotation, over/under-exposure and motion blur, and names which findings are unreliable on that specific film. Calibrated on 400 real radiographs; 74.5% pass cleanly.
- **Calibrated probabilities** — per-disease temperature scaling reduced expected calibration error by 88.7%. A displayed "70%" means 70%.
- **Abstention** — the system declines when its models disagree. Disagreement between models is measured explicitly, not discarded.
- **Non-pathologies excluded** — "Support Devices" and "No Finding" can never be reported as a diagnosis.

## Layout

```
core/          the running system, quality checker, uncertainty & abstention logic
training/      model training scripts
evaluation/    paper evaluation scripts (eval_quality_policies.py, eval_real_quality.py,
               site_calibrate_quality.py, threshold_overlap.py, make_figures.py) & CV
reports/       verification, threshold tuning, ONNX export
data_prep/     dataset preparation
results/       paper summary/record CSVs, calibration, thresholds & baselines
paper/         LaTeX source and generated vector figures
docs/          project reports
run_tests.py   27-test suite
```

## Running it

Requires Python 3.13, and model checkpoints (not in this repo — see below).

```bash
python -m venv .venv-app
.venv-app/Scripts/activate
pip install torch torchvision flask opencv-python pandas scikit-learn onnxruntime
python core/app.py
```

Then open http://127.0.0.1:5000

Command line:

```bash
python core/predict_single.py xray.png --symptoms fever_high,cough_productive
```

Tests:

```bash
python run_tests.py
```

## Not in this repository

**Model weights** (~923 MB) — trained on CheXpert Plus and NIH ChestX-ray14, both research-use datasets. Not redistributable here.

**Datasets** (~44 GB) — download from the original sources: [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC), [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/), [VinDr-CXR](https://physionet.org/content/vindr-cxr/).

## Honest limitations

- **Not a diagnostic device.** A research prototype for clinical assistance, requiring review by a qualified professional.
- **Not state of the art.** Published CheXpert leaderboard results (~0.90+) are on a 5-disease subset scored against radiologist consensus. This is all-14, scored against NLP-generated labels, on a patient-level split — a harder and non-identical setting.
- **Label noise caps the achievable ceiling.** Training labels are extracted automatically from reports by CheXBERT, whose agreement with radiologists is bounded (~0.80 report-level, ~0.55 image-level), so label quality limits the meaningful ceiling; gold radiologist labels would raise it. *(An earlier claim that performance is "label-limited, not capacity-limited" because all architectures converge at F1 ≈ 0.44 was withdrawn in Oct 2026 — that figure was never measured on our data, and the controlled cross-validation shows architecture does matter: Rad-DINO leads the reference DenseNet by +0.0165 AUC.)*
- **Naming the correct finding is harder than detecting one.** On films with a single confirmed finding, the correct one is named first 43% of the time (random would be 7%), ranging from 84% (Hernia) to 2% (Infiltration).
- **Healthy films.** 59% of confirmed-normal radiographs are correctly reported as normal. The remainder receive at least one false finding.
- **Edge deployment is benchmarked on x86 only.** INT8 measured slower than FP32 on our test machine — dynamic quantisation overhead, and no VNNI acceleration. ARM targets are expected to differ but have not been measured, and no ARM figure is claimed.
- Trained on research datasets from the USA. Deployment in India would require validation on locally collected data and regulatory approval.

## Licence

Code: MIT. Datasets and model weights are governed by their own licences and are not included.

# COME6111 Biometrics – Lab Deliverables (Labs 1–7)

Group: [Name 1 – Student ID], [Name 2 – Student ID], [Name 3 – Student ID]

This folder contains the reports, code, notebooks and results for all seven labs, a script that downloads
the datasets that are too large to include, and the steps to re-run everything.

## 1. What is in the folder

| Folder | Lab | Deliverables | Data needed |
|---|---|---|---|
| `lab1/` | Survey of biometric systems | `Lab1_Biometric_Systems_Survey.docx` / `.pdf` | none |
| `lab2/` | Fingerprint preprocessing | `lab2_fingerprint_preprocessing.py`, `results/` (before/after PNGs, metrics), `Lab2_Report.docx/.pdf` | FVC2002 DB1_B, **included** in `lab2/data/` |
| `lab3/` | Fingerprint matching | `lab3_fingerprint_matching.py`, `fp_enhance.py`, `results/` (ROC, DET, FAR/FRR/EER tables), `Lab3_Report.docx/.pdf` | FVC2002 DB1_B, **included** in `lab3/data/` |
| `lab4/` | Eigenfaces | `Lab4_Eigenfaces.ipynb`, `figures/`, `results_summary.json`, `Lab4_Report.docx/.pdf` | Olivetti + LFW, downloaded automatically |
| `lab5/` | CNN face recognition (LFW) | `Lab5_CNN_Face_Recognition_LFW.ipynb`, `figures/`, `results_summary.json`, `Lab5_Report.docx/.pdf` | LFW, downloaded automatically |
| `lab6/` | Iris recognition (CASIA) | `Lab6_Iris_Recognition_CASIA.ipynb`, `figures/`, `results_summary.json`, `Lab6_Report.docx/.pdf` | CASIA-Iris-Interval, **run `get_data.py`** |
| `lab7/` | GMM-UBM speaker verification | `Lab7_GMM_UBM_Speaker_Verification.ipynb`, `figures/`, `results_summary.json`, `Lab7_Report.docx/.pdf` | LibriSpeech dev-clean, **run `get_data.py`** |

Other files: `requirements.txt` (Python packages) and `get_data.py` (dataset downloader).

The notebooks are saved **already executed**: you can open them and see every output and figure without
re-running anything. The reports only need your names, IDs and date (see section 6).

## 2. Install Python and the packages

1. Install **Python 3.10–3.13** (https://www.python.org or Anaconda). Tested with Python 3.13.
2. Open a terminal in this folder and create a virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows:      .venv\Scripts\activate
   # macOS/Linux:  source .venv/bin/activate
   ```

3. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

   Versions used to produce the results: numpy 2.5, scipy 1.18, matplotlib 3.11, opencv-python 4.14,
   scikit-image 0.26, scikit-learn 1.10, tensorflow 2.22 (CPU), librosa 1.1.
   Keep OpenCV below version 5 because OpenCV 5 no longer ships the Haar `CascadeClassifier` used in Lab 4.

## 3. Get the datasets

Run once from this folder (needs internet, about 370 MB in total):

```bash
python get_data.py
```

What it does:

| Dataset | Where it comes from | Where it goes |
|---|---|---|
| FVC2002 DB1_B (80 fingerprints) | already included; re-downloaded from the Hugging Face mirror `tourmii/FVC2002` only if files are missing | `lab2/data/`, `lab3/data/` |
| Olivetti (ORL) faces, LFW people and pairs | scikit-learn `fetch_olivetti_faces`, `fetch_lfw_people`, `fetch_lfw_pairs` | `~/scikit_learn_data/` (cache) |
| CASIA-Iris-Interval (32 MB) | Hugging Face mirror `chitradrishti/CASIA-IRIS` | `lab6/data/<subject>/L|R/*.jpg` |
| LibriSpeech dev-clean (337 MB) | OpenSLR 12, https://www.openslr.org/12 | `lab7/data/LibriSpeech/dev-clean/` |

You can fetch one lab at a time, e.g. `python get_data.py lab6` or `python get_data.py lab7`.

**Manual alternative.**
* CASIA-Iris-Interval officially requires a free registration at the CASIA Biometrics Ideal Test site
  (http://biometrics.idealtest.org). After downloading, unzip so that the folders look like
  `lab6/data/001/L/S1001L01.jpg`.
* LibriSpeech: download `dev-clean.tar.gz` from https://www.openslr.org/12 and extract it into `lab7/data/`
  so that `lab7/data/LibriSpeech/dev-clean/` and `lab7/data/LibriSpeech/SPEAKERS.TXT` exist.
* FVC2002 DB1_B: http://bias.csr.unibo.it/fvc2002/databases.asp (files `101_1.tif` … `110_8.tif`).

## 4. Run each lab

Always run from inside the lab's folder so the relative `data/`, `results/` and `figures/` paths work.

| Lab | Command | Time on a laptop CPU |
|---|---|---|
| 2 | `cd lab2` then `python lab2_fingerprint_preprocessing.py --data data --out results` | under 1 min |
| 3 | `cd lab3` then `python lab3_fingerprint_matching.py --data data --out results` | about 3 min |
| 4 | `cd lab4` then `jupyter notebook Lab4_Eigenfaces.ipynb` → *Run All* | about 2 min |
| 5 | `cd lab5` then `jupyter notebook Lab5_CNN_Face_Recognition_LFW.ipynb` → *Run All* | 30–80 min (CPU); a few minutes with a GPU |
| 6 | `cd lab6` then `jupyter notebook Lab6_Iris_Recognition_CASIA.ipynb` → *Run All* | about 3 min |
| 7 | `cd lab7` then `jupyter notebook Lab7_GMM_UBM_Speaker_Verification.ipynb` → *Run All* | about 10 min |

Options:
* Lab 6 uses the first 100 CASIA subjects. Set the environment variable `N_SUBJECTS` (e.g. `N_SUBJECTS=249`)
  to use more, or `CASIA_DIR` if your CASIA folder is elsewhere.
* Lab 7 reads `LIBRI_DIR` (default `data/LibriSpeech`) if your LibriSpeech copy is elsewhere.
* Lab 5 downloads ImageNet weights for MobileNetV2 automatically from Keras on first run (about 9 MB).
* Re-running gives very similar but not always identical numbers (random initialisation, CPU threading).

To run a notebook without opening the browser:
`jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb`

## 5. Main results (as reported)

| Lab | Result |
|---|---|
| 2 | Candidate minutiae per print reduced from about 900 (raw) to 74 after enhancement |
| 3 | Aligned minutiae matcher EER 12.2% (naive matcher 39.2%) on FVC2002 DB1_B |
| 4 | PCA + 1-NN 88–90%, Fisherfaces 97.5%, verification EER 8.5% on ORL |
| 5 | MobileNetV2 transfer learning 73.7% identification on 62 LFW people, 80.1% on LFW test pairs |
| 6 | Rank-1 96.9%, EER 2.0% on 100 CASIA-Interval subjects |
| 7 | GMM-UBM EER 2.7% (K = 256, 30 s enrolment) on LibriSpeech dev-clean |

## 6. Before submitting

1. Open each `LabN_Report.docx` and replace `[Name 1 – Student ID]` … and `[Submission date]`.
2. Export to PDF from Word (File → Save As → PDF). Reports use Times New Roman 12 pt, single spacing,
   2.5 cm margins, and are within the page limits of each lab sheet.
3. Also replace the group placeholder at the top of each notebook.

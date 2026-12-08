# Explainable Federated Learning for Banglish Next-Word Prediction using BanglishBERT

CSE 400 thesis project. A next-word prediction model for **Banglish** (Bangla written in the Latin alphabet, e.g. *ami tomake onek valobashi*) that is trained with **federated learning**, so the users' text never leaves their device, and whose predictions are explained with **SHAP** and **attention**.

**Live demo:** (https://maishanoor230-banglish-keys.static.hf.space/index.html#privacy)

---

## Highlights

- **BanglishBERT** (`csebuetnlp/banglishbert_generator`) fine-tuned for next-word prediction with last-word masking.
- **Vocabulary extension:** 11,344 frequent Banglish words added as whole tokens (32,000 → 43,344). Subword pieces per word drop from 2.07 to 1.00.
- **Banglish spelling normalization:** hand-written rules plus a Banglish spelling dictionary (e.g. *akta → ekta*, *tumar → tomar*).
- **Federated learning:** FedAvg over 5 clients, with the best round chosen on validation accuracy (early stopping, patience 2).
- **Baselines:** 4-gram (backoff), LSTM, Bi-LSTM, GRU.
- **Evaluation:** Top-1/3/5, multi-reference accuracy, MRR@5, precision/recall/F1, probability of the correct word, word- and token-level perplexity, keystroke savings, chrF, CER.
- **Explainability:** exact SHAP values per context word, global SHAP by word position, and attention heatmaps.
- **Web app "Banglish Keys":** an on-screen keyboard that lights up as you type on your real keyboard and shows live next-word suggestions.

## Results

Test set, 3,000 whole-word examples (same examples for every model):

| Model | Top-1 (%) | Top-3 (%) | Top-5 (%) | Multi-ref Top-5 (%) | MRR@5 | F1 | Mean P(correct) | KSS (%) |
|---|---|---|---|---|---|---|---|---|
| BanglishBERT (pretrained) | 1.6 | 3.0 | 3.9 | 5.3 | 0.024 | 0.006 | 0.001 | 2.7 |
| BanglishBERT (centralized) | 14.0 | **24.5** | **29.9** | **38.8** | **0.198** | 0.110 | 0.072 | 29.9 |
| **BanglishBERT (federated, FedAvg)** | **14.2** | 24.2 | 29.2 | 38.2 | **0.198** | **0.114** | **0.082** | **30.0** |
| 4-gram (backoff) | 11.7 | 21.7 | 26.3 | 36.6 | 0.171 | 0.095 | 0.049 | 25.9 |
| LSTM | 11.9 | 20.9 | 26.3 | 35.1 | 0.171 | 0.083 | 0.049 | 26.7 |
| Bi-LSTM | 12.8 | 22.4 | 28.3 | 37.2 | 0.183 | 0.093 | 0.058 | 28.0 |
| GRU | 11.2 | 20.5 | 25.6 | 34.4 | 0.164 | 0.076 | 0.044 | 25.3 |

- **Federated ≈ centralized:** the federated model reaches 98.8% of the centralized Top-3 accuracy and is slightly higher on Top-1, without any client sharing its text.
- **BanglishBERT beats every baseline** on all accuracy metrics and saves about 30% of keystrokes.
- **Cost of federated learning:** 1,744 MB per round, 26.2 GB in total, and 3.6× longer training (216.7 vs 60.6 min on an RTX 4090).

The full table is in [`results/test_results_3000.csv`](results/test_results_3000.csv). The full analysis (all tables and figures) is in [`report/Chapter5_Results_and_Evaluation.pdf`](report/Chapter5_Results_and_Evaluation.pdf).

<p align="center">
  <img src="figures/test_accuracy.png" width="85%"><br>
  <em>Test-set accuracy of every model (light = Top-1, medium = Top-3, dark = Top-5)</em>
</p>

<p align="center">
  <img src="figures/fed_convergence.png" width="70%"><br>
  <em>Federated training: validation accuracy per round with early stopping</em>
</p>

<p align="center">
  <img src="figures/shap_b.png" width="45%"> <img src="figures/shap_c.png" width="45%"><br>
  <em>SHAP: which context words drive the prediction</em>
</p>

## Repository structure

```
Banglish_Next_Word_Prediction/
├── Banglish_FL_NextWord.ipynb   main notebook: data, training, federated learning, evaluation, XAI, figures
├── requirements.txt             packages for the notebook
├── app/                         "Banglish Keys" web app (FastAPI backend + HTML/JS frontend)
├── results/                     final test results (CSV)
├── figures/                     figures used in the thesis
└── report/                      Chapter 5: Results and Evaluation (PDF)
```

Not included (too large or not public): the dataset, the spelling dictionary and the trained models (`outputs/`).

## How to run

### 1. Notebook (training and evaluation, GPU recommended)

```bash
conda create -n banglish python=3.11 -y
conda activate banglish
# install PyTorch with CUDA from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
jupyter notebook Banglish_FL_NextWord.ipynb
```

1. Put the dataset `Final_Banglish_Dataset_FINAL.csv` and the dictionary `Banglish Final Dictionary.xlsx` in the same folder as the notebook.
2. Choose the kernel of the `banglish` environment and run all cells (**Kernel → Restart & Run All**).
3. Trained models, results (CSV/Excel) and figures are saved in `outputs/`.

All settings are in the **Configuration** cell. The defaults reproduce the thesis results. Set `ONLY_PREDICT = True` to skip training and only evaluate saved models.

### 2. Web app (no GPU needed)

On Windows, inside `app/`, after the notebook has created `outputs/`:

| Step | File | What it does |
|---|---|---|
| 1 | `1_setup_once.bat` | creates the Python environment and installs the packages (once) |
| 2 | `2_prepare_model.bat` | copies the trained federated model from `outputs/` into the app |
| 3 | `3_start_app.bat` | starts the app at http://localhost:8000 |

See [`app/README.md`](app/README.md) for sharing a link and publishing the app online.

## Method in short

1. **Preprocessing:** cleaning, Banglish normalization (rules + dictionary), duplicate removal, 80/10/10 split (98,548 / 12,420 / 12,370 sentences).
2. **Examples:** every word position becomes one example, e.g. `aaj shokal ta [MASK] → onek` (982,464 training examples).
3. **Centralized reference:** fine-tuning on all training data with early stopping.
4. **Federated training:** 5 IID clients, FedAvg, 2 local epochs per round. Only model weights are sent to the server.
5. **Evaluation:** the same 3,000 test examples for every model.
6. **Explainability:** SHAP and attention on the federated model.

## Tech stack

Python, PyTorch, Hugging Face Transformers, scikit-learn, Matplotlib, FastAPI, ONNX Runtime Web, HTML/CSS/JavaScript.

## Author

Maisha (GitHub: [maisha312002](https://github.com/maisha312002)). CSE 400 thesis.

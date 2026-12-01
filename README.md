# Shortcut learning in Portuguese fake news detection (Fake.Br Corpus)

Code for a set of experiments that ask one question: **does a fake news classifier trained on the [Fake.Br Corpus](https://github.com/roneysco/Fake.br-Corpus) learn veracity, or shortcuts of the corpus such as text length, writing style and source?**

The experiments compare classical classifiers on TF-IDF (Naive Bayes, linear SVM, Random Forest) and a fine-tuned BERTimbau, and test them with ablations and out-of-distribution evaluations. This repository contains only the code; results are produced by running it.

## Experiments

| ID | What it does | Where |
|---|---|---|
| E1 | TF-IDF + NB / SVM / RF on the full texts | `experiments.py` |
| E2 | (a) train and test on the size-normalized texts; (b) train on full texts, test on normalized texts | `experiments.py` |
| E3 | Classifiers that do not read the vocabulary: length only, 12 surface features, the corpus' linguistic metadata | `experiments.py` |
| E4 | BERTimbau fine-tuning on both versions, including E2b (GPU) | `notebooks/e4_bertimbau_colab.ipynb` |
| E5 | Highest-weight terms of the linear SVM | `experiments.py` |
| E6 | Leave-one-category-out | `experiments.py` |
| E7 | Removal of style markers (dating, outlet names, calls to action, signatures), with a control that removes random words of similar document frequency | `ablation.py` |
| E8 | Layered removal: most frequent words, proper names, everything together, and only the most frequent words | `ablation.py` |
| E9 | Train with true news from one outlet (G1 or Estadão), test with true news from the other | `robust.py` |
| E10 | Dietterich's paired 5×2cv test for the main comparisons | `robust.py` |
| E11 | BERTimbau on E7, E8 and E9 (GPU) | `notebooks/e11_bertimbau_bias_colab.ipynb` |

## Methodological choices

- **Pair-grouped folds.** Fake news N and true news N cover the same subject, so both always fall in the same fold. 5 folds, seed 42, every fold is 50% fake. The folds are computed in `evaluation.assign_folds` so that the Colab notebooks reproduce them exactly.
- **3,598 pairs (7,196 texts).** The corpus folders do not have exactly the same IDs (pairs 586 and 1607 are missing from `size_normalized_texts`, pairs 697 and 1468 from `full_texts`). Only the intersection is used, so the two versions are comparable text by text.
- **`n_links` is excluded from the features.** Its value is `None` in many true news and in no fake news, which is a collection artifact rather than a property of the text.
- **Fixed hyperparameters**, no search, so that differences between corpus versions are not mixed with tuning.
- The style-marker patterns in `ablation.py` are in Portuguese because they match the corpus text.

## How to run

Requires Python ≥ 3.10 and git.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts/download_data.py      # clones the corpus into data/
.\.venv\Scripts\python.exe -m fakebr run all             # E1-E3, E5-E10 (about 1h20 on a CPU)
```

On Linux/macOS use `.venv/bin/python`. Single experiments: `python -m fakebr run e1 e3`. Results go to `results/` (CSV tables, figures and per-article predictions in `results/predictions/`).

### BERTimbau (E4 and E11, Google Colab)

**E4.** Open `notebooks/e4_bertimbau_colab.ipynb` in Colab, select a T4 GPU and run all cells (about 35 min). Put the downloaded `bertimbau_*.csv` and `e4_bertimbau_per_fold.csv` in `notebooks/`, then:

```powershell
.\.venv\Scripts\python.exe scripts/process_e4.py
.\.venv\Scripts\python.exe -m fakebr compare results/predictions/normalized_LinearSVM.csv results/predictions/bertimbau_normalized.csv
```

`scripts/check_notebook_folds.py` checks that the notebook uses the same texts and folds as the local code.

**E11.** The inputs are computed locally so that Colab uses exactly the same texts and splits:

```powershell
.\.venv\Scripts\python.exe scripts/make_e11_inputs.py      # notebooks/e11_inputs.csv.gz and e11_e9_splits.json
.\.venv\Scripts\python.exe scripts/test_e11_notebook.py    # runs the notebook with an SVM instead of BERT and checks it reproduces E7/E8/E9
```

Open `notebooks/e11_bertimbau_bias_colab.ipynb` in Colab (T4 GPU, about 1h10), upload the two input files when asked, put the downloaded CSVs in `notebooks/` and run `scripts/process_e11.py` (after `run e8 e9` and `process_e4.py`).

`scripts/measure_bert_truncation.py` counts how much of each text BERTimbau sees with the 256-token limit; it needs `transformers`, which is not a project dependency.

## Layout

| Path | Contents |
|---|---|
| `src/fakebr/data.py` | Corpus loading (texts + 25 metadata fields per article) |
| `src/fakebr/features.py` | Surface features and the metadata used in E3 |
| `src/fakebr/models.py` | TF-IDF + Naive Bayes / linear SVM / Random Forest; LogReg and RF on features |
| `src/fakebr/evaluation.py` | Pair-grouped folds, metrics, McNemar's test |
| `src/fakebr/experiments.py` | E1, E2, E3, E5, E6 and the experiment registry |
| `src/fakebr/ablation.py` | E7 and E8 |
| `src/fakebr/robust.py` | E9 and E10 |
| `notebooks/` | Colab notebooks for E4 and E11 (generated by `scripts/build_e4_notebook.py` and `scripts/build_e11_notebook.py`) |
| `scripts/` | Data download, corpus inspection and alignment checks, E4/E11 helpers |

## Acknowledgements

- Fake.Br Corpus: R. A. Monteiro, R. L. S. Santos, T. A. S. Pardo, T. A. de Almeida, E. E. S. Ruiz and O. A. Vale. *Contributions to the Study of Fake News in Portuguese: New Corpus and Automatic Detection Results.* PROPOR 2018. The corpus is downloaded from its own repository and is not redistributed here.
- BERTimbau: F. Souza, R. Nogueira and R. Lotufo. *BERTimbau: Pretrained BERT Models for Brazilian Portuguese.* BRACIS 2020 ([`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased)).

## License

[MIT](LICENSE) © 2026 Vanessa Bauer

# Credit Card Fraud Detection with a Feature-Tokenized Transformer

Deep Learning, Assignment 04 (BSCS 7A, Bahria University Islamabad, H-11 Campus)
**Team:** Fasih Ud Din (01-134232-214), Mujtaba Shabbir (01-134232-260)

We rebuild a Transformer like the one in Yu et al. ([arXiv:2406.03733](https://arxiv.org/abs/2406.03733)), test it on data with the real fraud rate, and improve it.

## Results (untouched test set: 74 frauds in 42,722 rows, mean ± SD of 3 seeds)

| Model | Precision | Recall | F1 | AUPRC |
|---|---|---|---|---|
| Baseline, threshold 0.5 | 0.193 ± 0.039 | 0.851 ± 0.014 | 0.314 ± 0.053 | 0.748 ± 0.039 |
| Baseline, tuned | 0.858 ± 0.031 | 0.757 ± 0.059 | 0.803 ± 0.038 | 0.748 ± 0.039 |
| **Improved, tuned** | 0.887 ± 0.073 | 0.770 ± 0.023 | 0.823 ± 0.025 | 0.805 ± 0.018 |
| Logistic regression, tuned | 0.872 ± 0.063 | 0.734 ± 0.043 | 0.795 ± 0.014 | 0.770 ± 0.005 |
| Random forest, tuned | 0.954 ± 0.009 | 0.748 ± 0.055 | 0.838 ± 0.033 | 0.820 ± 0.011 |
| XGBoost, tuned | 0.883 ± 0.060 | 0.788 ± 0.021 | 0.832 ± 0.016 | 0.833 ± 0.002 |

Most of the F1 gain comes from tuning the threshold. The model changes raise AUPRC. Tree models still score slightly higher.

## Files

| Path | Content |
|---|---|
| `src/model.py` | Baseline and improved model |
| `src/data.py` | Loading, splitting, resampling, scaling |
| `src/train.py` | Trains one version with one seed |
| `src/classic.py` | Logistic regression, random forest, XGBoost |
| `src/evaluate.py`, `src/figures.py` | Metrics, confidence intervals, figures (run after training) |
| `run_all.sh` | Trains every Transformer version |
| `results/` | Final metrics and figures |

## How to run

1. `pip install -r requirements.txt` (Python 3.13)
2. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`. Do not upload it to GitHub.
3. One model: `python src/train.py baseline 42` or `python src/train.py improved 42`
4. Everything: `./run_all.sh`, then `python src/classic.py` (about one hour on 2 CPU cores)
5. Metrics and figures (needs every run from step 4): `python src/evaluate.py` and `python src/figures.py`

Versions for `train.py`: `protocol_a`, `baseline`, `no_iqr`, `ratio10`, `improved`.

## Attribution

- Dataset: Machine Learning Group, Université Libre de Bruxelles (Kaggle `mlg-ulb/creditcardfraud`). CSV mirror used: [nsethi31](https://github.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection).
- The feature tokenizer idea comes from the FT-Transformer (Gorishniy et al., [arXiv:2106.11959](https://arxiv.org/abs/2106.11959)).
- AI use: Claude (Anthropic) helped write and run the code, make the figures and draft the paper and slides.

# Customer Sentiment Analysis and Business Insight Engine

[![tests](https://github.com/Aranya2801/Customer-Sentiment-Analysis-and-Business-Insight-Engine/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Customer-Sentiment-Analysis-and-Business-Insight-Engine/actions/workflows/tests.yml) [![live demo](https://img.shields.io/badge/live%20demo-open-2f7a55)](https://aranya2801.github.io/Customer-Sentiment-Analysis-and-Business-Insight-Engine/)

**Live demo: [aranya2801.github.io/Customer-Sentiment-Analysis-and-Business-Insight-Engine](https://aranya2801.github.io/Customer-Sentiment-Analysis-and-Business-Insight-Engine/)**. Paste a review or upload a CSV. The shipped model runs in your browser, so nothing is sent anywhere.

This project reads customer reviews and works out three things: how the customer feels overall, which parts of the product they are talking about (fit, fabric, service, price...) and how they feel about each one, and which of those complaints cost the business the most. It comes with a CLI, a FastAPI service and a small Streamlit app, but most of the work is in the experiments. I wanted every claim in this README to come from a test set, with an error bar.

The main dataset is 22,634 women's clothing reviews from an online retailer, where each customer gave stars and separately ticked "I recommend this product". Aspect-level models are trained and tested on SemEval-2016 restaurant reviews and MAMS, which have human aspect labels.

![drivers](reports/figures/drivers.png)

## Results in short

Full tables, plots and discussion: [reports/RESULTS.md](reports/RESULTS.md).

| question | answer |
|---|---|
| Best review-level model (3-class, held-out products) | NB-SVM, TF-IDF + LR and a BiGRU are tied at 0.66-0.67 macro-F1. Paired bootstrap differences all include zero. |
| Which one is shipped | TF-IDF + LR: same accuracy, best calibrated (ECE 0.021), 56 ms per 1,000 reviews on CPU |
| Does VADER work on clothing reviews? | Not well: 0.419 macro-F1, and it almost never predicts neutral |
| Does the trained model work on other sites? | No. It beats VADER by 5 points on clothing and loses by 7-13 points on Amazon, Yelp and IMDB sentences |
| Aspect detection, SemEval-16 restaurants | 0.680 F1 (official 2016 baseline 0.599, best constrained system 0.715) |
| Aspect polarity, SemEval-16 | 84.4% per tuple (baseline 76.5, best 2016 system 88.1); 0.617 vs 0.444 on mixed-polarity sentences |
| Aspect polarity, MAMS | 0.685, where any model that ignores the aspect is capped at 0.547 |
| Biggest driver of "would not recommend" | Negative fit mention: in 17.8% of reviews, +18 points on P(not recommend), present in 48% of non-recommended reviews |
| Do stars tell the whole story? | No. 1-2 star reviews whose text reads positive are recommended 28% of the time, against 4.6% for low-star reviews overall |

## How the aspect model works

Reading the whole sentence cannot handle "I liked the atmosphere very much but the food was not worth the price": a sentence-level model has to give atmosphere and food the same label. So the polarity model first splits the sentence at contrast words, asks the category detector which clause is about the aspect in question, and classifies that clause, with the full sentence as a weaker second input. Everything is linear and trains in seconds. On sentences that mix positive and negative aspects it lifts accuracy from 0.44 to 0.62 on SemEval and from 0.47 to 0.69 on MAMS.

![aspect polarity](reports/figures/absa_mixed.png)

## Repository layout

```
csa/                 the library
  data.py            loaders for every dataset, product-level split
  text.py            sentence and clause splitting
  models.py          VADER, TF-IDF LR, NB-SVM, word-vector LR
  neural.py          BiGRU with attention (PyTorch)
  absa.py            aspect detection and the clause-level polarity model
  lexicons.py        aspect keyword lists for clothing and restaurants
  insights.py        aspect extraction, driver analysis, watchlists, star/text audit
  metrics.py         bootstrap and paired-bootstrap intervals, calibration
  analyzer.py        the trained model wrapped for the CLI, API and app
  report.py          markdown report
api/main.py          FastAPI service
dashboard/app.py     Streamlit app
web/                 the live demo page; the model runs client-side in engine.js
scripts/             data download and one script per experiment
reports/             RESULTS.md, JSON results, figures, insight tables
models/              the shipped TF-IDF model (2.4 MB)
data/processed/      the frozen train/val/test split
tests/               pytest suite, runs in CI on Linux and Windows
```

## Setup

Python 3.10 or newer. On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux use `source .venv/bin/activate` instead. `requirements.txt` is enough for the CLI, the API and the tests. To rerun the experiments you also need spaCy, PyTorch and matplotlib:

```powershell
pip install -r requirements-research.txt
```

## Using it

One review:

```powershell
python -m csa predict "Love the color but it runs two sizes small and the fabric is see-through"
```

```json
{
  "label": "neutral",
  "probs": {"negative": 0.344, "neutral": 0.445, "positive": 0.212},
  "aspects": [
    {"aspect": "color", "clause": "Love the color", "score": 0.928, "polarity": "positive"},
    {"aspect": "fit", "clause": "it runs two sizes small and the fabric is see-through.", "score": -0.423, "polarity": "negative"},
    {"aspect": "fabric", "clause": "it runs two sizes small and the fabric is see-through.", "score": -0.423, "polarity": "negative"}
  ]
}
```

Fit and fabric share one clause there because the sentence has no contrast word between them; see the limitations below.

A CSV of reviews, grouped by any column, with a check for stars that disagree with the text:

```powershell
python -m csa report my_reviews.csv --text-col text --group-col department --rating-col rating -o report.md
```

The API:

```powershell
uvicorn api.main:app --port 8000
# docs at http://localhost:8000/docs
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" `
  -Body '{"texts": ["Runs small, but the fabric is lovely."]}'
```

Endpoints: `GET /health`, `POST /predict` (sentiment and aspects for up to 2,000 texts), `POST /report` (the same summary as the CLI, as JSON or markdown).

The app: `streamlit run dashboard/app.py`. Paste a review or upload a CSV.

The [live demo](https://aranya2801.github.io/Customer-Sentiment-Analysis-and-Business-Insight-Engine/) does the same in the browser. `scripts/export_web_model.py` writes the TF-IDF vocabulary, idf weights and coefficients to `model.json`, and `web/engine.js` repeats the tokenizer, clause splitter and aspect lists in JavaScript. `tests/test_web_export.py` runs the JS under Node and checks it against the Python analyzer. In a wider one-off check on 316 texts the largest probability gap was 3e-6 and every label and aspect matched. The site is rebuilt by `.github/workflows/pages.yml` on each push that touches the model or the page. To run it locally: `python scripts/export_web_model.py web`, then `python -m http.server -d web` and open http://localhost:8000.

Docker (API only, with the committed model): `docker build -t csa .` then `docker run -p 8000:8000 csa`.

## Reproducing the results

```powershell
python scripts/run_all.py
```

This downloads the five public datasets (each pinned to a commit and checked against a sha256 in `data/checksums.txt`), rebuilds the split, runs every experiment, redraws the figures and retrains the shipped model. About 20 minutes on a 2-core laptop, about 8 with `--no-gru`. Each step can also be run on its own:

| script | what it produces |
|---|---|
| `scripts/fetch_data.py` | `data/raw/` |
| `scripts/prepare_data.py` | split file, `reports/dataset_stats.json` |
| `scripts/run_sentiment.py` | model comparison, leakage check, learning curve |
| `scripts/run_cross_domain.py` | Amazon / Yelp / IMDB transfer |
| `scripts/run_absa.py` | SemEval-16, MAMS, hotel transfer |
| `scripts/run_insights.py` | driver analysis, watchlists, star/text audit |
| `scripts/make_figures.py` | everything in `reports/figures/` |

Tests: `python -m pytest`.

## Choices worth explaining

- Split by product, not by review. A product's reviewers repeat the same complaint, and a new product is the realistic deployment case. (It turned out not to inflate scores here, which RESULTS.md reports as well.)
- Bootstrap intervals resample whole products. Resampling single reviews gives intervals that are too narrow when reviews of the same item are correlated; a test in `tests/test_core.py` checks this.
- All aspect scores used in the business analysis are cross-fitted, so no review is scored by a model that saw its product during training.
- Product watchlists use empirical-Bayes shrinkage. Otherwise products with three reviews top every list.
- The shipped model is the simplest of the tied models. Speed and calibration decided it, not 0.007 of macro-F1.

## Limitations

Sentiment labels come from star ratings, and 3 stars are treated as neutral even when the text is not. Clothing aspects come from hand-written keyword lists and are only checked indirectly; aspect polarity is checked against human labels on restaurants and hotels only. Clauses are split on contrast words, so "the color is great and the fit is awful" stays one clause. The driver analysis shows association, not cause. More in [RESULTS.md](reports/RESULTS.md#limitations).

## Data

| dataset | source | license |
|---|---|---|
| Women's E-Commerce Clothing Reviews | Kaggle, Nick Brooks (2018) | CC0 |
| Sentiment labelled sentences | Kotzias et al., KDD 2015 | research use, cite the paper |
| SemEval-2015 Task 12 and SemEval-2016 Task 5 | Pontiki et al. | research use, see the task pages |
| MAMS | Jiang et al., EMNLP 2019 | see the MAMS repository |

None of the data is stored in this repository; `scripts/fetch_data.py` downloads it from public mirrors.

## Citation

```bibtex
@misc{ghosh2026reviewinsight,
  author = {Ghosh, Aranya},
  title  = {Customer Sentiment Analysis and Business Insight Engine},
  year   = {2026},
  url    = {https://github.com/Aranya2801/Customer-Sentiment-Analysis-and-Business-Insight-Engine}
}
```

## License

MIT, see [LICENSE](LICENSE).

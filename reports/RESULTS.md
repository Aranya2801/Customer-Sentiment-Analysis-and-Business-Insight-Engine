# Results

Every number here is produced by `python scripts/run_all.py` and stored as JSON next to this file (`sentiment.json`, `cross_domain.json`, `absa.json`, `insights.json`). Intervals are 95% bootstrap intervals with 1,000 resamples. For the clothing data whole products are resampled, because reviews of the same item are not independent.

Hardware for all timings: 2 CPU cores, no GPU.

## Data

| dataset | used for | size after cleaning |
|---|---|---|
| Women's E-Commerce Clothing Reviews (Kaggle, CC0) | review sentiment, business analysis | 22,634 reviews, 1,177 products |
| Kotzias et al. (2015) labelled sentences | out-of-domain test | 1,000 each from Amazon, Yelp, IMDB |
| SemEval-2016 Task 5, English restaurants, subtask 1 | aspect detection and polarity | 1,937 train / 642 test sentences |
| SemEval-2015 Task 12, hotels test set | aspect polarity transfer | 256 sentences, 323 aspect pairs |
| MAMS aspect-category (Jiang et al., 2019) | aspect polarity on mixed sentences | 7,090 train / 901 test pairs |

Clothing cleaning: title and body are joined, 845 rows with no body and 7 exact duplicates are dropped. Labels come from stars: 1-2 negative (10.5%), 3 neutral (12.5%), 4-5 positive (77.1%).

The split is by product: 823 products for training, 118 for validation, 236 for test (17,154 / 1,650 / 3,830 reviews). The split file is committed in `data/processed/clothing_splits.csv`.

## 1. Review-level sentiment

![model comparison](figures/models.png)

| model | macro-F1 | negative-review AUROC | negative AP | ECE | ms per 1k reviews |
|---|---|---|---|---|---|
| VADER, standard thresholds | 0.419 (0.401-0.439) | 0.611 | 0.215 | n/a | 166 |
| VADER scores + LR | 0.531 (0.514-0.546) | 0.868 | 0.475 | 0.132 | 158 |
| spaCy word vectors + LR | 0.536 (0.520-0.554) | 0.863 | 0.437 | 0.041 | 165 |
| BiGRU + attention | 0.656 (0.634-0.678) | 0.944 | 0.664 | 0.066 | 383 |
| TF-IDF 1-2 grams + LR | 0.662 (0.643-0.681) | 0.941 | 0.662 | 0.021 | 56 |
| NB-SVM | 0.669 (0.648-0.689) | 0.941 | 0.657 | 0.071 | 61 |
| average of NB-SVM, TF-IDF, BiGRU | 0.671 (0.650-0.692) | 0.952 | 0.695 | 0.033 | sum of the three |

C was picked on the validation products from {0.25, 1, 4, 16}. The BiGRU (300-d embeddings from en_core_web_md, 96 hidden units per direction) early-stopped on validation macro-F1; its best epoch was the first, and training took 3 minutes.

Paired bootstrap against NB-SVM, the best single model (difference in macro-F1, 95% interval):

| model | difference |
|---|---|
| TF-IDF + LR | -0.006 (-0.023 to +0.009) |
| BiGRU + attention | -0.013 (-0.034 to +0.006) |
| average of three | +0.002 (-0.008 to +0.012) |
| VADER + LR | -0.138 (-0.161 to -0.116) |
| word vectors + LR | -0.133 (-0.153 to -0.114) |

What I take from this:

- The three trained text models are tied. None of the differences between NB-SVM, TF-IDF and the BiGRU is distinguishable from zero, and averaging them does not help either.
- TF-IDF + LR is the one I ship. It is tied on accuracy, has the lowest calibration error (0.021, see the reliability plot), and is 7 times faster than the BiGRU on CPU. A team that sets an alert threshold on P(negative) needs that threshold to mean something.
- VADER out of the box is poor on this data (0.419). It almost never predicts neutral (F1 0.036 on 3-star reviews) because 3-star clothing reviews are full of positive words: "Love the color, but it runs huge so it's going back."
- Averaged word vectors lose to bag-of-ngrams by 13 points. Word order matters a lot here ("too small" vs "small" means opposite things for a size statement).
- The neutral class is the weak spot for every model (best F1 0.45). The confusion matrix shows why: 3-star reviews are split almost evenly between looking negative and looking positive.

![confusion](figures/confusion_nbsvm.png) ![calibration](figures/reliability.png)

### Does a random split leak?

I expected it to. Reviewers of one dress repeat the same complaint, and in a random split 97% of test reviews come from a product that is also in training. It did not inflate the scores: TF-IDF gets 0.658 on a random split and 0.662 on the product split, NB-SVM 0.646 and 0.669. The two test sets are different so this is not a paired comparison, but there is no sign of the gap I was looking for. The product split is still the one used everywhere, since it is the honest setting for new products.

### How much labelled data?

![learning curve](figures/learning_curve.png)

Whole products are added in random order until the target count is reached (3 repeats per point). TF-IDF gets to 0.635 with about 4,000 reviews and to 0.652 with 8,000; the remaining 9,000 reviews add one point. VADER + LR flattens out at about 0.53 almost immediately, since it only has four features.

### Out of domain

Binary task (3-star reviews removed), models trained on clothing reviews and tested on sentences from other sites. Accuracy, 95% interval:

| model | clothing (in-domain) | Amazon phones | Yelp restaurants | IMDB movies |
|---|---|---|---|---|
| VADER, standard thresholds | 0.896 | 0.845 (0.822-0.867) | 0.817 (0.792-0.842) | 0.796 (0.771-0.820) |
| VADER + LR | 0.835 | 0.826 | 0.828 | 0.770 |
| TF-IDF + LR | 0.950 | 0.757 (0.731-0.781) | 0.688 (0.660-0.716) | 0.728 (0.699-0.757) |
| NB-SVM | 0.954 | 0.757 | 0.717 | 0.711 |
| word vectors + LR | 0.828 | 0.630 | 0.672 | 0.662 |

![cross domain](figures/cross_domain.png)

The ranking flips. TF-IDF beats VADER by 5 points on clothing and loses to it by 7 to 13 points everywhere else. It isn't a vocabulary problem: 82-88% of the tokens in the other domains are in the clothing model's vocabulary. The trained model has learned clothing-specific cues ("returning", "runs", "fabric", "unflattering") and leans on them. So the shipped model is for clothing and fashion reviews. For anything else, VADER is the safer default until there are a few thousand labelled reviews from the new domain.

## 2. Aspect-category sentiment

Reference points for SemEval-2016 English restaurants, from Pontiki et al. (2016), Table 4: aspect category (slot 1) F1 of 59.93 for the official baseline, 71.49 for the best constrained system and 73.03 for the best system overall; polarity (slot 3) accuracy of 76.48 for the baseline and 88.13 for the best system. My models use VADER's lexicon and spaCy vectors, so strictly they would count as unconstrained.

### Detection

| | SemEval-16, 12 E#A categories | SemEval-16, 6 entities | MAMS, 8 categories |
|---|---|---|---|
| keyword lists | 0.569 (0.538-0.603) | 0.670 | 0.723 |
| one-vs-rest LR, word + char n-grams | 0.680 (0.652-0.706) | 0.762 | 0.863 |

Micro-F1 over (sentence, category) pairs. The keyword baseline is the kind of "heuristic" detector a lot of review dashboards ship with; on SemEval it is below the 2016 official baseline. The linear detector with per-category thresholds (tuned by 5-fold cross-validation on the training set) lands between the official baseline and the best constrained 2016 system.

### Polarity, given the gold aspect

The question here is whether a model looks at the aspect at all. In "I liked the atmosphere very much but the food was not worth the price" the answer is positive for ambience and negative for food, and a model that reads the whole sentence must give both the same label.

`clause_lr` splits the sentence into clauses at contrast words ("but", "however", ";"), asks the category detector which clause is about the aspect, and classifies that clause, with the whole sentence as a weaker second feature set. It is trained on the same training data and nothing else.

| model | SemEval-16 accuracy | per tuple | single-polarity sentences | mixed sentences (81 pairs) | macro-F1 |
|---|---|---|---|---|---|
| majority class | 0.689 | 0.716 | 0.724 | 0.407 | 0.272 |
| VADER, whole sentence | 0.651 | 0.674 | 0.680 | 0.420 | 0.480 |
| VADER, keyword clauses | 0.661 | 0.685 | 0.683 | 0.481 | 0.499 |
| TF-IDF LR, whole sentence | 0.777 (0.746-0.808) | 0.783 | 0.817 | 0.444 | 0.590 |
| clause LR | 0.829 (0.799-0.856) | 0.844 | 0.855 | 0.617 | 0.674 |

"Per tuple" counts every gold opinion tuple once, which is how the official slot 3 accuracy is computed. On that measure the clause model gets 84.4, against 76.48 for the official baseline and 88.13 for the winning system.

On the 81 pairs from mixed sentences, the clause model fixes 19 cases the sentence model got wrong and breaks 5. The failures are informative. One is "Many people talk about the great pizza and poor service...", where both aspects are in one clause joined by "and", so there is nothing to split. Another is a long service complaint that opens with "too busy being nice to her other larger party", which reads as positive word by word.

![aspect polarity](figures/absa_mixed.png)

MAMS is the cleaner test, because every sentence has at least two aspects with different polarities. If a model gives every aspect in a sentence the same label, the best it can possibly score is 0.547.

| model | MAMS accuracy | macro-F1 |
|---|---|---|
| majority class | 0.436 | 0.202 |
| VADER, whole sentence | 0.425 | 0.420 |
| VADER, keyword clauses | 0.444 | 0.440 |
| TF-IDF LR, whole sentence | 0.466 (0.435-0.499) | 0.466 |
| clause LR | 0.685 (0.654-0.717) | 0.673 |

The clause model clears the aspect-blind ceiling by 14 points. Transformer models reported on MAMS are well above this, so 0.685 is not state of the art. It does show that a linear model with an explicit "which clause is about this aspect" step goes most of the way, at linear-model cost.

End to end (detect, then classify, then score correct (category, polarity) pairs): 0.569 F1 on SemEval-16 and 0.611 on MAMS. These are the numbers that matter for a dashboard, and they are lower than either step alone.

### Restaurants to hotels

No hotel training data at all; models trained on SemEval-16 restaurants, tested on the 323 aspect pairs of the SemEval-2015 hotel test set.

| model | accuracy | macro-F1 |
|---|---|---|
| majority class | 0.721 | 0.279 |
| VADER, whole sentence | 0.718 | 0.517 |
| TF-IDF LR, whole sentence | 0.771 | 0.546 |
| clause LR | 0.814 | 0.586 |

Hotel categories (ROOMS, FACILITIES) are unknown to the restaurant detector, so for those the clause model falls back to the whole sentence. It still comes out ahead of the sentence model by 4 points.

## 3. What drives "would not recommend" in the clothing reviews

There are no aspect labels for clothing reviews, so this part runs on keyword aspect lists (`csa/lexicons.py`) with clause polarity from the TF-IDF review model. To keep it out-of-sample, every review is scored by a model trained on the other four of five product-grouped folds. As a sanity check, the mean aspect score of a review has a Spearman correlation of 0.60 with its star rating, and the out-of-fold review accuracy is 0.83.

The outcome is the customer's own "recommended" tick box, which is separate from the stars. The model is a logistic regression of "not recommended" on negative and positive mentions of each aspect, plus department and review length. Effects are average marginal effects, i.e. how much a negative mention moves the predicted probability, with intervals from 200 product-level bootstrap resamples.

| aspect | reviews with a negative mention | added P(not recommended) | share of non-recommended reviews with it |
|---|---|---|---|
| fit | 17.8% | +0.179 (0.162-0.191) | 48.0% |
| quality | 6.7% | +0.133 (0.113-0.156) | 20.5% |
| fabric | 10.7% | +0.121 (0.107-0.137) | 29.2% |
| style | 10.8% | +0.120 (0.104-0.135) | 31.6% |
| price | 2.3% | +0.116 (0.080-0.147) | 6.8% |
| length | 4.0% | +0.078 (0.054-0.110) | 10.5% |
| color | 1.9% | +0.056 (0.023-0.092) | 5.3% |
| comfort | 0.8% | +0.020 (-0.016-0.058) | 1.9% |

![drivers](figures/drivers.png)

Fit is the problem, by a wide margin: it is both the most common complaint and the one with the largest effect, and it shows up in almost half of all non-recommended reviews. Quality complaints are rarer but nearly as costly per review. Comfort barely matters, which fits with comfort being mentioned mostly as praise.

![departments](figures/department_aspects.png)

By department, dresses have the most fit complaints (20% of reviews), tops and dresses the most style complaints (12%). Intimates have the fewest fit complaints but a similar fabric rate.

### Product watchlists

For each product with at least 15 reviews, the complaint rate is shrunk toward the catalogue rate with an empirical-Bayes beta prior, so a product with 2 complaints in 3 reviews does not top the list. Top of the fit list, catalogue rate 18.0%:

| product | class | reviews | fit complaints | raw rate | shrunk rate | not recommended |
|---|---|---|---|---|---|---|
| 1084 | Dresses | 72 | 27 | 37.5% | 27.5% | 29.2% |
| 1079 | Dresses | 59 | 22 | 37.3% | 26.4% | 35.6% |
| 1075 | Dresses | 69 | 24 | 34.8% | 26.0% | 33.3% |
| 840 | Blouses | 58 | 21 | 36.2% | 25.9% | 31.0% |
| 830 | Blouses | 105 | 32 | 30.5% | 25.2% | 19.0% |

Full lists for fit, quality and fabric are in `reports/insights/watchlist_*.csv`.

### When the stars and the text disagree

| group | reviews | ticked "recommend" |
|---|---|---|
| 4-5 stars, all | 17,442 | 98.9% |
| 4-5 stars, text reads negative (P ≥ 0.6) | 113 | 85.0% |
| 1-2 stars, all | 2,369 | 4.6% |
| 1-2 stars, text reads positive (P ≥ 0.6) | 83 | 27.7% |

The recommend box is a second opinion from the same customer, and it sides with the text far more often than chance. The highest-scoring reviews in the low-star group read like misclicked ratings: a 1-star review titled "Great dress" that ends "thrilled with purchase!" with the recommend box ticked. The high-star group is mostly people who liked the design and returned the item anyway ("loved the design ... but the dress is incredibly see-through"). Both are worth surfacing to a merchandising team, and stars alone hide them.

### Coverage of the keyword lists

After the first run only 80.2% of negative reviews had a negative aspect mention. NMF topics over the missed reviews showed body-part fit language (waist, hips, sleeves) and "holes", so I added those terms once. Coverage went to 82.7%. Of the remaining misses, 93% do mention an aspect, but the clause model scored it as neutral. Size statements are the typical case: "runs small, size up" appears in plenty of 5-star reviews, so the model treats it as information, not complaint. That is defensible, but it means the fit numbers above are a lower bound.

## Limitations

- Sentiment labels come from stars. A 3-star review is "neutral" by definition here, and many are not.
- The clothing aspect lists are hand-written and their polarity is checked only indirectly (correlation with stars, the recommend flag). SemEval and MAMS are the only places aspect polarity is checked against human labels.
- Clauses are split on contrast words only. "The color is great and the fit is awful" stays one clause, and both aspects get the same score.
- The driver analysis is associational. A negative fit mention predicts not recommending; it does not prove that fixing the fit would change the recommendation.
- One retailer, one product category, English only.

## References

- Hutto, C. J. and Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. ICWSM.
- Wang, S. and Manning, C. D. (2012). Baselines and bigrams: simple, good sentiment and topic classification. ACL.
- Kotzias, D., Denil, M., de Freitas, N. and Smyth, P. (2015). From group to individual labels using deep features. KDD.
- Pontiki, M. et al. (2015). SemEval-2015 Task 12: Aspect based sentiment analysis. SemEval.
- Pontiki, M. et al. (2016). SemEval-2016 Task 5: Aspect based sentiment analysis. SemEval.
- Jiang, Q., Chen, L., Xu, R., Ao, X. and Yang, M. (2019). A challenge dataset and effective models for aspect-based sentiment analysis. EMNLP-IJCNLP.
- Brooks, N. (2018). Women's E-Commerce Clothing Reviews. Kaggle dataset, CC0.

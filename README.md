# Walmart Sales Forecasting

**Repository:** `dsba_forecasting_project`

Project work for the DSBA Master's course - Forecasting and Predictive Analytics.

---

## 1. Overview

This project forecasts weekly Walmart sales and compares several families of forecasting methods on the same data, the same train/test split and the same metric: simple baselines, classical statistical models, machine learning, deep learning, a time-series foundation model (TimeGPT) and the ensemble that won the original 2014 Kaggle competition.

**Main finding:** with only two years of training history, getting the holiday calendar right matters more than model complexity. A simple seasonal rule that aligns Easter correctly (WMAE 2,163) performs level with the best deep learning model (2,172), and every model family improved once it was told when the holidays fall.

---

## 2. Team

- Huijie Lu
- Bhavini Madhuranath
- Bertille Mathieu
- Kabilan Periaswami
- Romain Poimboeuf
- Ruihang Wang

---

## 3. Problem Statement

**Source:** Kaggle competition [Walmart Recruiting - Store Sales Forecasting (2014)](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/overview)

**Goal:** forecast weekly sales for every (store, department) pair, paying particular attention to special events (Super Bowl, Labor Day, Thanksgiving, Christmas). Predictions must be made in one go for the next 39 weeks, with no rolling updates.

**Metric:** WMAE (Weighted Mean Absolute Error), the official Kaggle metric.

```
WMAE = sum( w_i * |actual_i - forecast_i| ) / sum( w_i )
w_i  = 5 for holiday weeks, 1 for all other weeks
```

In words: it is the average absolute forecast error in dollars, where a miss in a holiday week counts five times as much as a miss in an ordinary week.

**Why WMAE:**

- It lets us compare our scores with the competition leaderboard.
- It gives holiday weeks five times the weight because those are the weeks Walmart cares about most.
- The error is in dollars, so it is easy to read.
- Limitation: bigger departments weigh more, so MAPE is also used when comparing departments.

---

## 4. Data and Scope

**Data provided by Kaggle:**

- 45 stores, 99 departments, 3,331 store x department sales series
- 143 weeks of weekly sales history per series (Feb 2010 - Oct 2012)
- Dates of special events (holiday flag)
- Per store: type and size, plus history of fuel price, temperature, CPI and unemployment (MarkDowns only start in Nov 2011)

**Time split (weekly, one forecast origin):**

| Period | Length | Dates | Use |
|---|---|---|---|
| Train | 104 weeks | Feb 2010 - Jan 2012 | Fit every model |
| Test | 39 weeks | Feb - Oct 2012 | Has sales; used to score every model |
| Forecast | 39 weeks | Nov 2012 - Jul 2013 | Kaggle `test.csv`, no sales; the period Kaggle asks to be predicted |

**Our scope: Departments 1, 2 and 3**

- 21 of 99 departments are complete in every store and every week; Depts 1-3 are the first three of them.
- 45 stores x 3 departments = 135 series, which is 7.1% of total sales.
- Models may learn from all 45 stores, but every model is scored on **Store 1** only (Store 1 is the worked example throughout the project).

The three departments have deliberately different seasonal profiles:

- **Dept 1:** holiday-driven. Peaks at Valentine's, Easter, Halloween and Christmas.
- **Dept 2:** the largest and most stable. One Christmas peak and small weekly noise.
- **Dept 3:** one huge back-to-school peak every August (4-5 times a normal week).

Store-level features (temperature, fuel, CPI, unemployment) are not known 39 weeks ahead, so they are not used as model inputs. Only information known in advance (calendar and holidays) is used.

---

## 5. Exploratory Data Analysis - Key Findings

### Sales repeat every year

- The correlation between a week and the same week one year earlier is **0.95** (total sales, 52 pairs). The three years lie on top of each other, which means one 52-week cycle.
- Biggest weeks: Thanksgiving and the week before Christmas (up to 81M versus a 46M median week).
- Outside the holidays the level is flat, with no clear growth.

### Each department has its own profile

- **Dept 1** peaks at gift and candy holidays; Easter, Valentine's and Halloween fall in a different week each year.
- **Dept 2** is flat all year except Christmas; its weekly moves are specific to each store (store-to-store correlation 0.50).
- **Dept 3** peaks in August; the peak week shifts by about one week between years and stores.

### The holiday calendar needs fixing

- The provided "Christmas" flag sits on the wrong week. The flagged week starts on 25 Dec, after the shopping is done, and is one of the lowest weeks. The real peak is the week ending 18-24 Dec.
- Holidays that move: Easter (by up to 3 weeks), Valentine's and Halloween (by 1 week). Super Bowl, Labor Day and Thanksgiving stay aligned.

### How the findings drove the statistical modelling choices

| Finding | Decision |
|---|---|
| Bigger weeks also vary more | Model log(sales) |
| Series stationary, no trend | No regular differencing (d = 0) |
| Strong 52-week repetition | Seasonal differencing (D = 1) or a Fourier yearly curve |
| Only 2 years, so 52 yearly pairs | No seasonal AR / MA terms (P = Q = 0) |
| Christmas flag off by a week, 3 holidays move | `christmas_peak` variable plus moving-holiday dummies (SARIMAX) |

**Implications:** use a yearly seasonal component (s = 52), treat seasonal naive as the bar every model must beat, compare several models per department and combine them, and give models calendar variables for moving holidays.

---

## 6. Experimental Setup and Fairness Rules

- Same split and same 39 test weeks for every model.
- Test sales are never used for training, tuning or model choice.
- Only information known in advance (calendar and holidays) is used as input.
- All models are compared against the same naive benchmarks.
- Each model family forecasts all 39 weeks from a single origin.
- Weekly panel: every store-department pair x every week, with missing weeks filled.
- All forecasts are scored the same way on Store 1, Depts 1-3, then compared and combined.

---

## 7. Models and Results

All scores are WMAE on the 39-week test window (lower is better). The models are presented in the order of the project pipeline. Within each family, each model is introduced by what it is, how it produces a forecast, and why it was tried.

### 7.1 Baselines

Baselines are simple, fixed rules that need no training. They exist to give the metric a meaning: a WMAE of 2,800 is only good or bad relative to what a trivial rule achieves. Any model that adds complexity must beat these, or the extra effort is not justified.

**Naive (WMAE 5,751)**

The simplest possible forecast: whatever happened in the last observed week is repeated for every future week. For each department of Store 1, the sales of the last train week (2012-01-27) are copied across all 39 test weeks, which gives a flat line. It assumes there is no trend and no seasonality, so it cannot produce a single peak. The last train week is an ordinary week after the holidays, so the forecast sits at a low level and misses every holiday and seasonal peak. This is the worst score in the project and the floor against which everything else is measured.

**Seasonal Naive (WMAE 2,847)**

The forecast for each week is the actual sales of the same week one year earlier (52 weeks back). It uses the main finding of the EDA: sales repeat every year (0.95 correlation). It reproduces the yearly shape, including big peaks like Christmas and the August back-to-school peak, with no fitting at all. Its weakness is that it assumes holidays fall in the same week every year. When a holiday such as Easter moves, the peak is copied into the wrong week. It also copies last year's random noise. This is the reference every other model is compared against in the overall results.

**Seasonal Naive, 2-year average (WMAE 2,886)**

Instead of copying one past year, the forecast is the mean of the same week one year and two years earlier. The idea is to average out the random noise of any single year. The trade-off is that averaging also blends the two years together, so if a holiday peak fell in different weeks in those years, the average smears it out into two smaller bumps. Here it scores slightly worse than the single-year version.

**Seasonal Naive with Easter alignment (WMAE 2,163)**

Same idea as seasonal naive, but weeks around Easter are matched by their distance to Easter instead of their week number. For example, if the target week is the Easter week of 2012, the forecast copies the Easter week of 2011, even though that was two weeks later in the calendar. All other weeks are copied as before. This one fix of the calendar cuts the error of seasonal naive by 24% and gives the best score in the whole project, which is the central message of this work: getting the holiday in the right week matters more than model complexity.

### 7.2 Statistical Models

Classical time-series models that describe a series using its own past values and past errors, and that can be extended with calendar inputs. All of them are fitted on log(sales) so that large peak weeks do not dominate the fit, and forecasts are converted back to dollars. Each step answers what the EDA showed or what went wrong with the previous model.

**ARIMA (WMAE 4,773)**

AutoRegressive Integrated Moving Average. The next value is predicted from recent past values (the AutoRegressive part) and recent past forecast errors (the Moving Average part). The "Integrated" part means differencing the series to remove a trend; here no trend was found, so no differencing is used (d = 0). ARIMA only has a short memory: when forecasting far ahead, it drifts back to the average level of the series. In our case the forecast goes flat after 2-3 weeks and misses every peak, because ARIMA has no way of knowing that sales repeat every 52 weeks. It is the standard starting point and shows why seasonality must be modelled explicitly.

**SARIMA (WMAE 2,805)**

Seasonal ARIMA. It adds a seasonal component with a period of 52 weeks. With seasonal differencing (D = 1), the model works on the change between a week and the same week one year earlier, so the forecast is essentially "same week last year plus a small correction learned from recent weeks". Seasonal autoregressive and moving-average terms are switched off (P = Q = 0) because two years of data give only 52 yearly pairs, too few to estimate them reliably. The yearly peaks now come back and the error drops by 41% compared with ARIMA. But since the seasonal pattern is copied from last year, moving holidays land in the wrong week: SARIMA produces a "ghost" Easter peak where Easter was in 2011.

**SARIMAX (the X models)**

The X stands for eXogenous variables: extra inputs that the model is given alongside the sales history. Here the inputs are calendar variables known in advance, such as a 0/1 dummy that is 1 in the week of Easter and 0 otherwise, and a `christmas_peak` variable that fixes the mis-flagged Christmas week. The model learns how much each holiday adds to sales and applies that to the correct week in the forecast period. Two versions were built; the letter after the dash says how the yearly cycle is represented.

**SARIMAX-D (WMAE 2,615)**

D for seasonal Differencing. SARIMA, as above, plus dummy variables for the holidays that move from year to year (Easter, Valentine's and Halloween). The yearly cycle still comes from last year's values, and the dummies correct the peaks that would otherwise be misplaced.

**SARIMAX-F (WMAE 2,572)**

F for Fourier. Instead of copying last year's week, the yearly cycle is represented by a smooth curve built from sine and cosine waves of different frequencies (a Fourier series), plus dummies for all 8 holiday weeks. A smooth curve does not copy last year's random noise, which helps on the holiday-driven Dept 1, where it is the best single model. It is weaker on the stable Dept 2, whose weekly moves are specific to each store and are not smooth.

**Combination of SARIMAX-D and SARIMAX-F (WMAE 2,231)**

A simple average of the two SARIMAX forecasts. The two models make different mistakes (one is better on Dept 1, the other holds up better on Dept 2), so when averaged their errors partly cancel out. This gives the lowest error of the statistical family, 20% below SARIMA.

**Case study - Easter 2012**

Easter fell on 22 April in 2011 and on 6 April in 2012, two weeks earlier. SARIMA copies last year, so it misses the real peak and invents a ghost peak in late April. SARIMAX is told when Easter is, so the peak lands in the right week. With only two years of data, the biggest gain comes from calendar information, not from more complex time-series terms.

### 7.3 Machine Learning

Instead of describing each series with its own equation, machine learning models learn a general rule that maps input features (week of year, holiday indicators, store, department, ...) to sales. Both models below are "global": one single model is trained on Departments 1-3 of all 45 stores together, instead of one model per series. This gives the model many more examples of each seasonal pattern than any single store could provide.

**XGBoost (WMAE 2,643)**

eXtreme Gradient Boosting. The model is an ensemble of many small decision trees built one after another; each new tree is trained to correct the mistakes of the trees before it, and the final forecast is the sum of all trees. Trees split the data with rules such as "if week of year is 51 and the department is 2, sales are high". This lets the model capture non-linear patterns and interactions between features without the model form being specified in advance. A limit is that it only knows what the features tell it: a feature such as week of year cannot tell it that Easter moved.

**XGBoost with Easter (WMAE 2,581)**

Same model with one additional feature: the distance, in weeks, to Easter. Because the date of Easter changes every year, week of year alone cannot identify it; this feature lets the trees recognise the Easter peak whatever week it falls in. The error drops by 62 (about 2.3%).

**LightGBM (WMAE 2,626)**

Light Gradient Boosting Machine. The same family as XGBoost (boosted decision trees), with a faster training algorithm that groups feature values into bins and grows each tree leaf by leaf, always splitting where the error reduction is largest. Without the Easter feature, XGBoost and LightGBM give the same result: the gap of 17 (about 0.6%) is within the noise of a single run.

**LightGBM with Easter (WMAE 2,475)**

LightGBM plus the distance-to-Easter feature. It gains more from this feature than XGBoost does (improvement of 151, about 5.7%) and is the best machine learning model.

**LightGBM pooled (WMAE 2,800)**

LightGBM trained on all departments, not only Depts 1-3, with the aim of showing the model each seasonal peak more often. It performs worse than the models trained only on Depts 1-3, which suggests that data from departments with different seasonal profiles diluted rather than helped the learning.

### 7.4 Deep Learning

Neural networks that learn temporal patterns directly from sequences. Both models use LSTM layers (Long Short-Term Memory), a type of recurrent neural network with gates that decide what to remember and what to forget as it reads a sequence week by week, which lets it keep information over long stretches. Both are global models trained on many series at once.

**LSTM MIMO (WMAE 3,528)**

MIMO stands for Multi-Input Multi-Output. The network reads the last 52 weeks of sales and, in a single pass, outputs all 39 future weeks at once. It sees only the past: it does not receive the calendar, holidays or last year's values for the weeks being predicted, so it has to work out the future entirely from the shape of recent history. With two years of data this is too hard, and it is the weakest model in the project.

**LSTM Seq2Seq (WMAE 2,380)**

Sequence-to-sequence, an encoder-decoder architecture. The encoder LSTM reads the past and summarises it into a compact internal state. The decoder LSTM then steps through the 39 future weeks one at a time. At each step it is given what is already known about that week: the calendar, the holiday indicators and the Easter-aligned value of last year. Crucially, the decoder does not predict sales from scratch; it predicts a correction to last year's value. This anchors the network on the yearly pattern and lets it focus on small adjustments, and it beats MIMO by about 33%.

**MIMO and Seq2Seq ensemble (WMAE 2,545)**

Equal-weight average of the two LSTM models. The idea was that two different networks would cancel each other's errors. Instead the result is worse than Seq2Seq alone (up 165, about 7%), because MIMO is much less accurate and adds noise rather than information.

**Seq2Seq + Easter-aligned Seasonal Naive, hybrid (WMAE 2,172)**

Equal-weight average of LSTM Seq2Seq and the Easter-aligned seasonal naive baseline: half neural network, half fixed rule. It is the best deep learning result and 208 (about 9%) better than Seq2Seq alone. However, the Easter-aligned seasonal naive scores 2,163 on its own, so the hybrid is level with it (gap of about 0.4%, within the noise of a single run). The network adds little beyond what the calendar rule already provides.

### 7.5 Foundation Model (TimeGPT)

A foundation model is a large model pre-trained on a very large collection of time series from many domains, so it has already learned general patterns such as seasonality, trend and holiday-like spikes. [TimeGPT](https://www.nixtla.io/docs) is a transformer-based model offered through the Nixtla API; it is used here as a ready-made forecaster rather than trained from scratch. Two versions were tested: TimeGPT-1 and the more recent TimeGPT-2.1.

| Variant | TimeGPT-2.1 WMAE | TimeGPT-1 WMAE |
|---|---|---|
| Zero-shot | 2,661 | 3,431 |
| Fine-tuning: single store | 2,703 | 4,186 |
| Fine-tuning: pooling | **2,602** | 3,174 |

**Zero-shot**

The model is given only the sales history of each series and returns a forecast, with no training on Walmart data at all. No feature engineering and no external inputs are needed. Despite this, TimeGPT-2.1 gets a result comparable to heavily engineered models.

**Fine-tuning, single store**

Fine-tuning continues the training of the pre-trained model on our own data so that it adapts to Walmart's patterns. In this variant, each department is fine-tuned only on the history of Store 1. With just two years of one series, there is very little to learn from, and the result is not better than zero-shot (and clearly worse for TimeGPT-1), a sign of overfitting on a tiny dataset.

**Fine-tuning with pooling**

The same fine-tuning, but on a much larger training set. For each department, the training series of all 45 stores are combined. Every series is divided by its own train mean, so that large and small stores are comparable. One model is fine-tuned per department, used to forecast Store 1 for the 39 test weeks, and the output is scaled back by multiplying with Store 1's mean. Pooling gives the model 45 times more examples of each department's pattern and is the best foundation-model result.

> **Note:** TimeGPT fine-tuning uses the sales history only. Exogenous variables (calendar, holidays) cannot be used in the fine-tuning step because the provider does not support this yet, which is probably why it does not reach the models that know the Easter calendar.

### 7.6 Competition Winner (2014)

The winning approach of the original Kaggle competition, reproduced from the [public code of the winning entry](https://github.com/davidthaler/Walmart_competition_code). It does not rely on one clever model but on an unweighted average of six different components, each making different kinds of errors. Several components use these building blocks:

- **SVD (Singular Value Decomposition):** for one department, the sales of all stores are arranged in a table (stores x weeks) and decomposed into a small number of dominant patterns shared across stores. Keeping only the strongest components (12 or 15 here) removes store-specific noise. Each component is forecast separately and the results are recombined into store-level forecasts.
- **STL (Seasonal-Trend decomposition using Loess):** splits a series into a seasonal part, a trend and a remainder. The seasonal part is repeated into the future and the rest is forecast with ARIMA or ETS.
- **ETS (Error, Trend, Seasonal):** exponential smoothing, which forecasts from a weighted average of past values where recent weeks count more.

| Component | WMAE | Description |
|---|---|---|
| 1. Simple-model blend | 2,373 | Mean of three simple models |
| 2. STL + ARIMA on SVD | 2,466 | SVD with 12 components, each forecast with STL decomposition and ARIMA on the remainder |
| 3. STL + ETS on SVD | 2,497 | Same as 2, with ETS instead of ARIMA |
| 4. STL on correlated stores | 2,517 | The series of the stores most correlated with the target store are averaged to reduce noise, then forecast with STL and ETS |
| 5. Seasonal ARIMA on SVD | 2,664 | SVD with 15 components, each forecast with a seasonal ARIMA |
| 6. Fourier ARIMA | 3,095 | The yearly cycle is modelled with 12 sine/cosine pairs (as in SARIMAX-F) and ARIMA models the remaining errors |
| **Winner ensemble** | **2,327** | Unweighted average of the six components |

The ensemble beats every individual component, including the best one (2,373), which confirms the benefit of combining forecasts.

---

## 8. Overall Results

| Category | Best result | WMAE | vs Seasonal Naive |
|---|---|---|---|
| Baseline | Seasonal Naive with Easter alignment | 2,163 | -24.0% |
| Deep Learning | Seq2Seq + Easter-aligned Seasonal Naive (hybrid) | 2,172 | -23.7% |
| Statistical | Combination of SARIMAX-D and SARIMAX-F | 2,231 | -21.6% |
| Competition winner | Winner ensemble (six components) | 2,327 | -18.3% |
| Machine Learning | LightGBM (with Easter) | 2,475 | -13.1% |
| Foundation | TimeGPT-2.1, fine-tuned with pooling | 2,602 | -8.6% |
| Reference | Seasonal Naive | 2,847 | - |

All five model families beat the plain seasonal naive.

---

## 9. Key Takeaways

1. **The calendar is the biggest lever.** Aligning Easter alone cut seasonal naive's error by 24% (2,847 to 2,163). Every family improved once it knew the holidays.
2. **Combining forecasts works.** The best statistical, deep learning and competition-winner results are all averages of several forecasts, because their errors partly cancel out.
3. **Complex models need an anchor.** Seq2Seq only performed well when it learned a correction to last year. MIMO, which predicts from scratch, was the weakest model (3,528).
4. **Pooling helps high-capacity models.** Training on all 45 stores gives them enough data (TimeGPT with pooling 2,602 vs single store 2,703).

---

## 10. Limitations

- **Only two years of history.** The training data contains a single Easter in the forecast period, so moving holidays cannot be learned from data alone; they must be supplied as features.
- **One test window.** One origin, 39 weeks, one year. Gaps under about 2% are within the noise of a single run, and there is no rolling-origin backtest to confirm the ranking.
- **Narrow scope.** Depts 1-3 are 7.1% of total sales, and the test window contains no Thanksgiving or Christmas. Results may not carry over to other departments or to the Kaggle test period.
- **No external variables.** Temperature, fuel, CPI and unemployment are not known 39 weeks ahead, MarkDowns only start in Nov 2011, and TimeGPT fine-tuning cannot use them yet.

---

## 11. References

- Kaggle: [Walmart Recruiting - Store Sales Forecasting (2014)](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/overview)
- Winning entry code: [github.com/davidthaler/Walmart_competition_code](https://github.com/davidthaler/Walmart_competition_code)
- TimeGPT (Nixtla): [Nixtla documentation](https://www.nixtla.io/docs)

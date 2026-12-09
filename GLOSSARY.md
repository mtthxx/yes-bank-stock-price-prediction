# Glossary: Simple Guide to Statistical & Financial Terms

This guide explains every financial, statistical, and machine learning term used in the **Yes Bank Stock Closing Price Prediction** project in plain, everyday language.

---

## 1. Stock Market & Financial Terms

- **OHLC (`Open`, `High`, `Low`, `Close`)**
  - **Open**: The stock price at the very start of the month.
  - **High**: The highest price the stock reached at any point during that month.
  - **Low**: The lowest price the stock dropped to during that month.
  - **Close**: The final price when the month ended. This is what our model predicts.
- **Bullish vs. Bearish Month**
  - **Bullish**: A "green" or positive month where the stock finished higher than it started (`Close >= Open`).
  - **Bearish**: A "red" or negative month where the stock finished lower than it started (`Close < Open`).
- **Candlestick Chart**
  - A classic stock chart that shows all four OHLC prices in one shape: the thick **body** shows `Open` to `Close`, and the thin **wicks** (lines above and below) show the `High` and `Low`.
- **Volatility (`High_Low_Pct_Spread`)**
  - How wildly the stock price swings up and down within a month. A 15% swing means calm trading; a 234% swing (like March 2020) means extreme panic.
- **Moving Average (`MA_6M`, `MA_12M`)**
  - The average closing price over the last 6 or 12 months. It smooths out noisy bumps so you can see the real trend (going up vs. going down).
- **Death Cross**
  - A bearish warning sign on a chart when the shorter-term average (`6M`) drops below the longer-term average (`12M`), signaling a sustained downtrend.
- **Monthly Return (%)**
  - How much money you would have made or lost if you bought at the start of the month (`Open`) and sold at the end (`Close`): `(Close - Open) / Open * 100`.
- **Opening Gap (`Open_Gap_Pct`)**
  - How much the stock jumped or dropped between last month's `Close` and this month's `Open`.
- **NPA (Non-Performing Assets)**
  - Bank loans where borrowers have stopped paying back interest or principal. Rising NPAs hurt a bank's profits and stock price.
- **RBI Moratorium**
  - An emergency freeze placed by India's central bank (Reserve Bank of India) in March 2020 that temporarily capped withdrawals at Yes Bank while a rescue plan was arranged.

---

## 2. Data & Statistical Terms

- **Mean vs. Median**
  - **Mean**: The regular average (add everything up and divide by the count). Can be pulled upward by a few very high numbers.
  - **Median**: The exact middle value when all numbers are sorted. In Yes Bank's data, the mean `Close` is Rs. 105.20, while the median is Rs. 62.54 because the 2017–2018 peak pulled the average up.
- **Skewness**
  - How lopsided a distribution is. Raw stock prices are **right-skewed** (`+1.265`) because most months are under Rs. 150, with a few months reaching Rs. 350+.
- **Log Transformation (`np.log`)**
  - Taking the natural logarithm of prices. It squishes extreme high numbers closer to normal numbers (turning skewness from `1.265` down to `-0.027`) and lets the model think in **percentage changes** instead of fixed rupee steps (a 10% move at Rs. 20 is treated fairly alongside a 10% move at Rs. 300).
- **Outliers & IQR (Interquartile Range)**
  - **IQR**: The spread of the middle 50% of the data (between the 25th percentile `Q1` and 75th percentile `Q3`).
  - **Outliers**: Values unusually far above `Q3` or below `Q1`. In Yes Bank, the 2017–2018 peak prices look like outliers mathematically, but they are real historical prices, so we kept them and used a log transform instead of deleting them.
- **Correlation (`r`)**
  - A score from `-1` to `+1` measuring how closely two numbers move together:
    - `+1`: Move together in lockstep (e.g., `Close(t-1)` and `Open(t)` have `r = 0.99995`).
    - `0`: No linear relationship.
    - `-1`: Move in exact opposite directions (e.g., `Open_Position` vs. `Monthly_Return_Pct` has `r = -0.7281`).
- **Multicollinearity & VIF (Variance Inflation Factor)**
  - **Multicollinearity**: When input features are almost copies of each other (like raw `Open`, `High`, and `Low`, which all move together at `r = 0.98–0.99`). This confuses regression models and makes their weights unstable.
  - **VIF**: A score measuring how much a feature overlaps with the other inputs. A `VIF > 10` is bad (raw `Open` had `81.93`). By combining them into independent log ratios (`Log_Geom_Mid`, `Log_High_Low_Ratio`, etc.), we brought every feature's `VIF` below `1.85`.
- **Hypothesis Testing, Null Hypothesis ($H_0$), and P-Value**
  - **Null Hypothesis ($H_0$)**: The default "nothing special happened / no relationship" assumption.
  - **P-Value**: The probability of seeing our data if $H_0$ were true. When `p < 0.05` (`alpha = 0.05`), it means the pattern is very unlikely to be random luck, so we **Reject $H_0$**.
  - **Pearson Correlation Test**: Checks if two continuous numbers have a real linear relationship.
  - **Mann–Whitney U Test**: Compares two groups (e.g., Pre-Crisis vs. Post-Crisis volatility) without assuming a bell-curve distribution.
- **Heteroscedasticity**
  - When prediction errors get wider at larger prices (e.g., being off by Rs. 2 at a Rs. 20 stock vs. Rs. 30 at a Rs. 350 stock). Log-transforming the target fixes this.

---

## 3. Machine Learning & Evaluation Terms

- **Data Leakage**
  - Accidentally giving the model information during training that it wouldn't actually know in real life (like using current-month `Close` or future months' averages). We strictly avoid this by only using `Open`, `High`, `Low`, and past (`shift >= 1`) prices.
- **Chronological 80/20 Train-Test Split**
  - Instead of shuffling months randomly, we train on the **first 80%** (`Jul-05` to `Oct-17`) and test on the **last 20%** (`Nov-17` to `Nov-20`). This tests whether a model learned before the 2018 crisis can survive the crash.
- **Regularization (Ridge / L2, Lasso / L1, ElasticNet)**
  - Techniques that add a small penalty to keep model weights from growing too large or overfitting noise:
    - **Ridge (L2)**: Shrinks all weights smoothly.
    - **Lasso (L1)**: Can shrink useless feature weights all the way to zero.
    - **ElasticNet**: Combines both L1 and L2 (`l1_ratio` controls the mix, `alpha` controls total strength).
- **TimeSeriesSplit Cross-Validation (`GridSearchCV`)**
  - A way to tune model settings (`hyperparameters`) on the training data by repeatedly training on earlier months and validating on the next chunk of months — never peeking into the future.
- **Evaluation Metrics (Measured in INR after `exp()`)**
  - **RMSE (Root Mean Squared Error)**: Typical error in rupees, with extra penalty for big single-month misses. Lower is better (`Rs. 14.35`).
  - **MAE (Mean Absolute Error)**: Simple average rupee miss per month (`Rs. 9.33`).
  - **MAPE (Mean Absolute Percentage Error)**: Average miss as a percentage (`8.18%`), which treats a Rs. 15 stock and a Rs. 350 stock on equal footing.
  - **R² (R-Squared)**: Percentage of price movement explained by the model (`0.9875` = `98.75%`).
  - **Adjusted R²**: Like `R²`, but penalizes adding unnecessary features (`0.9854`).
- **Residuals**
  - The leftovers: `Actual Price - Predicted Price`. Checking residuals showed our biggest errors happened right when surprise RBI/Rana Kapoor news broke.
- **Permutation Importance**
  - Measures how much a model's accuracy (`R²`) drops if you randomly scramble one feature column. Bigger drop = more important feature (`Log_Geom_Mid` was #1).
- **Joblib (`.joblib`)**
  - A tool that saves the trained Python model to a file so it can be reloaded later to make instant predictions on new data.

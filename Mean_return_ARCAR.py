import pandas as pd
import numpy as np
from datetime import timedelta
import os
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

df = pd.read_csv(r"C:\Users\bluee\Downloads\Comb_data_clean.csv")

# Columns
cols = ["ITA.Close", "GLD.Close", "CL.F.Close", "Iron_data", "ZW.F.Close", "XLK.Close", "GSPE.Close"]

# Calculate log returns
returns = np.log(df[cols]).diff().dropna()

# ADF tests
for c in cols:
    stat, p, lags, nobs, crit, icbest = adfuller(returns[c])
    print(f"\n--- {c} ---")
    print(f"ADF stat: {stat:.4f}")
    print(f"p-value: {p:.4f}")
    for k, v in crit.items():
        print(f"{k}: {v:.4f}")

df = pd.read_csv(r"C:\Users\bluee\Downloads\Comb_data_clean.csv", parse_dates=["Index"])
df = df.set_index("Index")

returns = np.log(df[cols]).diff().dropna()

# Event dates
event_dates = pd.to_datetime([
    "2022-02-24", "2022-05-19", "2022-09-30", "2022-12-23",
    "2023-04-04", "2023-08-07", "2024-04-22", "2024-09-26",
    "2024-12-30"
])

results = []

for event in event_dates:

    # Windows
    pre_start = event - timedelta(days=34)
    pre_end = event - timedelta(days=11)
    event_start = event - timedelta(days=10)
    event_end = event + timedelta(days=10)

    # Mean return in pre-event window
    mean_pre = returns.loc[pre_start:pre_end].mean()

    # Abnormal returns
    AR = returns.loc[event_start:event_end] - mean_pre

    # Cumulative abnormal returns
    CAR = AR.cumsum()

    # Store results
    temp = pd.DataFrame({
        "EventDate": event,
        "Date": AR.index,
    })

    for c in cols:
        temp[f"AR_{c}"] = AR[c].values
        temp[f"CAR_{c}"] = CAR[c].values

    results.append(temp)

# Combine and show
event_results = pd.concat(results)
print(event_results.head(30))

event_results.to_csv(r"C:\Users\bluee\Downloads\event_AR_CAR_results.csv", index=False)
print("Saved to event_AR_CAR_results.csv")

from scipy.stats import ttest_ind

# Build event mask covering all event windows
event_mask = pd.Series(False, index=returns.index)

for event in event_dates:
    event_start = event - timedelta(days=10)
    event_end = event + timedelta(days=10)
    event_mask.loc[event_start:event_end] = True

# Separate event-window ARs vs non-event ARs
event_ARs = returns[event_mask]
non_event_ARs = returns[~event_mask]

print("Event window AR count:", len(event_ARs))
print("Non-event AR count:", len(non_event_ARs))

# Run t-test for each asset
print("\n=== T-Test: Event AR vs Non-Event AR ===")
ar_summary_results = []
for c in cols:
    t_stat, p_val = ttest_ind(event_ARs[c].dropna(), non_event_ARs[c].dropna(), equal_var=False)

    ar_summary_results.append({
        'Asset': c,
        'T_Statistic': t_stat,
        'P_Value': p_val,
        'Is_Significant': p_val < 0.05
    })

    print(f"\nAsset: {c}")
    print(f"t-stat: {t_stat:.4f}")
    print(f"p-value: {p_val:.4f}")
    if p_val < 0.05:
        print("→ Significant difference (reject H0)")
    else:
        print("→ No significant difference (fail to reject H0)")

ar_summary_df = pd.DataFrame(ar_summary_results)
print("\n\n--- AR T-Test Summary DataFrame ---")
print(ar_summary_df)


from scipy.stats import ttest_1samp
import scipy.stats as st

# Build per-event CAR totals
car_cols = [f"CAR_{c}" for c in cols]
cars_df = (
    event_results
    .sort_values(["EventDate", "Date"])
    .groupby("EventDate")[car_cols]
    .last()
)

# Rename columns
cars_df = cars_df.rename(columns=lambda x: x.replace("CAR_", ""))

# One-sample t-tests across events: H0: mean CAR = 0
print("\n=== T-Test on CAR totals across events (per asset) ===")
alpha = 0.05

# To store summary statistics
summary_results = []

for c in cols:
    x = cars_df[c].dropna().values
    n = len(x)
    print(f"\nAsset: {c}")
    print(f"Events used: {n}")
    if n < 2:
        print("Not enough events for t-test (need ≥ 2).")
        continue

    t_stat, p_val = ttest_1samp(x, popmean=0.0, nan_policy='omit')

    mean_ = np.mean(x)
    std_  = np.std(x, ddof=1)
    se_   = std_ / np.sqrt(n)

    # 95% CI for mean CAR
    ci_lo, ci_hi = st.t.interval(confidence=0.95, df=n-1, loc=mean_, scale=se_)

    # Store results in a dictionary
    result_row = {
        'Asset': c,
        'Mean_CAR': mean_,
        'Std_Dev': std_,
        'T_Statistic': t_stat,
        'P_Value': p_val,
        'CI_Lower': ci_lo,
        'CI_Upper': ci_hi,
        'Is_Significant': p_val < alpha
    }
    summary_results.append(result_row)

    print(f"Mean CAR: {mean_:.6f}")
    print(f"Std dev: {std_:.6f}")
    print(f"t-stat: {t_stat:.4f}")
    print(f"p-value: {p_val:.4f}")
    print(f"95% CI: [{ci_lo:.6f}, {ci_hi:.6f}]")

    if p_val < alpha:
        print("→ Significant non-zero mean CAR (reject H0)")
    else:
        print("→ Mean CAR not significantly different from 0 (fail to reject H0)")

# Create DataFrame from the results
summary_df = pd.DataFrame(summary_results)

print("\n\n--- Summary Statistics DataFrame ---")
print(summary_df)


CAR_Latex =summary_df.to_latex(index=False)

AR_Latex = ar_summary_df.to_latex(index=False, center=True)

print(CAR_Latex)
print(AR_Latex)
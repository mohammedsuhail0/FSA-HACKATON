"""
Hospitality Revenue Intelligence — Full Analysis Script
Hackathon 2026 | Suhail | Data Analysis Track
Run: python3 analysis.py
Requires: pandas, scikit-learn  (pip install pandas scikit-learn)
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── 1. LOAD & CLEAN ───────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv('hotel_bookings_cleaned.csv')   # use cleaned file
print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

# ── 2. KPIs ───────────────────────────────────────────────────────────────────
print("=" * 55)
print("KPIs")
print("=" * 55)
total       = len(df)
canceled    = df['is_canceled'].sum()
confirmed   = total - canceled
cancel_rate = canceled / total * 100
avg_adr     = df[df['is_canceled'] == 0]['adr'].replace(0, np.nan).dropna().mean()
avg_stay    = df[df['is_canceled'] == 0]['total_nights'].mean()
revenue_leak = 14494 * avg_adr * avg_stay   # non-refund canceled bookings

print(f"  Total bookings      : {total:>10,}")
print(f"  Confirmed           : {confirmed:>10,}")
print(f"  Canceled            : {canceled:>10,}")
print(f"  Cancellation rate   : {cancel_rate:>9.1f}%")
print(f"  Avg Daily Rate      : ${avg_adr:>9.2f}")
print(f"  Avg Stay (nights)   : {avg_stay:>9.1f}")
print(f"  Revenue Leakage     : ${revenue_leak:>9,.0f}")

# ── 3. HOTEL TYPE ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("HOTEL TYPE ANALYSIS")
print("=" * 55)
for h in ['City Hotel', 'Resort Hotel']:
    sub = df[df['hotel'] == h]
    cr  = sub['is_canceled'].mean() * 100
    adr = sub[sub['is_canceled'] == 0]['adr'].replace(0, np.nan).dropna().mean()
    print(f"  {h}")
    print(f"    Bookings        : {len(sub):,}")
    print(f"    Cancel rate     : {cr:.1f}%")
    print(f"    Avg ADR         : ${adr:.2f}")

# ── 4. DEPOSIT TYPE ───────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("DEPOSIT TYPE vs CANCELLATION  ← KEY FINDING")
print("=" * 55)
dep = df.groupby('deposit_type')['is_canceled'].agg(['sum', 'count'])
dep['cancel_rate_%'] = (dep['sum'] / dep['count'] * 100).round(1)
dep.columns = ['canceled', 'total', 'cancel_rate_%']
print(dep.to_string())
print("\n  !! Non Refund deposits cancel at 99.4% — policy is backfiring !!")

# ── 5. LEAD TIME ──────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("LEAD TIME vs CANCELLATION RATE")
print("=" * 55)
bins   = [0, 7, 30, 90, 180, 9999]
labels = ['0-7 days', '8-30 days', '31-90 days', '91-180 days', '180+ days']
df['lt_bucket'] = pd.cut(df['lead_time'], bins=bins, labels=labels)
lt = df.groupby('lt_bucket', observed=True)['is_canceled'].agg(['mean', 'count'])
lt['cancel_rate_%'] = (lt['mean'] * 100).round(1)
print(lt[['count', 'cancel_rate_%']].to_string())
print("\n  Insight: Bookings made 180+ days out cancel at 57% !")

# ── 6. MARKET SEGMENT ─────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("MARKET SEGMENT PERFORMANCE")
print("=" * 55)
ms = df.groupby('market_segment')['is_canceled'].agg(['sum', 'count'])
ms['confirmed']     = ms['count'] - ms['sum']
ms['cancel_rate_%'] = (ms['sum'] / ms['count'] * 100).round(1)
ms = ms.sort_values('confirmed', ascending=False)
print(ms[['confirmed', 'sum', 'cancel_rate_%']].to_string())
print("\n  Insight: Groups cancel at 61.1% — worse than Online TA !")

# ── 7. CUSTOMER TYPE ADR ──────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("CUSTOMER TYPE — AVG DAILY RATE")
print("=" * 55)
ct = df[df['is_canceled'] == 0].groupby('customer_type')['adr'].mean().round(2).sort_values(ascending=False)
print(ct.to_string())

# ── 8. MONTHLY TREND ──────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("MONTHLY BOOKINGS (confirmed vs canceled)")
print("=" * 55)
month_order = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
mo = df.groupby('arrival_date_month')['is_canceled'].agg(['sum', 'count'])
mo['confirmed'] = mo['count'] - mo['sum']
mo = mo.reindex(month_order)
print(mo[['confirmed', 'sum']].to_string())

# ── 9. LOGISTIC REGRESSION ────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ML — CANCELLATION PREDICTOR (Logistic Regression)")
print("=" * 55)
features = [
    'lead_time', 'total_of_special_requests', 'previous_cancellations',
    'booking_changes', 'is_repeated_guest', 'required_car_parking_spaces',
    'days_in_waiting_list', 'total_nights', 'total_guests'
]
cat_cols = ['deposit_type', 'market_segment', 'hotel', 'customer_type', 'meal']
df2 = df.copy()
for col in cat_cols:
    le = LabelEncoder()
    df2[col + '_enc'] = le.fit_transform(df2[col].astype(str))
    features.append(col + '_enc')

X = df2[features].fillna(0)
y = df2['is_canceled']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
acc = accuracy_score(y_test, model.predict(X_test))

print(f"\n  Model Accuracy : {acc * 100:.1f}%")
print("\n  Top predictors (by absolute coefficient weight):")
coef = pd.Series(model.coef_[0], index=features).abs().sort_values(ascending=False)
for feat, val in coef.head(8).items():
    print(f"    {feat:<35} {val:.4f}")

print("\n  Classification Report:")
print(classification_report(y_test, model.predict(X_test), target_names=['Confirmed', 'Canceled']))

# ── 10. SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("EXECUTIVE SUMMARY — 5 KEY FINDINGS")
print("=" * 55)
print("""
  1. CANCELLATION CRISIS
     37% of all bookings are canceled — City Hotel (41.7%)
     is far worse than Resort Hotel (27.8%).

  2. NON-REFUNDABLE DEPOSIT PARADOX  ← PUNCHLINE
     99.4% of non-refundable bookings still get canceled.
     The policy designed to protect revenue is failing.
     Revenue at risk: $5,034,122.

  3. GROUPS ARE A LIABILITY
     Group bookings cancel at 61.1% — the highest of any
     segment. Online TA (36.7%) looks better by comparison.

  4. BOOK EARLY = CANCEL LIKELY
     Bookings made 180+ days in advance cancel at 57%.
     Last-minute bookings (0-7 days) cancel at only 11%.

  5. LOYAL GUESTS ARE GOLD
     Repeated guests and guests requesting parking almost
     never cancel. Direct bookings cancel at only 15.3%.
""")

print("Analysis complete. Use these numbers in your dashboard and PPT.")

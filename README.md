# FSA Hackathon — Hospitality Revenue Intelligence

Deep analysis of 119,389 hotel booking records (from 2015–2017) revealing cancellation patterns, revenue leakage, and machine learning insights to optimize hospitality yields.

## 📁 Repository Structure

*   **[analysis.py](file:///c:/Users/Lenovo/Downloads/hack/analysis.py)**: Python data cleaning, exploratory analysis, and feature engineering script.
*   **[dashboard_1.html](file:///c:/Users/Lenovo/Downloads/hack/dashboard_1.html)**: Interactive data dashboard built with Chart.js. Visualizes booking breakdowns, lead times, deposit metrics, and monthly trends. Includes a light/dark theme toggle.
*   **[revenue_insights v1.html](file:///c:/Users/Lenovo/Downloads/hack/revenue_insights%20v1.html)**: Interactive, responsive report presenting key findings, segment breakdowns, and recommendations. Features a polished light/dark theme switch with animated SVG controls.
*   **[hotel_bookings.csv](file:///c:/Users/Lenovo/Downloads/hack/hotel_bookings.csv)**: Original raw dataset of hotel booking records.
*   **[hotel_bookings_cleaned.csv](file:///c:/Users/Lenovo/Downloads/hack/hotel_bookings_cleaned.csv)**: Processed dataset used for insights generation and modeling.

---

## 🔍 Key Findings

### 1. The Non-Refundable Deposit Paradox ⚡
Designed to protect revenue from last-minute cancellations, the hotel's non-refundable deposit policy backfired. **14,494 non-refundable bookings were canceled anyway** (99.4% cancellation rate), locking up rooms that couldn't be resold. This resulted in a leak of **$5.03M** in potential revenue.

*   *No Deposit*: 28.4% cancel rate
*   *Refundable*: 22.2% cancel rate
*   *Non-Refundable*: **99.4% cancel rate**

### 2. City Hotel vs. Resort Hotel
City Hotel suffered a **41.7% cancellation rate** (79,330 bookings), whereas Resort Hotel maintained **27.8%** (40,059 bookings). This performance gap is driven by channel mix: City Hotel is highly dependent on Online Travel Agencies (OTAs) and Group bookings, which are high-cancellation channels.

### 3. Group Bookings Segment Risk
Group bookings cancel at **61.1%** (highest of any segment) while generating the lowest average ADR at **$82.45** ($22 less per night than Transient guests). 

### 4. Lead Time Correlation
Bookings made **180+ days in advance cancel 57% of the time**, whereas bookings made **0–7 days out cancel at just 11%**. Early bookings represent aspirational planning rather than committed travel.

---

## 💡 Recommended Revenue Recovery Strategies

1.  **Kill the Non-Refundable Deposit Policy**: Replace it with a tiered deposit model (e.g., 20% upfront, fully refundable up to 14 days before arrival) to eliminate the perverse incentive structure.
2.  **Grow Direct Channels**: Shift the distribution mix towards direct bookings (which cancel at only 15.3%) by offering loyalty perks like free breakfast, room upgrades, and early check-ins.
3.  **Dynamic Lead-Time Deposits**: Demand higher deposits (e.g., 30%) for bookings made more than 90 days in advance, scaling down to 15% for shorter lead times.

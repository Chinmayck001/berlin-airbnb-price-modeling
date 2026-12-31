# Berlin Airbnb Price Analysis & Modeling

Exploratory analysis and nightly price prediction for Berlin Airbnb listings (12,376 rows, Inside Airbnb, September 2026 snapshot).

**Result:** a tuned gradient-boosting model cut test error from €74.91 (median baseline) to €38.97, about 48% lower.

## What is in this repo

- `01_data_cleaning.ipynb`: Turns the raw 90-column file into `berlin_clean.csv` (12,376 rows, 49 columns). Drops empty, URL, text, and duplicate stay-length columns; removes raw `license` and `host_name` for privacy; cleans prices, bathrooms, amenities, dates, and tenure; caps extreme `maximum_nights` at 1,125.
- `02_eda_insights.ipynb`: Checks price skew, districts, room types, guest capacity, shared bathrooms, Superhosts, host tiers, and host tenure.
- `03_modeling.ipynb`: Compares baselines and tree/linear models on `price` up to €700 (8,080 rows), tunes with 5-fold `GridSearchCV`, checks permutation importance and error slices, and saves the fitted pipeline locally with `joblib` (not committed).
- `requirements.txt`: Packages needed to run the notebooks.

## Data setup

Data: Inside Airbnb, https://insideairbnb.com/get-the-data/ (CC BY 4.0). Code is MIT licensed.

The raw `listings.csv.gz` file is not in GitHub. To run it yourself:

1. Download the Berlin `listings.csv.gz` (September 2026 snapshot) from Inside Airbnb.
2. Put it in this folder (ignored by Git).
3. Run `01_data_cleaning.ipynb`, `02_eda_insights.ipynb`, then `03_modeling.ipynb`.

Prices are in Euros (€). Raw values had a `$` sign, which I stripped during cleaning.

## Main EDA takeaways

- Prices are heavily skewed: 8,157 listings have a price (median €129.5, mean €167.6, max €10,025). Capping at €700 keeps 8,080 listings (99.1%).
- Berlin looks like two markets: stays of 1–7 nights have median prices around €147–157, while 90+ night stays are around €67. This is why `minimum_nights` matters most in the model.
- The five districts with the most listings hold 79.7%, and the three largest (Mitte, Pankow, Friedrichshain-Kreuzberg) have the highest median prices. Entire homes have a higher median price than private rooms (€154.0 vs €85.0 under €700).
- Capacity tracks price well (`accommodates` r = 0.58), and private rooms not marked as shared have a higher median price (€97.0 vs €79.0).
- Superhosts have higher median prices (€150.00 vs €116.27) and more reviews, especially on entire homes. Commercial hosts (10+ listings) and small multi-listing hosts (2–9) are more likely to have a price listed than single-listing hosts (89% and 83% vs 50%).

## Modeling results

- Split 80/20 (`random_state=42`): 6,464 train and 1,616 test rows, using 18 features (15 numeric, 3 categorical). Missing numeric values are imputed inside the pipeline after splitting for Ridge and Random Forest (HistGB handles missing values itself).
- Log-target training (`log1p` / `expm1`) reduced MAE across the untuned models and stopped Ridge from predicting negative prices (min moved from €-225.69 to €6.02).
- Dummy (Median) baseline test MAE is €74.91 (RMSE €109.12, R² -0.074).
- Tuned `HistGB` (log price) was picked using 5-fold CV (CV MAE €39.05; test MAE €38.97, RMSE €63.58, R² 0.635), about 48% lower MAE than baseline. Tuned `Random Forest` (log price) was close on test (MAE €38.42, RMSE €62.95, R² 0.643; CV €39.95).

## Drivers and where it misses

- Shuffling one column at a time on `X_test` (10 repeats), `minimum_nights` had the biggest impact (+€25.21 MAE), followed by `accommodates` (+€9.91), `room_type` (+€7.55), and `bedrooms` (+€5.95).
- Median absolute error is €23.06 (52.2% within €25, 76.4% within €50).
- Most big misses are in the 55 listings priced €400–700 (MAE €193.4, median bias +€168.8, meaning underpredicted). Entire homes and 1–7 night stays also have higher MAE than private rooms and 90+ night stays.

## Limits and next steps

- Includes post-listing/activity columns (`number_of_reviews_ltm`, `availability_365`, `review_scores_rating`), which would not exist for a brand-new listing, so this is a model for established listings.
- Only 66% of listings have a price (private rooms 57%, single-listing hosts 50%), and these are asking prices. Findings are associations, not causes.
- Uses one model for short and long stays, caps at €700, and reflects one Berlin snapshot (September 2026).
- Next things I'd check: the model without the activity columns, multiple random splits, adding `property_type_grouped`, and trying higher `max_iter` for `HistGB`.

## Install & run

```bash
pip install -r requirements.txt
jupyter lab
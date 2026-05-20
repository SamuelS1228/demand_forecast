# UIO Demand Forecast Streamlit App

This app forecasts product demand using:

- UIO by CBSA, forecast year, and vehicle age
- Probabilistic annual VMT assumptions
- Mileage-band incidence rates by product category
- Mileage-band units per repair by product category

## Model logic

For each vehicle age and product category, the app calculates:

Weighted Incident Rate = sum(VMT Probability × Incidence Rate)

Weighted Piece Rate = sum(VMT Probability × Incidence Rate × Units Per Repair)

Then final demand is:

Forecast Incidents = UIO × Weighted Incident Rate

Forecast Piece Demand = UIO × Weighted Piece Rate

## Required files

Upload these CSVs in the app:

1. `UIO_Age_Summary.csv`
2. `Incidence_By_Mileage.csv`
3. `Units_Per_Repair.csv`
4. `VMT_Distribution.csv` optional

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud deployment

1. Create a GitHub repo.
2. Upload `app.py`, `requirements.txt`, and the sample templates.
3. Go to Streamlit Community Cloud.
4. Create a new app from the repo.
5. Set the main file path to `app.py`.

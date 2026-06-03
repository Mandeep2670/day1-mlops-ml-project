# Bengaluru Real Estate Intelligence Suite

This project is a multipage Streamlit app for Bengaluru housing analytics. It combines a trained linear-regression model with dataset-driven dashboards for pricing, comparisons, recommendations, investment analysis, and model diagnostics.

## Project files

- `app.py`: landing page for the Streamlit dashboard
- `pages/`: feature pages such as Predict Price, Market Analysis, AI Assistant, and Investment Analysis
- `app_utils.py`: shared data loading, styling, model inference, reporting, and assistant logic
- `model_training.py`: retrains `model.pkl` and `columns.pkl` from `cleaned_bangalore_houses.csv`
- `cleaned_bangalore_houses.csv`: cleaned Bengaluru housing dataset used by the app
- `notebook.ipynb`: notebook-based experimentation and artifact generation history

## What the app does

- Predicts a property's fair value from locality, area, bathrooms, balconies, and BHK
- Benchmarks predictions with comparable properties and price ranges
- Compares two properties side by side
- Explores citywide and locality-level price trends
- Ranks localities by budget fit, value per sqft, and market depth
- Estimates EMI, rent potential, ROI, and future value for investment scenarios
- Shows model diagnostics such as residuals and feature contributions
- Answers real-estate questions using the dataset already bundled in the project

## How to run

1. Install the dependencies:
   `pip install -r requirements.txt`
2. Regenerate the model artifacts if needed:
   `python model_training.py`
3. Start the Streamlit app:
   `streamlit run app.py`

## Notes

- The app expects `cleaned_bangalore_houses.csv`, `model.pkl`, and `columns.pkl` in the project root.
- If `model.pkl` or `columns.pkl` are missing, run `python model_training.py`.
- The AI Assistant page is dataset-backed; it does not call an external LLM API.

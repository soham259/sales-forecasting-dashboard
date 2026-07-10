# Sales Forecasting & Demand Intelligence

## Run the dashboard locally (VS Code)

1. Open this folder in VS Code.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```
   It will open automatically at `http://localhost:8501`.

`train.csv` must stay in the same folder as `app.py` and `utils.py`.

## Files
- `analysis.ipynb` — full analysis notebook (Tasks 1–6)
- `app.py` — Streamlit dashboard (Task 7)
- `utils.py` — shared data/forecasting/clustering functions used by both `app.py` and (optionally) the notebook
- `requirements.txt` — pinned dependencies
- `summary.docx` / `summary.pdf` — 2-page executive report (Task 8)
- `train.csv` — Superstore dataset
- `charts/` — saved chart images from the notebook

## Deploy to Streamlit Community Cloud
Push this folder to a GitHub repo, then on [share.streamlit.io](https://share.streamlit.io) point a new app at `app.py` in that repo. Streamlit Cloud will install from `requirements.txt` automatically.

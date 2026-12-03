# AI Analyst — Flask, LangChain & Gemini

An end-to-end tabular data analytics application. Upload CSV or Excel data, explore data quality, generate EDA charts, ask questions in natural language, train baseline ML models, and download a machine-readable analysis report.

## Features

- CSV, XLSX and XLS uploads with size, row and column limits.
- Dashboard profiling: dimensions, data types, missing values, duplicate rows and sample data.
- Data Explorer and automated EDA with Plotly.
- AI Analyst powered by Gemini through LangChain tool-calling. Tools cover dataset overview, numeric summaries, group aggregation, top records, correlations, value counts, missing-value summaries and charts.
- Machine Learning Lab for classification and regression with train/test evaluation.
- Downloadable JSON report containing dataset profile and EDA output.
- The LLM is not given arbitrary Python, shell or SQL execution.

## Technology

Python 3.11+, Flask, Pandas, NumPy, Plotly, scikit-learn, LangChain, langchain-google-genai, Gemini API, Bootstrap and vanilla JavaScript.

## Setup (Windows PowerShell)

```powershell
git clone https://github.com/KHITOLIA/Ai_Analyst.git
cd Ai_Analyst
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Create a Google AI Studio API key at https://aistudio.google.com/apikey and add it to `.env`:

```env
SECRET_KEY=replace-with-a-long-random-secret
GOOGLE_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Keep `.env` private. Restart Flask after changing environment variables.

## Run

```powershell
python app.py
```

Open http://127.0.0.1:5000.

## Suggested workflow

1. Upload `data/sample_sales.csv` or your own CSV/XLSX/XLS file.
2. Review the dashboard and Data Explorer.
3. Run EDA to inspect distributions, relationships and outliers.
4. Open AI Analyst and ask questions using exact dataset column names, for example:
   - "Explain the structure and quality of this dataset."
   - "What is the average of Sales?"
   - "Show average Profit by Region."
   - "Find the top 5 records by Sales."
   - "Calculate correlation between Sales and Profit."
   - "Create a histogram of Sales."
5. Open Machine Learning Lab, select a target and feature columns, and train a classification or regression baseline.
6. Click Download Report on the dashboard to export the profile and EDA results as JSON.

## Machine Learning Lab

Classification reports accuracy, weighted precision, weighted recall and weighted F1. Regression reports MAE, RMSE and R². Numeric features are median-imputed and scaled; categorical features are mode-imputed and one-hot encoded. Preprocessing is fitted inside a scikit-learn Pipeline on the training split to reduce leakage. Choose Random Forest or Linear/Logistic Regression.

The lab trains a model per request and does not persist model artifacts. Test-set scores do not guarantee future performance.

## Tests

```powershell
pytest -q
```

## Deployment

For a Linux host, set secrets in the hosting provider and use a production WSGI server, for example:

```bash
gunicorn --workers 2 --bind 0.0.0.0:$PORT app:app
```

Do not use Flask's development server in production. Before multi-user production use, add authentication, per-user dataset ownership, CSRF protection, rate limiting, durable storage, upload cleanup, background jobs and HTTPS. Rotate any exposed API keys.

## Current limitations

- This repository is currently designed around one active dataset per browser session.
- Chat history is browser-side and is not persisted to a database.
- ML models are evaluated but not saved for later prediction.
- JSON report export is not a signed audit report.

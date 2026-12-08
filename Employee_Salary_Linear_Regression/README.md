# Employee Salary Prediction — Linear Regression

## Project overview
This project trains a Linear Regression model to estimate salary from years of experience and provides an interactive Streamlit dashboard.

## Files
- `Employee_Salaries.csv` — dataset (30 records)
- `train_model.py` — data loading, train/test split, model training, evaluation and model saving
- `salary_model.joblib` — saved trained model
- `app.py` — Streamlit dashboard frontend
- `requirements.txt` — required libraries

## Run in VS Code (Windows)
Open this folder in VS Code, then run these commands in the terminal:

```bash
py -m pip install -r requirements.txt
py train_model.py
py -m streamlit run app.py
```

Streamlit will provide a local URL, usually `http://localhost:8501`.

## Model workflow
1. Load and check the CSV dataset.
2. Use `YearsExperience` as X (input feature).
3. Use `Salary` as y (target).
4. Split data into 80% training and 20% testing.
5. Train `LinearRegression()`.
6. Evaluate using R², MAE and RMSE.
7. Save the trained model as `salary_model.joblib` using Joblib.
8. Load the saved model in the Streamlit app to make predictions.

## Evaluation from the included dataset
- R²: 0.902
- MAE: $6,286.45
- RMSE: $7,059.04

## Dataset note
The included CSV is a small, commonly used educational salary-vs-experience example dataset. It is suitable for demonstrating the ML workflow, but it is not a representative survey of all employee salaries. Salary values are in the dataset's original units (displayed as `$` in the dashboard for a simple demo).

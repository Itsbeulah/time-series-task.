# Time Series Forecasting Project

This project performs **time series analysis** and forecasting on monthly data from 2015–2024 using SARIMA models.

## 📂 Project Structure

time-series-task/
├─ data/ # Contains the dataset
│ └─ time_series_monthly_2015_2024.csv
├─ src/ # Python scripts for analysis
│ └─ analysis.py
├─ outputs/ # Plots and forecast results will be saved here
├─ README.md # Project documentation
└─ .gitignore # Files/folders to ignore in Git


## 📊 Features

- Decomposition of time series into **trend**, **seasonality**, and **residuals**
- **Moving average** and **exponential smoothing**
- SARIMA model training and forecasting
- Evaluation using **RMSE**
- Plots and results saved automatically

## 🛠️ Requirements

Install the required Python packages:
```bash
pip install pandas matplotlib statsmodels
How to Run

Place your dataset in the data/ folder (CSV format).

Open a terminal in the project folder.

Run:

python src/analysis.py

Outputs

Plots of decomposition, moving averages, and forecasts

CSV files with forecasted values

Outputs are saved in the outputs/ folder
Example Output

SARIMA(1, 1, 1)x(1, 1, 1, 12) RMSE: 3.924
All figures and CSVs saved to: outputs/
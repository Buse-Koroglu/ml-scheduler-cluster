import pandas as pd
from ydata_profiling import ProfileReport

df = pd.read_csv("data/processed/dataset_clean.csv")

profile = ProfileReport(df)
profile.to_file("results/reports/eda_report.html")

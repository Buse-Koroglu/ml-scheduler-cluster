import pandas as pd
from ydata_profiling import ProfileReport

df = pd.read_csv("dataset_clean.csv")

profile = ProfileReport(df)
profile.to_file("eda_report.html")

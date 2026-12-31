"""Summarize real exports, including variation in file sizes between seeds."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
m=pd.read_csv(R/'metrics.csv')
m.groupby(['sensor','rate_hz','precision']).agg(
    params=('params','first'),macs=('macs','first'),min_bytes=('size_bytes','min'),
    max_bytes=('size_bytes','max'),weight_bytes=('weight_bytes','mean'),
    estimated_activation_pair_bytes=('peak_activation_bytes','max'),
    host_median_us=('latency_us','median')).reset_index().to_csv(R/'model_cost.csv',index=False)
m.drop(columns=['test_subjects','test_cms'],errors='ignore').to_csv(R/'benchmarks.csv',index=False)

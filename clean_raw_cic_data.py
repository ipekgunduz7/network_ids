#Day and Timestamp Generation
import dask.dataframe as dd
import numpy as np
import pandas as pd
import glob
import os

files = glob.glob("MachineLearningCVE/*.csv")
print(f"📂 Found {len(files)} files. Processing...")

def get_day_from_filename(filename):
    base = os.path.basename(filename).lower()
    if "monday" in base:
        return "Monday"
    elif "tuesday" in base:
        return "Tuesday"
    elif "wednesday" in base:
        return "Wednesday"
    elif "thursday" in base:
        return "Thursday"
    elif "friday" in base:
        return "Friday"
    else:
        return "Unknown"

ddf_list = []
for f in files:
    ddf = dd.read_csv(f, blocksize=None, assume_missing=True, encoding='cp1252')
    ddf.columns = [col.strip() for col in ddf.columns]
    ddf = ddf.replace([np.inf, -np.inf], np.nan)
    ddf = ddf.dropna()

    day = get_day_from_filename(f)
    ddf['Day'] = day

    day_to_date = {
        "Monday": "2026-08-17",
        "Tuesday": "2026-08-18",
        "Wednesday": "2026-08-19",
        "Thursday": "2026-08-20",
        "Friday": "2026-08-21"
    }
    base_date = day_to_date.get(day, "2026-08-17")

    def add_timestamp(df_part):
        df_part['Timestamp'] = pd.to_datetime(base_date) + pd.to_timedelta(np.random.randint(0, 24*60, size=len(df_part)), unit='m')
        return df_part

    ddf = ddf.map_partitions(add_timestamp, meta=ddf._meta.assign(Timestamp=pd.Series(dtype='datetime64[ns]')))
    ddf_list.append(ddf)

ddf_final = dd.concat(ddf_list)

numeric_cols = [c for c in ddf_final.columns if c != 'Label' and c != 'Day' and c != 'Timestamp' and ddf_final[c].dtype in ['float64', 'int64']]
keep_cols = numeric_cols + ['Label', 'Day', 'Timestamp']

if 'Source IP' in ddf_final.columns:
    keep_cols.append('Source IP')
if 'Destination IP' in ddf_final.columns:
    keep_cols.append('Destination IP')

ddf_final = ddf_final[keep_cols]

ddf_final.to_csv("full_week_cleaned_data.csv", index=False, single_file=True, encoding='utf-8')
print("🎉 Full week cleaned with Day & Timestamp! File saved to 'full_week_cleaned_data.csv'.")
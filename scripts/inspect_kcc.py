"""Quick exploratory inspection of downloaded KCC parquet."""
import os
import pandas as pd
from huggingface_hub import hf_hub_download

os.makedirs("data/raw", exist_ok=True)
path = hf_hub_download(
    repo_id="Omegaindebt/Kisan_Call_Centre_Transcripts",
    filename="data/train-00000-of-00001.parquet",
    repo_type="dataset",
    local_dir="data/raw",
)
df = pd.read_parquet(path)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nTop 15 States:")
print(df["StateName"].value_counts().head(15))
print("\nTop 20 QueryTypes:")
print(df["QueryType"].value_counts().head(20))
print("\nTop 20 Crops:")
print(df["Crop"].value_counts().head(20))

hindi_states = {
    "UTTAR PRADESH", "MADHYA PRADESH", "BIHAR", "RAJASTHAN",
    "HARYANA", "UTTARAKHAND", "CHHATTISGARH", "JHARKHAND", "HIMACHAL PRADESH",
}
hdf = df[df["StateName"].str.upper().isin(hindi_states)]
print("\nHindi-belt rows:", len(hdf))
has_dev = hdf["QueryText"].fillna("").str.contains(r"[\u0900-\u097f]", regex=True)
print("Hindi-belt rows with Devanagari in QueryText:", has_dev.sum())
has_dev_ans = hdf["KccAns"].fillna("").str.contains(r"[\u0900-\u097f]", regex=True)
print("Hindi-belt rows with Devanagari in KccAns:", has_dev_ans.sum())

print("\nSample Devanagari queries:")
for _, r in hdf[has_dev].head(5).iterrows():
    print(f"  [{r['Crop']} | {r['QueryType']}] Q: {r['QueryText'][:120]} || A: {str(r['KccAns'])[:120]}")

print("\nSample Roman/English queries in Hindi belt:")
for _, r in hdf[~has_dev].head(5).iterrows():
    print(f"  [{r['Crop']} | {r['QueryType']}] Q: {r['QueryText'][:120]} || A: {str(r['KccAns'])[:120]}")

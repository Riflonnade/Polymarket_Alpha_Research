import pandas as pd
import re
import step2_funnel

df = pd.read_parquet("Donnees_Netoyees/market.parquet")
df = df.dropna(subset=["question"])
clean_q = df["question"].apply(step2_funnel.clean_for_clustering)
unique_q = clean_q.unique()
print(f"Total markets: {len(df)}")
print(f"Unique clean questions: {len(unique_q)}")

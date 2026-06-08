import pandas as pd
import re

df = pd.read_parquet("../Donnees_Netoyees/market.parquet")
df = df.dropna(subset=["question"])

def clean_for_clustering(text: str) -> str:
    text = re.sub(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}(?:st|nd|rd|th)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(?:January|February|March|April|May|June|July|August|September|October|November|December)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\d{1,2}(?::\d{2})?\s*(?:AM|PM)\s*(?:ET|EST|EDT|UTC)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\$[\d,]+(?:\.\d+)?', '', text)
    text = re.sub(r'\d+(?:\.\d+)?%', '', text)
    text = re.sub(r'\b202[4-9]\b', '', text)
    return re.sub(r'\s+', ' ', text).strip()

clean_q = df["question"].apply(clean_for_clustering)
unique_q = clean_q.unique()
print(f"Total markets: {len(df)}")
print(f"Unique clean questions: {len(unique_q)}")

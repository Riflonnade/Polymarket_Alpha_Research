import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import hdbscan

df = pd.read_parquet("../Donnees_Netoyees/market.parquet")
df = df.dropna(subset=["question"]).copy()

def clean_for_clustering(text: str) -> str:
    text = re.sub(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}(?:st|nd|rd|th)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(?:January|February|March|April|May|June|July|August|September|October|November|December)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\d{1,2}(?::\d{2})?\s*(?:AM|PM)\s*(?:ET|EST|EDT|UTC)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\$[\d,]+(?:\.\d+)?', '', text)
    text = re.sub(r'\d+(?:\.\d+)?%', '', text)
    text = re.sub(r'\b202[4-9]\b', '', text)
    return re.sub(r'\s+', ' ', text).strip()

corpus = df["question"].apply(clean_for_clustering).tolist()
vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
X = vectorizer.fit_transform(corpus)

svd = TruncatedSVD(n_components=30, random_state=42)
X_reduced = svd.fit_transform(X)

clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, metric='euclidean')
labels = clusterer.fit_predict(X_reduced)

print(f"Total points: {len(labels)}")
print(f"Clusters: {len(set(labels)) - 1}")
print(f"Noise points (-1): {(labels == -1).sum()}")

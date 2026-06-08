import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_parquet("../Donnees_Netoyees/market.parquet")

def clean_for_clustering(text: str) -> str:
    text = re.sub(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}(?:st|nd|rd|th)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(?:January|February|March|April|May|June|July|August|September|October|November|December)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\d{1,2}(?::\d{2})?\s*(?:AM|PM)\s*(?:ET|EST|EDT|UTC)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\$[\d,]+(?:\.\d+)?', '', text)
    text = re.sub(r'\d+(?:\.\d+)?%', '', text)
    text = re.sub(r'\b202[4-9]\b', '', text)
    return re.sub(r'\s+', ' ', text).strip()

qs = [
    "XRP Up or Down - August 27, 7AM ET",
    "Will Netflix (NFLX) close above $40 end of December?",
    "Will monthly inflation increase by 0.2% in July?",
    "Ethereum Up or Down - July 8, 1AM ET"
]

corpus = df["question"].fillna("").apply(clean_for_clustering).tolist()
vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
X = vectorizer.fit_transform(corpus)
vocab = vectorizer.get_feature_names_out()

for q in qs:
    q_c = clean_for_clustering(q)
    vec = vectorizer.transform([q_c])
    words = [vocab[i] for i in vec.nonzero()[1]]
    print(f"Q: {q}\nClean: {q_c}\nWords: {words}\n")

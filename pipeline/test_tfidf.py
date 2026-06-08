import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import step2_funnel

df = pd.read_parquet("Donnees_Netoyees/market.parquet")
q = "XRP Up or Down - August 27, 7AM ET"
q_clean = step2_funnel.clean_for_clustering(q)
print(f"Cleaned: '{q_clean}'")

vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
# fit on a subset
subset = df["question"].fillna("").apply(step2_funnel.clean_for_clustering).tolist()[:1000]
subset.append(q_clean)
X = vectorizer.fit_transform(subset)
vocab = vectorizer.get_feature_names_out()

vec = vectorizer.transform([q_clean])
words = [vocab[i] for i in vec.nonzero()[1]]
print(f"TF-IDF words for '{q_clean}': {words}")

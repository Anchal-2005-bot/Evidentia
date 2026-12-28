
import re
from rank_bm25 import BM25Okapi

# Common words that don't carry much search meaning
STOPWORDS = {
    "the", "is", "a", "an", "and", "or",
    "what", "which", "does", "do", "this",
    "that", "to", "of", "in", "for", "on",
    "how", "who", "where", "when", "with",
    "my", "your", "it", "be", "are", "was"
}

def tokenize(text):

    # Convert text to lowercase and extract words
    words = re.findall(r"\b[a-z0-9]+\b", text.lower())

    # Remove common words
    words = [word for word in words if word not in STOPWORDS]

    return words



def create_bm25_index(chunks):
    tokenized_chunks = [tokenize(chunk) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25


def keyword_search(query, bm25, chunks, top_k=10):
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for rank, i in enumerate(ranked_indices, start=1):
        results.append({
            "index": int(i),
            "text": chunks[i],
            "score": float(scores[i]),
            "rank": rank
        })

    return results

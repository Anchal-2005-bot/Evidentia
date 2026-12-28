import numpy as np


def search_documents(query, model, index, chunks, top_k=10):

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for rank, (distance, i) in enumerate(
        zip(distances[0], indices[0]), start=1
    ):

        if i != -1:
            results.append({
                "index": int(i),
                "text": chunks[i],
                "distance": float(distance),
                "rank": rank
            })

    return results
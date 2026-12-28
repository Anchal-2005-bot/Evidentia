
import faiss
import numpy as np

def create_vector_store(embeddings):
    # Convert embeddings into float32 format
    embeddings = np.array(embeddings).astype("float32")

    # Get the number of dimensions
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatL2(dimension)

    # Store embeddings
    index.add(embeddings)

    return index

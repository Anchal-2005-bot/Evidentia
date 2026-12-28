
from src.document_loader import load_pdf
from src.text_splitter import chunk_text
from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store

pages = load_pdf("data/documents/sample.pdf")

all_chunks = []

for page in pages:
    chunks = chunk_text(page["text"])
    all_chunks.extend(chunks)

model,embeddings = generate_embeddings(all_chunks)

index = create_vector_store(embeddings)

print("Total vectors stored:", index.ntotal)
print("Vector dimensions:", index.d)

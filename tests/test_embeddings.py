
from src.document_loader import load_pdf
from src.text_splitter import chunk_text
from src.embeddings import generate_embeddings

pages = load_pdf("data/documents/sample.pdf")

all_chunks = []

for page in pages:
    chunks = chunk_text(page["text"])
    all_chunks.extend(chunks)

model,embeddings = generate_embeddings(all_chunks)

print("Total chunks:", len(all_chunks))
print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0])

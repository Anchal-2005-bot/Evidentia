
from src.document_loader import load_pdf
from src.text_splitter import chunk_text

pages = load_pdf("data/documents/sample.pdf")

for page in pages:

    chunks = chunk_text(
        page["text"],
        chunk_size=500,
        overlap=100
    )

    print("Page:", page["page"])
    print("Number of chunks:", len(chunks))

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1}:")
        print(chunk[:100])

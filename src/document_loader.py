
import pymupdf

def load_pdf(file_path):

    if hasattr(file_path, "read"):
        document = pymupdf.open(
            stream=file_path.read(),
            filetype="pdf"
        )
    else:
        document = pymupdf.open(file_path)

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text()

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    document.close()

    return pages

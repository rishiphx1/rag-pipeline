"""
document_loader.py

Purpose:
Reads .txt and .pdf files from the data folder and converts them into
plain text that the rest of the RAG pipeline can use.

Next Step:
The loaded documents will be passed to chunker.py, where large documents
are split into smaller pieces.
"""

from src.pathlib import Path
from src.pypdf2 import PdfReader


def load_txt(file_path):
    """
    Read a text file and return its contents as a string.
    """
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def load_pdf(file_path):
    """
    Read a PDF file and extract text from every page.
    """
    reader = PdfReader(file_path)
    text = ""

    # PDFs can contain multiple pages.
    for page in reader.pages:
        page_text = page.extract_text()

        # Some PDF pages may not contain extractable text.
        if page_text:
            text += page_text + "\n"

    return text


def load_documents(data_folder="data"):
    """
    Load all supported documents from the data folder.

    Returns:
        List of dictionaries:
        [
            {
                "source": "filename.txt",
                "text": "document contents"
            }
        ]
    """
    documents = []

    data_path = Path(data_folder)

    for file_path in data_path.iterdir():

        # Skip folders.
        if file_path.is_dir():
            continue

        if file_path.suffix == ".txt":
            text = load_txt(file_path)

        elif file_path.suffix == ".pdf":
            text = load_pdf(file_path)

        else:
            print(f"Skipping unsupported file: {file_path.name}")
            continue

        documents.append(
            {
                "source": file_path.name,
                "text": text
            }
        )

    return documents


if __name__ == "__main__":
    docs = load_documents()

    print(f"Loaded {len(docs)} documents.\n")

    for doc in docs:
        print(f"File: {doc['source']}")
        print(f"Characters: {len(doc['text'])}")
        print("-" * 40)
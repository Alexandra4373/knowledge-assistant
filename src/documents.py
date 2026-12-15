import os
import re

from pypdf import PdfReader

MIN_TEXT_CHARS = 50


class DocumentError(Exception):
    """Raised when a file can't be processed. Its text is safe to show the user."""


def clean_text(text):
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(path, name):
    try:
        reader = PdfReader(path)
    except Exception:
        raise DocumentError(f"Could not open {name}. Is it a valid PDF?")
    if reader.is_encrypted:
        raise DocumentError(f"{name} is password-protected.")
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append({"source": name, "page": number, "text": text})
    return pages


def _read_txt(path, name):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = clean_text(f.read())
    return [{"source": name, "page": None, "text": text}] if text else []


def load_document(path):
    name = os.path.basename(path)
    extension = os.path.splitext(name)[1].lower()
    if extension == ".pdf":
        pages = _read_pdf(path, name)
    elif extension == ".txt":
        pages = _read_txt(path, name)
    else:
        raise DocumentError(f"Unsupported file type '{extension}'. Use PDF or TXT.")

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < MIN_TEXT_CHARS:
        raise DocumentError(
            f"No readable text found in {name}. Scanned PDFs are not supported."
        )
    return pages


def chunk_pages(pages, chunk_size=1000, overlap=200):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    {
                        "text": piece,
                        "source": page["source"],
                        "page": page["page"],
                        "chunk_id": len(chunks),
                    }
                )
            if start + chunk_size >= len(text):
                break
            start += chunk_size - overlap
    return chunks

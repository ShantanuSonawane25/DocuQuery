from dataclasses import dataclass

import pymupdf


class InvalidPDFError(ValueError):
    pass


class EmptyPDFError(ValueError):
    """PDF had no extractable text (often a scanned/image-only document)."""

    def __init__(self) -> None:
        super().__init__(
            "No extractable text found. Scanned or image-only PDFs require OCR before indexing."
        )


@dataclass(frozen=True)
class PageChunk:
    text: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int


def extract_page_text(pdf_bytes: bytes) -> list[tuple[int, str]]:
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.is_encrypted:
                raise InvalidPDFError("Password-protected PDFs are not supported.")
            pages = [(index + 1, page.get_text("text").strip()) for index, page in enumerate(document)]
    except InvalidPDFError:
        raise
    except Exception as error:
        raise InvalidPDFError("The uploaded file is not a readable PDF.") from error

    if not any(text for _, text in pages):
        raise EmptyPDFError()
    return pages


def chunk_pages(
    pages: list[tuple[int, str]], chunk_size: int, overlap: int
) -> list[PageChunk]:
    if chunk_size < 100:
        raise ValueError("Chunk size must be at least 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")
    chunks: list[PageChunk] = []
    for page_number, text in pages:
        if not text:
            continue
        start = 0
        while start < len(text):
            hard_end = min(start + chunk_size, len(text))
            end = hard_end
            if hard_end < len(text):
                boundary_floor = start + max(1, chunk_size // 2)
                candidates = [
                    text.rfind(separator, boundary_floor, hard_end)
                    for separator in ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")
                ]
                candidates = [candidate for candidate in candidates if candidate >= boundary_floor]
                if candidates:
                    boundary = max(candidates)
                    end = boundary + (2 if text[boundary : boundary + 2] in (". ", "? ", "! ", "; ", "\n\n") else 1)
            raw_chunk = text[start:end]
            leading_trim = len(raw_chunk) - len(raw_chunk.lstrip())
            trailing_trim = len(raw_chunk) - len(raw_chunk.rstrip())
            chunk = raw_chunk.strip()
            if chunk:
                chunks.append(
                    PageChunk(
                        chunk,
                        page_number,
                        len(chunks),
                        start + leading_trim,
                        end - trailing_trim,
                    )
                )
            if end >= len(text):
                break
            next_start = max(start + 1, end - overlap)
            while next_start < end and text[next_start].isspace():
                next_start += 1
            start = next_start
    return chunks

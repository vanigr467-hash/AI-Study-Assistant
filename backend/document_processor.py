import io
import re
from typing import List, Dict, Any, Union
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def clean_text(text: str) -> str:
    """
    Clean extracted raw PDF text by removing invalid characters,
    normalizing whitespace, and trimming trailing spaces.
    """
    if not text:
        return ""
    # Replace non-printable characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', ' ', text)
    # Replace multiple whitespaces with single space
    text = re.sub(r'[ \t]+', ' ', text)
    # Replace excessive blank lines with double newlines
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()

def extract_pdf_text(file_source: Union[bytes, io.BytesIO, str], filename: str) -> Dict[str, Any]:
    """
    Extract page-by-page text from a PDF file using PyPDF.
    
    Returns:
        dict: {
            "filename": filename,
            "page_count": total_pages,
            "pages": [{"page": 1, "text": "..."}, ...],
            "total_chars": int,
            "error": str or None
        }
    """
    try:
        if isinstance(file_source, bytes):
            stream = io.BytesIO(file_source)
        elif isinstance(file_source, str):
            stream = file_source
        else:
            stream = file_source

        reader = PdfReader(stream)
        total_pages = len(reader.pages)

        if total_pages == 0:
            return {
                "filename": filename,
                "page_count": 0,
                "pages": [],
                "total_chars": 0,
                "error": "PDF file contains zero pages."
            }

        extracted_pages = []
        total_chars = 0

        for i, page in enumerate(reader.pages):
            page_number = i + 1
            try:
                raw_text = page.extract_text() or ""
            except Exception as page_err:
                raw_text = ""
            
            cleaned = clean_text(raw_text)
            if cleaned:
                extracted_pages.append({
                    "page": page_number,
                    "text": cleaned
                })
                total_chars += len(cleaned)

        if total_chars == 0:
            return {
                "filename": filename,
                "page_count": total_pages,
                "pages": [],
                "total_chars": 0,
                "error": "No extractable text found in PDF. The document may be scanned or image-only."
            }

        return {
            "filename": filename,
            "page_count": total_pages,
            "pages": extracted_pages,
            "total_chars": total_chars,
            "error": None
        }

    except Exception as e:
        return {
            "filename": filename,
            "page_count": 0,
            "pages": [],
            "total_chars": 0,
            "error": f"Failed to parse PDF document: {str(e)}"
        }

def split_text_into_chunks(
    extraction_result: Dict[str, Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> List[Dict[str, Any]]:
    """
    Split extracted PDF pages into chunks while preserving source, page, and chunk_id metadata.
    
    Returns:
        List of dicts: [
            {
                "chunk_id": "filename_p1_c0",
                "text": "...",
                "source": "filename.pdf",
                "page": 1
            }, ...
        ]
    """
    filename = extraction_result.get("filename", "unknown.pdf")
    pages = extraction_result.get("pages", [])

    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_counter = 0

    for page_info in pages:
        page_num = page_info["page"]
        page_text = page_info["text"]

        sub_chunks = splitter.split_text(page_text)
        for idx, text_chunk in enumerate(sub_chunks):
            # Sanitize filename for chunk_id
            safe_fn = re.sub(r'[^a-zA-Z0-9_-]', '_', filename)
            chunk_id = f"{safe_fn}_p{page_num}_c{chunk_counter}"
            chunk_counter += 1

            chunks.append({
                "chunk_id": chunk_id,
                "text": text_chunk,
                "source": filename,
                "page": page_num
            })

    return chunks

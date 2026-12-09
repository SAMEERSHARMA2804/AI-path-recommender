import fitz


def extract_text_from_pdf(pdf_source):
    """Extract text from a PDF path or uploaded PDF bytes."""
    if isinstance(pdf_source, (bytes, bytearray)):
        doc = fitz.open(stream=pdf_source, filetype="pdf")
    else:
        doc = fitz.open(pdf_source)
    try:
        return "\n".join(page.get_text() for page in doc).strip()
    finally:
        doc.close()

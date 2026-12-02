"""Helpers for validating resume uploads and extracting PDF text."""

import fitz


MAX_PDF_SIZE_MB = 20
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
PDF_SIGNATURE = b"%PDF-"


def validate_upload(uploaded_file):
    """Return an error message for an unsuitable upload, or None when valid."""
    if uploaded_file is None:
        return None

    if not uploaded_file.name.lower().endswith(".pdf"):
        return "Unsupported file type. Please upload a file whose name ends in .pdf."

    if uploaded_file.size == 0:
        return "This PDF is empty. Please choose a PDF that contains your resume."

    if uploaded_file.size > MAX_PDF_SIZE_BYTES:
        return (
            f"This PDF is larger than {MAX_PDF_SIZE_MB} MB. "
            "Please upload a smaller PDF."
        )

    header = uploaded_file.getvalue()[:1024]
    if PDF_SIGNATURE not in header:
        return "This file is not a valid PDF. Please choose a valid PDF resume."

    return None


def extract_pdf_text(pdf_bytes):
    """Extract text locally with PyMuPDF and classify common PDF problems."""
    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except (fitz.FileDataError, fitz.EmptyFileError, ValueError, RuntimeError):
        return None, "This PDF could not be read. It may be damaged or invalid."

    try:
        if document.is_encrypted:
            return None, (
                "This PDF is password-protected. "
                "Remove the password and upload it again."
            )

        if document.page_count == 0:
            return None, "This PDF contains no pages."

        pages = []
        for page in document:
            page_text = page.get_text("text")
            if page_text:
                pages.append(page_text)

        combined_text = "\n\n".join(pages).strip()
        if not combined_text:
            return None, (
                "No readable text was found. This PDF may be scanned or contain "
                "only images. Please upload a text-based PDF."
            )

        return combined_text, None
    except (fitz.FileDataError, fitz.EmptyFileError, ValueError, RuntimeError):
        return None, "This PDF could not be processed. Please try another PDF."
    finally:
        document.close()

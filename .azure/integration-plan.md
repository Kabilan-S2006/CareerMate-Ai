# Integration Hand-off — CareerMate AI Phase 1

## Project
- Project folder: `/`
- Execution mode: local Streamlit app
- Start command: `.venv\Scripts\python.exe -m streamlit run app.py`
- Health endpoint: none
- Smoke check: open the local Streamlit URL and confirm the upload page loads
- Build check: `.\.venv\Scripts\python.exe -m py_compile app.py`

## Frontend
- Project folder: `/`
- Entry file: `app.py`
- Build command: none
- Dev command: `.venv\Scripts\python.exe -m streamlit run app.py`
- API seam: none
- Mock files to delete: none
- Live-data wiring: none; PDF bytes stay in memory for PyMuPDF processing

## API routes
- No application API or backend routes
- Processing method: Streamlit uploader calls local `extract_pdf_text()` in `app.py`

## Database
- None
- Migration tool: none
- Migration directory: none
- Required database environment variables: none
- Explicit requirement: create NO seed data

## PDF processing
- Library: PyMuPDF (`fitz`)
- Maximum upload size: 20 MB
- Streamlit limit: `.streamlit/config.toml` sets `maxUploadSize = 20`
- Validations:
  - `.pdf` filename
  - nonzero file size
  - maximum 20 MB
  - `%PDF-` signature
  - encrypted/password-protected PDF
  - zero pages
  - no extracted text

## Shared types
- None

## Services
- Essential: Streamlit UI, local PyMuPDF text extraction
- Enhancement: none for Phase 1

## Explicit exclusions
- Gemini
- Embeddings
- Vector search
- Resume scoring
- Resume matching
- Databases
- Phase 2 features
- External API calls

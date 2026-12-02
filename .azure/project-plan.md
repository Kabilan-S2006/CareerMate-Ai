# CareerMate AI Phase 1

**Status**: Approved
**Created**: 2026-11-29
**Mode**: Plan

## 1. Project Overview
CareerMate AI Phase 1 is a beginner-friendly Streamlit application that accepts one professional resume PDF and previews the text extracted from it with PyMuPDF.

The scope stops before scoring, matching, Gemini integration, embeddings, vector search, and any persistent candidate database.

## 2. Project Structure
- `app.py`: Streamlit entry point and application flow.
- `requirements.txt`: Python dependencies, including Streamlit and PyMuPDF.
- `README.md`: Setup, run, usage, and beginner-friendly explanations.
- `.gitignore`: Python and local environment exclusions.
- `.azure/`: Planning artifacts.

## 3. Features
- Upload one PDF resume with a Streamlit file uploader.
- Display the selected filename prominently.
- Extract text with PyMuPDF only.
- Display extracted text in a readable page or text area.
- Reject invalid or empty PDFs with clear, beginner-friendly messages.
- Reject password-protected and scanned PDFs, or PDF types whose text cannot be extracted.
- Reject unsupported file types before processing.
- Handle large PDFs with a documented file-size limit and a clear size-error message.
- Do not persist uploaded files or extracted text.
- Do not implement scoring, matching, embeddings, vector search, or AI-provider calls.

## 4. Tech Stack
- Language: Python
- Framework: Streamlit
- PDF library: PyMuPDF
- Storage: No datastore required
- Authentication: None
- Azure services: None required

## 5. User Stories
- As a job seeker, I can upload a professional resume PDF and see its filename.
- As a job seeker, I can read the text extracted from my resume.
- As a beginner, I can follow clear setup and run instructions.
- As a user, I receive a specific explanation when a PDF is invalid, empty, encrypted, scanned, unsupported, or too large.
- As a user, I can understand that this Phase 1 preview does not score or match my resume.

## 6. Design System & UI
**Component Library**: Streamlit native widgets

- Use Streamlit's native file uploader, page title, headings, alerts, expanders, and text areas.
- Keep the interface to one focused upload-and-preview page.
- Prioritize plain explanations and compact feedback over decorative styling.
- Use a clear filename heading, success/error states, and extracted-text preview.
- Hide or exclude advanced controls that do not belong to Phase 1.

## 7. Data Model
No persistent data model is required.

Each upload is held temporarily in the Streamlit session for processing and display only.

## 8. APIs
No application API or backend service is required.

Processing is performed directly in the Streamlit frontend session with local Python code and PyMuPDF.

## 9. Security
- Validate the file extension and PDF signature before extraction.
- Do not execute or persist uploaded content outside temporary processing.
- Use safe exception handling without exposing stack traces or sensitive paths.
- Detect encrypted PDFs before extraction.
- Apply a conservative maximum PDF size and explain the limit to the user.
- Do not add credentials, Gemini configuration, or external AI API calls.

## 10. Testing & Validation
- Test a valid text-based professional resume PDF.
- Test a non-PDF file, an empty file, and a renamed unsupported file.
- Test an invalid PDF and a password-protected PDF.
- Test a scanned-only PDF and verify a helpful text-not-found message.
- Test a PDF above the configured size limit.
- Verify the filename and extracted text are displayed correctly.
- Verify no data is written to a datastore or uploaded to an external service.
- Verify `README.md`, `requirements.txt`, and `.gitignore` are present and instructions are accurate.

## 11. Deployment
The Phase 1 application is intended to run locally with:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

No Azure resources or cloud deployment are required for this phase.


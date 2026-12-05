# CareerMate AI

## 1. Project overview

CareerMate AI is an AI-powered resume analysis and job-description matching
platform. It helps candidates understand resume strengths, identify skills to
address, improve resume content, and review relevant evidence for a role.

## 2. Feature overview

CareerMate AI is organized into five completed phases:

### Phase 1 — Resume PDF Extraction

- Upload a single PDF through Streamlit and extract its text locally with
  PyMuPDF.
- Validate the file type, PDF signature, size, encryption, and page content.
- Show clear feedback for invalid, empty, password-protected, or unreadable
  PDFs. Scanned/image-only documents are identified when no extractable text is
  found; OCR is not included.

### Phase 2 — AI Resume Analysis

- Request structured resume and job-description analysis through the Groq API.
- Review a resume summary, extracted skills and experience, job requirements,
  matched and missing qualifications, and practical improvement suggestions.
- Validate the response before presenting it and show user-safe API,
  connection, authentication, and rate-limit errors.
- Groq is called when the user requests analysis; the resume PDF is not
  uploaded to Groq as a file.

### Phase 3 — Semantic Resume Matching

- Split resume and job-description text into sentence-aware chunks.
- Generate local embeddings with Sentence Transformers and search resume
  evidence with FAISS.
- Review the closest resume passages for each job-description section.
- Similarity is a text-comparison measure, **not a hiring probability or a
  validated job-fit score**. The embedding model runs locally on CPU after it
  has been downloaded.

### Phase 4 — Resume Improvement Studio

- Review AI-generated, resume-grounded strengths, weak sections, questions,
  and prioritized improvement suggestions.
- Select resume bullets for AI-assisted rewriting and compare original and
  suggested wording before deciding whether to use it.
- Separate ATS keywords supported by resume evidence from terms to verify or
  learn, and review an improvement checklist.
- Prepare and download a paginated PDF report. The report is generated in
  memory and does not overwrite the uploaded resume.
- Use the Streamlit dashboard and sidebar to navigate the project pages.

### Phase 5 — Reliability and Validation

- Handle Groq rate limits with bounded retries, respect retry guidance, and
  return clear errors when waiting longer is necessary.
- Reuse successful Groq results for unchanged inputs within the current
  session to avoid duplicate calls.
- Keep the job description available when navigating between pages.
- Apply shared validation across analysis, matching, improvement, and report
  generation. Empty or whitespace-only job descriptions are rejected.
- Accept inputs up to **40,000 characters**; reject 40,001-character inputs
  without silently truncating them.
- Use Streamlit button callbacks for dashboard navigation to update the
  existing sidebar page state safely.

## 3. Screenshots

Screenshots are not currently included in this repository. Replace these
placeholders with genuine screenshots when available.

- **Dashboard:** `[Screenshot placeholder — add a dashboard image here]`
- **Resume Analyzer:** `[Screenshot placeholder — add an analyzer image here]`
- **Semantic Matching:** `[Screenshot placeholder — add a matching image here]`
- **Improvement Studio:** `[Screenshot placeholder — add a studio image here]`

## 4. Technology stack

| Technology | Use |
| --- | --- |
| Python | Application and analysis logic |
| Streamlit 1.51.0 | User interface, navigation, and session state |
| PyMuPDF 1.26.6 | Local PDF text extraction and in-memory PDF reports |
| Groq Python SDK 1.7.0 | Requested AI analysis and resume-improvement operations |
| python-dotenv 1.2.4 | Load local Groq configuration from `.env` |
| Sentence Transformers 6.3.0 | Local text embeddings |
| PyTorch 2.15.0 | Sentence Transformers runtime |
| FAISS CPU 1.16.0 | Similarity search over resume embeddings |

The default Groq model is `openai/gpt-oss-20b`. Set `GROQ_MODEL` to another
model available to your Groq account if needed. Model availability and API
pricing can change; consult [Groq's supported models](https://console.groq.com/docs/models).

## 5. Project architecture

1. **Streamlit entry point (`app.py`)** initializes session state, renders the
   sidebar, routes between pages, and coordinates extraction and analysis.
2. **UI (`ui/`)** contains the page layouts and shared visual styling.
3. **Utilities (`utils/`)** implement PDF validation/extraction, Groq
   communication and response validation, semantic matching, improvement
   recommendations, and report generation.
4. **External services and local processing:** Groq receives text when the
   user explicitly requests AI analysis or improvement. Semantic embeddings
   and FAISS matching run locally; the Sentence Transformers model is
   downloaded from Hugging Face on first use and cached outside the project.
5. **Tests (`tests/`)** exercise validation, navigation, analysis flows, and
   PDF reporting using mocks and in-memory inputs.

The app has no database or authentication system. Resume text, job-description
text, and computed results are held in Streamlit session state while the
session is active.

## 6. Project structure

```text
CareerMate-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── .azure/
│   ├── integration-plan.md
│   ├── project-plan.md
│   └── requirements.json
├── ui/
│   ├── __init__.py
│   ├── pages.py
│   └── styles.py
├── utils/
│   ├── __init__.py
│   ├── pdf_extractor.py
│   ├── groq_analyzer.py
│   ├── semantic_matcher.py
│   ├── resume_improver.py
│   └── report_generator.py
└── tests/
    ├── test_all_phases_integration.py
    ├── test_groq_analyzer.py
    ├── test_navigation.py
    ├── test_report_generator.py
    ├── test_resume_improver.py
    ├── test_semantic_integration.py
    └── test_semantic_matcher.py
```

| Path | Responsibility |
| --- | --- |
| `app.py` | Application flow, session state, navigation, and operation handlers |
| `ui/pages.py` | Dashboard, analyzer, matching, improvement, and About pages |
| `ui/styles.py` | Shared Streamlit styling |
| `utils/pdf_extractor.py` | PDF upload checks and local text extraction |
| `utils/groq_analyzer.py` | Groq configuration, requests, retries, and analysis validation |
| `utils/semantic_matcher.py` | Text cleaning/chunking, embeddings, FAISS search, and match evidence |
| `utils/resume_improver.py` | Improvement analysis, bullet rewrites, and checklist data |
| `utils/report_generator.py` | Report validation and in-memory PDF generation |
| `tests/` | Offline unit, integration, and Streamlit AppTest coverage |
| `.streamlit/config.toml` | Streamlit theme and upload-size configuration |

Create `.env` locally as described below; it is ignored by Git and is not
included in the project tree.

## 7. Installation on Windows and PowerShell

Open PowerShell in the project folder. If needed, change to your local checkout
directory first:

```powershell
Set-Location C:\path\to\CareerMate-AI
```

## 8. Virtual environment setup

Create and activate a project-local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts in the current terminal, allow them
for this process only, then activate the environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## 9. Install dependencies

With the virtual environment active and the terminal at the project root,
install the packages pinned in the actual `requirements.txt`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you do not want to activate the environment, invoke its Python executable
directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 10. Groq API key setup

1. Create an API key in your Groq account.
2. Create or edit a `.env` file in the project root.
3. Add your own key and, optionally, choose a model:

   ```dotenv
   GROQ_API_KEY=replace_with_your_own_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```

`GROQ_MODEL` is optional; the application uses `openai/gpt-oss-20b` by default.
Restart the app after changing environment settings.

The application also requires a demo access code. For local development, create
`.streamlit/secrets.toml` and add a non-empty value:

```toml
DEMO_ACCESS_CODE = "replace_with_a_private_demo_code"
```

For Streamlit Community Cloud, add `DEMO_ACCESS_CODE` in the app's Secrets
settings. The app denies access when this secret is missing or empty. Never
commit the real access code.

## 11. Run the Streamlit application

With the virtual environment active and the terminal at the project root:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The first semantic-matching request downloads
`sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. An internet
connection is required for this first download. The model runs locally on CPU
and is cached outside the project for later use.

## 12. Run the automated offline test suite

From the project root, run:

```powershell
python -m unittest discover -s tests -v
```

Alternatively, call the virtual-environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite uses mocked Groq/model responses and in-memory test inputs; it is
intended to run without making live Groq API calls or requiring a Groq API key.

## 13. Input validation and limitations

- **PDFs:** Upload one `.pdf` file at a time, up to 20 MB. Invalid files,
  empty files, encrypted PDFs, PDFs with no pages, and PDFs with no readable
  text are reported. Scanned/image-only PDFs need OCR before use; OCR is not
  implemented.
- **Text lengths:** Resume text and job descriptions are limited to 40,000
  characters. The exact limit is accepted; one character over is rejected.
  Blank and whitespace-only job descriptions are rejected across the
  analysis-related modules.
- **Semantic scores:** Scores are cosine similarity values multiplied by 100.
  They can be negative and are not probabilities, hiring predictions, or
  validated job-fit scores. Results show relative evidence; there is no fixed
  cutoff that guarantees a match.
- **Groq:** AI analysis and improvement features require a valid API key,
  internet access, and an available model. Provider limits, model availability,
  and pricing are outside the application's control.
- **Session storage:** No database or permanent candidate-data store is
  implemented. State is maintained in the active Streamlit session.
- **Reports:** PDF report inputs are validated before generation. Reports are
  created in memory and do not edit the source resume.

## 14. Security notes

- Keep the API key in the local `.env` file. Never commit `.env`, paste the
  key into source code, or include it in screenshots or logs.
- Keep `DEMO_ACCESS_CODE` in Streamlit secrets, not in source code. Never
  commit the real access code.
- `.gitignore` excludes `.env`, `.env.*`, and `.streamlit/secrets.toml`; verify
  that secrets are not staged before pushing changes.
- Resume and job-description text are sent to Groq only for features the user
  explicitly requests. Semantic matching itself runs locally after model
  download.
- Review all AI-generated analysis and suggested edits. Do not use a rewrite
  that adds unsupported experience, skills, numbers, or achievements.
- If an API key is exposed, revoke it with Groq and create a replacement.

## 15. Future improvements

These are possible next steps, not features currently included:

- Add OCR support for scanned and image-only PDFs.
- Add genuine application screenshots and a short usage walkthrough.
- Expand accessibility, multilingual, and real-world document testing.
- Explore optional authentication, persistent storage, or a hosted deployment
  if the project scope later requires them.

## 16. Author

**Kabilan S2006**

- [GitHub profile](https://github.com/Kabilan-S2006)
- [CareerMate AI repository](https://github.com/Kabilan-S2006/CareerMate-Ai)

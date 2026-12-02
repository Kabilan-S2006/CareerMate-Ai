# CareerMate AI

CareerMate AI is a beginner-friendly Streamlit app for reviewing a resume
against an internship or job description.

## Features

### Phase 1

- Upload one resume PDF and see its filename.
- Extract and preview text with PyMuPDF.
- Show understandable errors for unsupported, invalid, empty, encrypted, and
  scanned PDFs.
- Limit PDF uploads to 20 MB.

### Phase 2

- Analyze resume text and a pasted job description using the Groq API.
- Summarize the resume and list its skills, education, projects, and experience.
- Extract the job title, required and preferred skills, responsibilities, and
  experience requirements.
- Show matching and missing skills, relevant projects, unclear qualifications,
  and practical resume suggestions.
- Use structured JSON responses and validate their shape before displaying them.
- Do not invent qualifications or show a match score. Skill overlap is not a
  complete semantic match.

The app sends the resume text and job description to Groq only after you click
**Analyze Resume**. The app does not save either document.

## Project files

```text
CareerMate-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
├── utils/
│   ├── __init__.py
│   ├── pdf_extractor.py
│   └── groq_analyzer.py
└── tests/
    └── test_groq_analyzer.py
```

- `app.py` — Streamlit interface and application flow.
- `utils/pdf_extractor.py` — validates PDF uploads and extracts resume text.
- `utils/groq_analyzer.py` — securely calls Groq and checks the AI response.
- `utils/__init__.py` — marks `utils` as a Python package.
- `requirements.txt` — Python packages needed by the app.
- `.env` — local Groq settings; never commit this file.
- `.gitignore` — excludes `.env`, virtual environments, and generated files.
- `tests/test_groq_analyzer.py` — offline tests for analysis validation and errors.
- `.streamlit/config.toml` — keeps Streamlit's upload size limit aligned with
  the 20 MB PDF limit.

## Technology

- Python
- Streamlit
- PyMuPDF
- Groq Python SDK
- python-dotenv

The default model is `openai/gpt-oss-20b`. Change `GROQ_MODEL` in `.env` to
configure a different model available to your Groq account. Groq's current
model list and prices can change; check
[Groq's supported models](https://console.groq.com/docs/models). API usage may
cost money; this model is not guaranteed to be free.

## Installation on Windows

Open the project folder in VS Code. In **Terminal → New Terminal**, run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, you can allow scripts for the
current terminal with:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Or run Python commands using `.venv\Scripts\python.exe` without activating the
environment.

## Configure the Groq API key

1. Create an API key in your Groq account.
2. Open the `.env` file in the project folder.
3. Set the values without quotes:

   ```text
   GROQ_API_KEY=put_your_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   ```

4. Save the file and restart Streamlit if it was already running.

Never paste your real API key into source code, screenshots, chat, logs, or a
GitHub commit. `.gitignore` excludes `.env` and `.env.*`; verify that the file
is not staged before publishing. If a key is exposed, revoke it in Groq and
create a new one. Do not share your key with Copilot.

## Run the application

With `.venv` active, run:

```powershell
streamlit run app.py
```

Open the local address printed in the terminal, usually
`http://localhost:8501`.

## Analyze a resume

1. Upload a text-based PDF resume (up to 20 MB).
2. Check the filename and, if desired, expand **View extracted resume text**.
3. Paste the internship/job description, including its title, skills,
   responsibilities, and experience requirements.
4. Click **Analyze Resume** and wait for the results.
5. Review the resume analysis, job requirements, comparison, and suggestions.

Resume text and job descriptions are limited to 40,000 characters each. The app
shows an error instead of silently truncating longer inputs. Scanned PDFs need
OCR before their text can be analyzed; OCR is not included in this phase.

## Test without using the Groq API

Run the offline tests from the project folder:

```powershell
python -m unittest discover -s tests -v
```

These tests do not require a Groq API key or send data to the network.

## Manual end-to-end testing

Use your own resume PDF and a sample internship description, then follow the
five steps in **Analyze a resume**. Confirm that the summary and listed skills
are supported by the resume, that job requirements are separated into required
and preferred skills, and that matching/missing items and suggestions appear.
Suggestions are prompts for truthful edits, not claims that you already have a
missing skill or achievement.

To check input and API errors, try a scanned PDF, leave the job description
blank, temporarily clear the key in `.env`, and restore the correct key after
the test. A deliberately invalid key and a rate-limited account should show
safe messages without printing the key. An offline test run can verify local
validation; testing Groq's live rate-limit response requires an API request.

## Scope

This project does not include Gemini, embeddings, vector databases, semantic
similarity scores, interview question generation, multiple-job comparison,
authentication, database storage, or cloud deployment.

"""CareerMate AI: upload a resume and compare it with a job description."""

import streamlit as st

from utils.groq_analyzer import (
    AnalysisError,
    EmptyJobDescriptionError,
    EmptyResumeError,
    analyze_resume_and_job,
)
from utils.pdf_extractor import (
    MAX_PDF_SIZE_MB,
    extract_pdf_text,
    validate_upload,
)


def show_list(title, items):
    """Display a heading and a list, including a helpful empty state."""
    st.markdown(f"**{title}**")
    if items:
        st.write(items)
    else:
        st.caption("Nothing was clearly identified in the provided text.")


def show_analysis(analysis):
    """Display each part of the structured Groq response."""
    resume = analysis["resume"]
    job = analysis["job_description"]
    comparison = analysis["comparison"]
    suggestions = analysis["suggestions"]

    st.header("Resume analysis")
    st.write(resume["summary"])
    resume_columns = st.columns(2)
    with resume_columns[0]:
        show_list("Technical skills", resume["technical_skills"])
        show_list("Programming languages", resume["programming_languages"])
        show_list("Soft skills", resume["soft_skills"])
        show_list("Relevant experience", resume["relevant_experience"])
    with resume_columns[1]:
        show_list("Tools and technologies", resume["tools_and_technologies"])
        show_list("Education", resume["education"])
        show_list("Projects", resume["projects"])

    st.header("Job description analysis")
    st.markdown(f"**Job title:** {job['job_title'] or 'Not specified'}")
    st.write(job["summary"])
    job_columns = st.columns(2)
    with job_columns[0]:
        show_list("Required technical skills", job["required_technical_skills"])
        show_list("Preferred skills", job["preferred_skills"])
    with job_columns[1]:
        show_list("Responsibilities", job["responsibilities"])
        show_list("Experience requirements", job["experience_requirements"])

    st.header("Resume and job comparison")
    metric_columns = st.columns(2)
    metric_columns[0].metric(
        "Matching technical skills",
        len(comparison["matching_technical_skills"]),
    )
    metric_columns[1].metric(
        "Missing technical skills",
        len(comparison["missing_technical_skills"]),
    )
    st.caption(
        "These counts are based on the AI's text comparison. They are not a "
        "complete semantic match or a prediction of hiring success."
    )

    comparison_columns = st.columns(2)
    with comparison_columns[0]:
        show_list(
            "Matching technical skills",
            comparison["matching_technical_skills"],
        )
        show_list("Matching soft skills", comparison["matching_soft_skills"])
        show_list(
            "Relevant resume projects",
            comparison["relevant_resume_projects"],
        )
    with comparison_columns[1]:
        show_list(
            "Missing technical skills",
            comparison["missing_technical_skills"],
        )
        show_list(
            "Missing or unclear qualifications",
            comparison["missing_or_unclear_qualifications"],
        )
        show_list("Areas to improve", comparison["areas_to_improve"])

    st.header("Resume improvement suggestions")
    suggestion_columns = st.columns(2)
    with suggestion_columns[0]:
        show_list("Skills to highlight", suggestions["skills_to_highlight"])
        show_list(
            "Projects to highlight",
            suggestions["relevant_projects_to_highlight"],
        )
        show_list("Sections to improve", suggestions["sections_to_improve"])
    with suggestion_columns[1]:
        show_list(
            "Keywords to consider",
            suggestions["keywords_to_consider"],
        )
        show_list(
            "Possible description improvements",
            suggestions["description_rewrites"],
        )


st.set_page_config(
    page_title="CareerMate AI — Resume Analysis",
    page_icon="📄",
    layout="wide",
)

st.title("CareerMate AI")
st.subheader("Resume and Internship Job Description Analyzer")
st.write(
    "Upload a text-based resume PDF and paste an internship or job description. "
    "CareerMate AI will extract the resume text and analyze both documents."
)
st.info(
    "When you click Analyze Resume, the resume text and job description are "
    "sent to Groq for processing. They are not saved by this app."
)

uploaded_file = st.file_uploader(
    "Choose a PDF resume",
    accept_multiple_files=False,
)

resume_text = None
if uploaded_file is None:
    st.info("Choose a PDF resume to begin.")
else:
    st.markdown(f"**Selected file:** {uploaded_file.name}")
    upload_error = validate_upload(uploaded_file)

    if upload_error:
        st.error(upload_error)
    else:
        with st.spinner("Extracting text from the PDF..."):
            resume_text, extraction_error = extract_pdf_text(
                uploaded_file.getvalue()
            )

        if extraction_error:
            resume_text = None
            st.error(extraction_error)
        else:
            with st.expander("View extracted resume text", expanded=False):
                st.text_area(
                    "Extracted text",
                    value=resume_text,
                    height=300,
                    label_visibility="collapsed",
                )

job_description = st.text_area(
    "Internship or job description",
    placeholder=(
        "Paste the job title, required and preferred skills, responsibilities, "
        "and experience requirements here."
    ),
    height=260,
)

if st.button("Analyze Resume", type="primary"):
    try:
        if not resume_text:
            raise EmptyResumeError(
                "Upload a valid PDF that contains extractable resume text first."
            )
        if not job_description.strip():
            raise EmptyJobDescriptionError(
                "Paste a job description before starting the analysis."
            )

        with st.spinner("Groq is analyzing your resume and the job description..."):
            analysis = analyze_resume_and_job(resume_text, job_description)
        show_analysis(analysis)
    except AnalysisError as error:
        st.error(str(error))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        st.error(
            "An unexpected error occurred while preparing the analysis. "
            "Please try again."
        )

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
from utils.semantic_matcher import analyze_semantic_match, load_embedding_model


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


def show_semantic_analysis(results):
    """Display semantic similarity scores and their supporting resume sections."""
    st.header("Semantic resume-to-job matching")
    st.metric(
        "Overall semantic similarity",
        f"{results['overall_similarity_percent']:.1f}%",
    )
    st.caption(
        "The overall score is the average of each job-description section's "
        "best cosine similarity, shown on a ×100 scale. It is an estimated "
        "text-similarity measure, not a job-fit probability. Scores can be "
        "negative, and no fixed match threshold is used."
    )

    requirements = sorted(
        results["requirements"],
        key=lambda item: (
            item["matches"][0]["cosine_similarity"]
            if item["matches"]
            else -1.0
        ),
    )
    st.subheader("Job requirements and closest resume evidence")
    st.caption(
        "Sections are ordered from the weakest relative match upward. "
        "Scores show cosine similarity ×100; negative or zero values mean "
        "there is no positive cosine similarity."
    )

    for requirement in requirements:
        matches = requirement["matches"]
        if not matches:
            with st.expander(requirement["requirement"]):
                st.warning("No resume section was available to compare.")
            continue

        best_match = matches[0]
        title = (
            f"{requirement['requirement']} "
            f"({best_match['similarity_percent']:.1f}%)"
        )
        with st.expander(title):
            if best_match["cosine_similarity"] <= 0:
                st.warning(
                    "No positive cosine similarity was found for this section."
                )
            st.markdown("**Most relevant resume sections**")
            for match in matches:
                st.markdown(
                    f"- **{match['similarity_percent']:.1f}%** — {match['text']}"
                )

    st.subheader("Resume relevance improvement prompts")
    st.caption(
        "Review the lower-scoring sections first. Add or clarify evidence only "
        "when it is accurate and supported by your actual experience."
    )
    for requirement in requirements[:3]:
        st.write(
            "If you have relevant experience, consider describing it more "
            f"explicitly in your resume: **{requirement['requirement']}**"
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
    "When you click Analyze Resume, Phase 2 sends resume text and the job "
    "description to Groq. Phase 3 performs semantic matching locally after "
    "the model is available. The app does not save either document."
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


@st.cache_resource(show_spinner=False)
def get_semantic_model():
    """Load the sentence-transformer model once for this Streamlit session."""
    return load_embedding_model()


if st.button("Analyze Resume", type="primary"):
    if not resume_text:
        st.error("Upload a valid PDF that contains extractable resume text first.")
    elif not job_description.strip():
        st.error("Paste a job description before starting the analysis.")
    else:
        try:
            with st.spinner(
                "Groq is analyzing your resume and the job description..."
            ):
                analysis = analyze_resume_and_job(resume_text, job_description)
            show_analysis(analysis)
        except AnalysisError as error:
            st.error(str(error))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            st.error(
                "An unexpected error occurred while preparing the analysis. "
                "Please try again."
            )

        try:
            with st.spinner(
                "Loading the semantic model and matching job requirements locally..."
            ):
                semantic_results = analyze_semantic_match(
                    resume_text,
                    job_description,
                    model=get_semantic_model(),
                )
            show_semantic_analysis(semantic_results)
        except (OSError, RuntimeError, TypeError, ValueError):
            st.error(
                "Semantic matching could not be completed. Check the resume "
                "text, job description, model download, and available memory."
            )

"""CareerMate AI: resume analysis, semantic matching, and improvement tools."""

import hashlib
import json

import streamlit as st

from ui.pages import (
    render_about,
    render_dashboard,
    render_improvement_studio,
    render_resume_analyzer,
    render_semantic_matching,
)
from ui.styles import apply_styles
from utils.access_control import logout, render_access_gate
from utils.groq_analyzer import (
    AnalysisError,
    analyze_resume_and_job,
    get_configured_model,
)
from utils.pdf_extractor import extract_pdf_text, validate_upload
from utils.report_generator import generate_improvement_report
from utils.resume_improver import (
    analyze_resume_improvements,
    build_improvement_dashboard,
    rewrite_resume_bullet,
)
from utils.semantic_matcher import analyze_semantic_match, load_embedding_model


_RESULT_KEYS = (
    "phase2_analysis",
    "semantic_results",
    "improvement_analysis",
    "improvement_dashboard",
    "rewritten_bullets",
    "improvement_report_bytes",
    "phase2_analysis_input_key",
    "improvement_analysis_input_key",
)


def _initialize_session_state():
    defaults = {
        "active_page": "Dashboard",
        "resume_text": None,
        "resume_filename": None,
        "resume_fingerprint": None,
        "resume_upload_error": None,
        "job_description": "",
        "phase2_analysis": None,
        "phase2_analysis_input_key": None,
        "semantic_results": None,
        "improvement_analysis": None,
        "improvement_analysis_input_key": None,
        "improvement_dashboard": None,
        "rewritten_bullets": [],
        "improvement_report_bytes": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_results():
    for key in _RESULT_KEYS:
        st.session_state[key] = [] if key == "rewritten_bullets" else None


def _handle_resume_upload(uploaded_file):
    if uploaded_file is None:
        return

    pdf_bytes = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(pdf_bytes).hexdigest()
    if fingerprint == st.session_state["resume_fingerprint"]:
        return

    _clear_results()
    st.session_state["resume_fingerprint"] = fingerprint
    st.session_state["resume_filename"] = uploaded_file.name
    st.session_state["resume_text"] = None
    st.session_state["resume_upload_error"] = validate_upload(uploaded_file)
    if st.session_state["resume_upload_error"]:
        return

    with st.spinner("Extracting text from the PDF..."):
        resume_text, extraction_error = extract_pdf_text(pdf_bytes)
    st.session_state["resume_text"] = resume_text
    st.session_state["resume_upload_error"] = extraction_error


def _render_sidebar():
    st.sidebar.markdown("## CareerMate AI")
    st.sidebar.caption("Your evidence-based career workspace")
    st.sidebar.radio(
        "Navigate",
        options=[
            "Dashboard",
            "Resume Analyzer",
            "Semantic Matching",
            "AI Resume Improvement",
            "About CareerMate AI",
        ],
        key="active_page",
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Upload a resume and add a job description from Resume Analyzer."
    )
    st.sidebar.button(
        "Log out",
        key="demo_access_logout",
        on_click=logout,
    )


def _save_job_description():
    job_description = st.session_state.get("job_description_widget", "")
    if job_description != st.session_state["job_description"]:
        _clear_results()
        st.session_state["job_description"] = job_description


def _navigate(page_name):
    st.session_state["active_page"] = page_name


def _groq_result_key(operation, resume_text, job_description, extra=None):
    """Create a session-local lookup key without retaining source text in it."""
    payload = json.dumps(
        [
            operation,
            get_configured_model(),
            resume_text,
            job_description,
            extra,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_resume_analysis():
    resume_text = st.session_state["resume_text"]
    job_description = st.session_state["job_description"]
    input_key = _groq_result_key(
        "phase2",
        resume_text,
        job_description,
    )
    if (
        st.session_state["phase2_analysis"] is not None
        and st.session_state["phase2_analysis_input_key"] == input_key
    ):
        return

    st.session_state["phase2_analysis"] = None
    st.session_state["phase2_analysis_input_key"] = None
    try:
        with st.spinner("Groq is analyzing your resume and the job description..."):
            analysis = analyze_resume_and_job(
                resume_text,
                job_description,
            )
        st.session_state["phase2_analysis"] = analysis
        st.session_state["phase2_analysis_input_key"] = input_key
    except AnalysisError as error:
        st.error(str(error))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        st.error(
            "An unexpected error occurred while preparing the analysis. "
            "Please try again."
        )


@st.cache_resource(show_spinner=False)
def _get_semantic_model():
    """Load the sentence-transformer model once for this Streamlit session."""
    return load_embedding_model()


def _run_semantic_matching():
    try:
        with st.spinner(
            "Loading the semantic model and matching job requirements locally..."
        ):
            st.session_state["semantic_results"] = analyze_semantic_match(
                st.session_state["resume_text"],
                st.session_state["job_description"],
                model=_get_semantic_model(),
            )
    except (OSError, RuntimeError, TypeError, ValueError):
        st.error(
            "Semantic matching could not be completed. Check the resume text, "
            "job description, model download, and available memory."
        )


def _refresh_improvement_dashboard():
    st.session_state["improvement_dashboard"] = build_improvement_dashboard(
        st.session_state["resume_text"],
        st.session_state["job_description"],
        st.session_state["improvement_analysis"],
        st.session_state["rewritten_bullets"],
    )


def _run_improvement_analysis():
    input_key = _groq_result_key(
        "phase4_analysis",
        st.session_state["resume_text"],
        st.session_state["job_description"],
    )
    if (
        st.session_state["improvement_analysis"] is not None
        and st.session_state["improvement_analysis_input_key"] == input_key
    ):
        return

    st.session_state["improvement_analysis"] = None
    st.session_state["improvement_analysis_input_key"] = None
    st.session_state["improvement_dashboard"] = None
    st.session_state["rewritten_bullets"] = []
    try:
        with st.spinner("Groq is reviewing your resume for improvements..."):
            analysis = analyze_resume_improvements(
                st.session_state["resume_text"],
                st.session_state["job_description"],
            )
        st.session_state["improvement_analysis"] = analysis
        st.session_state["improvement_analysis_input_key"] = input_key
        st.session_state["rewritten_bullets"] = []
        _refresh_improvement_dashboard()
    except AnalysisError as error:
        st.error(str(error))
    except (TypeError, ValueError):
        st.error(
            "The improvement analysis could not be prepared. Please review "
            "your inputs and try again."
        )


def _rewrite_bullet(original_bullet):
    input_key = _groq_result_key(
        "bullet_rewrite",
        st.session_state["resume_text"],
        st.session_state["job_description"],
        extra=original_bullet,
    )
    if any(
        item.get("_cache_key") == input_key
        for item in st.session_state["rewritten_bullets"]
    ):
        return

    try:
        with st.spinner("Preparing a careful, evidence-based rewrite..."):
            rewritten = rewrite_resume_bullet(
                original_bullet,
                st.session_state["resume_text"],
                st.session_state["job_description"],
            )
        rewritten["_cache_key"] = input_key
        rewrites = list(st.session_state["rewritten_bullets"])
        for index, item in enumerate(rewrites):
            if item["original_bullet"] == rewritten["original_bullet"]:
                rewrites[index] = rewritten
                break
        else:
            rewrites.append(rewritten)
        st.session_state["rewritten_bullets"] = rewrites
        _refresh_improvement_dashboard()
    except AnalysisError as error:
        st.error(str(error))
    except (TypeError, ValueError):
        st.error("The selected bullet could not be rewritten. Please try again.")


def _prepare_improvement_report():
    phase2_analysis = st.session_state["phase2_analysis"]
    semantic_results = st.session_state["semantic_results"]
    improvement_dashboard = st.session_state["improvement_dashboard"]
    if not phase2_analysis or not semantic_results or not improvement_dashboard:
        st.warning(
            "Run Resume Analyzer, Semantic Matching, and the Improvement "
            "Studio before preparing the complete report."
        )
        return

    report_data = {
        "resume_summary": phase2_analysis["resume"]["summary"],
        "job_description": st.session_state["job_description"],
        "job_description_summary": phase2_analysis["job_description"]["summary"],
        "semantic_results": semantic_results,
        "improvement_dashboard": improvement_dashboard,
    }
    try:
        st.session_state["improvement_report_bytes"] = (
            generate_improvement_report(report_data)
        )
        st.success("Your report is ready to download.")
    except (TypeError, ValueError):
        st.error(
            "The improvement report could not be generated from the current "
            "analysis results. Please rerun the analysis steps."
        )


def main():
    st.set_page_config(
        page_title="CareerMate AI | Career Workspace",
        page_icon="📄",
        layout="wide",
    )
    if not render_access_gate():
        return

    _initialize_session_state()
    apply_styles()
    _render_sidebar()

    page_name = st.session_state["active_page"]
    if page_name == "Dashboard":
        render_dashboard(_navigate)
    elif page_name == "Resume Analyzer":
        render_resume_analyzer(
            st.session_state["resume_text"],
            st.session_state["resume_filename"],
            st.session_state["job_description"],
            _handle_resume_upload,
            _save_job_description,
            _run_resume_analysis,
        )
    elif page_name == "Semantic Matching":
        render_semantic_matching(
            st.session_state["resume_text"],
            st.session_state["job_description"],
            _run_semantic_matching,
        )
    elif page_name == "AI Resume Improvement":
        render_improvement_studio(
            st.session_state["resume_text"],
            st.session_state["job_description"],
            _run_improvement_analysis,
            _rewrite_bullet,
            _prepare_improvement_report,
        )
    else:
        render_about()


if __name__ == "__main__":
    main()

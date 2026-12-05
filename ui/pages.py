"""Streamlit page renderers for CareerMate AI."""

import re

import streamlit as st


def _show_list(title, items):
    st.markdown(f"**{title}**")
    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption("Nothing was clearly identified in the provided text.")


def _show_analysis(analysis):
    resume = analysis["resume"]
    job = analysis["job_description"]
    comparison = analysis["comparison"]
    suggestions = analysis["suggestions"]

    st.subheader("Resume summary")
    with st.container(border=True):
        st.write(resume["summary"])

    resume_columns = st.columns(2)
    with resume_columns[0]:
        _show_list("Technical skills", resume["technical_skills"])
        _show_list("Programming languages", resume["programming_languages"])
        _show_list("Soft skills", resume["soft_skills"])
        _show_list("Relevant experience", resume["relevant_experience"])
    with resume_columns[1]:
        _show_list("Tools and technologies", resume["tools_and_technologies"])
        _show_list("Education", resume["education"])
        _show_list("Projects", resume["projects"])

    st.subheader("Job description analysis")
    st.markdown(f"**Job title:** {job['job_title'] or 'Not specified'}")
    st.write(job["summary"])
    job_columns = st.columns(2)
    with job_columns[0]:
        _show_list("Required technical skills", job["required_technical_skills"])
        _show_list("Preferred skills", job["preferred_skills"])
    with job_columns[1]:
        _show_list("Responsibilities", job["responsibilities"])
        _show_list("Experience requirements", job["experience_requirements"])

    st.subheader("Resume and job comparison")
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
        "These counts summarize the AI's text comparison. They are not a "
        "complete semantic match or a prediction of hiring success."
    )

    comparison_columns = st.columns(2)
    with comparison_columns[0]:
        _show_list(
            "Matching technical skills",
            comparison["matching_technical_skills"],
        )
        _show_list("Matching soft skills", comparison["matching_soft_skills"])
        _show_list("Relevant resume projects", comparison["relevant_resume_projects"])
    with comparison_columns[1]:
        _show_list(
            "Missing technical skills",
            comparison["missing_technical_skills"],
        )
        _show_list(
            "Missing or unclear qualifications",
            comparison["missing_or_unclear_qualifications"],
        )
        _show_list("Areas to improve", comparison["areas_to_improve"])

    st.subheader("Resume improvement suggestions")
    suggestion_columns = st.columns(2)
    with suggestion_columns[0]:
        _show_list("Skills to highlight", suggestions["skills_to_highlight"])
        _show_list(
            "Projects to highlight",
            suggestions["relevant_projects_to_highlight"],
        )
        _show_list("Sections to improve", suggestions["sections_to_improve"])
    with suggestion_columns[1]:
        _show_list("Keywords to consider", suggestions["keywords_to_consider"])
        _show_list(
            "Possible description improvements",
            suggestions["description_rewrites"],
        )


def _show_semantic_results(results):
    st.metric(
        "Overall semantic similarity",
        f"{results['overall_similarity_percent']:.1f}%",
    )
    st.caption(
        "The score is the average of each job-description section's best "
        "cosine similarity, shown on a x100 scale. It is an estimated text "
        "similarity measure, not a hiring probability or validated job-fit "
        "score. No fixed match threshold is used."
    )

    requirements = sorted(
        results["requirements"],
        key=lambda item: (
            item["matches"][0]["cosine_similarity"]
            if item["matches"]
            else -1.0
        ),
    )
    st.subheader("Requirements and closest resume evidence")
    st.caption(
        "Requirements are ordered from lower to higher relative similarity. "
        "Scores show cosine similarity x100."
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
                st.warning("No positive cosine similarity was found.")
            for match in matches:
                st.markdown(
                    f"- **{match['similarity_percent']:.1f}%** — {match['text']}"
                )

    st.subheader("Resume relevance improvement prompts")
    st.caption(
        "Review lower-scoring sections first. Add or clarify evidence only "
        "when it is accurate and supported by your actual experience."
    )
    for requirement in requirements[:3]:
        st.write(
            "If you have relevant experience, consider describing it more "
            f"explicitly: **{requirement['requirement']}**"
        )


def _candidate_bullets(resume_text, improvement_analysis):
    candidates = []
    seen = set()

    for item in improvement_analysis["vague_bullet_points"]:
        bullet = item["original_bullet"].strip()
        if bullet and bullet.casefold() not in seen:
            candidates.append(bullet)
            seen.add(bullet.casefold())

    for line in resume_text.splitlines():
        stripped = line.strip()
        bullet = re.sub(r"^[\-\*\u2022\u25aa\u25cf]+\s*", "", stripped)
        if bullet != stripped and bullet and bullet.casefold() not in seen:
            candidates.append(bullet)
            seen.add(bullet.casefold())

    if not candidates:
        candidates = [
            line.strip()
            for line in resume_text.splitlines()
            if line.strip() and len(line.strip()) <= 500
        ]
    return candidates


def render_dashboard(on_navigate):
    st.title("Welcome to CareerMate AI")
    st.write(
        "A focused workspace to understand your resume, compare it with a "
        "role, and make evidence-based improvements."
    )
    with st.container(border=True):
        st.subheader("A clearer path from resume to opportunity")
        st.write(
            "Start with a text-based PDF and a job description in the sidebar. "
            "Then explore the analysis, semantic evidence, and practical "
            "improvement tools."
        )
        st.caption(
            "Your resume is extracted locally. Groq analysis is sent only "
            "when you request it; semantic matching runs locally."
        )

    st.subheader("Your career toolkit")
    cards = [
        (
            "Resume Analyzer",
            "Extract resume text and review Groq-powered skill and experience analysis.",
            "Open Resume Analyzer",
        ),
        (
            "Semantic Matching",
            "See which resume sections are most similar to each job requirement.",
            "Open Semantic Matching",
        ),
        (
            "AI Resume Improvement",
            "Review grounded recommendations, rewrite bullets, and prepare a PDF report.",
            "Open AI Resume Improvement",
        ),
        (
            "About CareerMate AI",
            "Learn how the tools work and how your documents are handled.",
            "About the project",
        ),
    ]
    columns = st.columns(2)
    for index, (title, description, button_label) in enumerate(cards):
        with columns[index % 2]:
            with st.container(border=True):
                st.caption(f"CAREER TOOL 0{index + 1}")
                st.markdown(f"### {title}")
                st.write(description)
                st.button(
                    button_label,
                    key=f"dashboard_{index}",
                    on_click=on_navigate,
                    args=(title,),
                )

    with st.expander("How to get started"):
        st.markdown(
            "1. Upload a text-based PDF resume in the sidebar.\n"
            "2. Paste the target job description.\n"
            "3. Open **Resume Analyzer** and request the Groq analysis.\n"
            "4. Explore semantic matches and improvement recommendations."
        )


def render_resume_analyzer(
    resume_text,
    resume_filename,
    job_description,
    on_upload,
    on_job_description_change,
    on_analyze,
):
    st.title("Resume Analyzer")
    st.write(
        "Extract your resume text and compare its experience, skills, and "
        "projects with the job description."
    )
    uploaded_file = st.file_uploader(
        "Upload a text-based PDF resume",
        type=["pdf"],
        accept_multiple_files=False,
        key="resume_upload",
        help="Drag a PDF here or browse to select one.",
    )
    if uploaded_file is not None:
        on_upload(uploaded_file)
        resume_text = st.session_state.get("resume_text")
        resume_filename = st.session_state.get("resume_filename")

    upload_error = st.session_state.get("resume_upload_error")
    if upload_error:
        st.error(upload_error)
    if resume_text:
        st.success(f"Resume ready: {resume_filename}")
        with st.expander("View extracted resume text"):
            st.text_area(
                "Extracted resume text",
                value=resume_text,
                height=280,
                disabled=True,
            )
    else:
        st.info(
            "Choose a PDF above. CareerMate AI will extract its text locally."
        )

    job_description = st.text_area(
        "Internship or job description",
        value=job_description,
        placeholder=(
            "Paste the job title, required and preferred skills, "
            "responsibilities, and experience requirements."
        ),
        height=220,
        key="job_description_widget",
        on_change=on_job_description_change,
    )
    if not job_description.strip():
        st.info("Paste a job description before analyzing.")
    if st.button(
        "Analyze Resume",
        type="primary",
        disabled=not resume_text or not job_description.strip(),
        key="run_resume_analysis",
    ):
        on_analyze()

    analysis = st.session_state.get("phase2_analysis")
    if analysis:
        _show_analysis(analysis)


def render_semantic_matching(
    resume_text,
    job_description,
    on_analyze,
):
    st.title("Semantic Matching")
    st.write(
        "Compare job requirements with the meaning of resume sections, not "
        "just exact keyword overlap."
    )
    st.info(
        "Scores are estimated cosine text similarities, not hiring "
        "probabilities. The model runs locally after its first download."
    )
    if not resume_text:
        st.warning("Upload a valid resume on the Resume Analyzer page first.")
    if not job_description.strip():
        st.warning("Add a job description on the Resume Analyzer page first.")
    if st.button(
        "Match Resume to Job",
        type="primary",
        disabled=not resume_text or not job_description.strip(),
        key="run_semantic_matching",
    ):
        on_analyze()

    results = st.session_state.get("semantic_results")
    if results:
        _show_semantic_results(results)


def render_improvement_studio(
    resume_text,
    job_description,
    on_analyze,
    on_rewrite,
    on_generate_report,
):
    st.title("AI Resume Improvement Studio")
    st.write(
        "Get specific, evidence-based guidance and review suggested edits "
        "before using them in your resume."
    )
    if not resume_text:
        st.warning("Upload a valid resume on the Resume Analyzer page first.")
    if not job_description.strip():
        st.warning("Add a job description on the Resume Analyzer page first.")
    if st.button(
        "Analyze Resume Improvements",
        type="primary",
        disabled=not resume_text or not job_description.strip(),
        key="run_improvement_analysis",
    ):
        on_analyze()

    analysis = st.session_state.get("improvement_analysis")
    dashboard = st.session_state.get("improvement_dashboard")
    if not analysis or not dashboard:
        return

    st.subheader("Improvement overview")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Resume strengths", len(dashboard["resume_strengths"]))
    metric_columns[1].metric("Weak sections", len(dashboard["weak_sections"]))
    metric_columns[2].metric(
        "Priority improvements",
        len(dashboard["priority_improvements"]),
    )
    metric_columns[3].metric(
        "Supported keywords",
        len(dashboard["supported_keywords"]),
    )

    overview_tab, rewrite_tab, keyword_tab, checklist_tab = st.tabs(
        ["Recommendations", "Bullet rewrites", "ATS keywords", "Checklist"]
    )
    with overview_tab:
        st.subheader("Resume strengths")
        for item in dashboard["resume_strengths"]:
            with st.container(border=True):
                st.markdown(f"**{item['strength']}**")
                st.write(f"Resume evidence: {item['evidence']}")
        if not dashboard["resume_strengths"]:
            st.caption("No clear strengths were identified.")

        st.subheader("Weak sections and priority improvements")
        for item in dashboard["weak_sections"]:
            with st.container(border=True):
                st.markdown(
                    f"**{item['priority']} priority · {item['section']}**"
                )
                st.write(item["issue"])
                st.caption(f"Evidence: {item['evidence']}")
                st.write(f"Suggested improvement: {item['recommendation']}")
        if not dashboard["weak_sections"]:
            st.caption("No weak sections were identified.")

        st.subheader("Questions to clarify missing information")
        for item in dashboard["missing_information"]:
            with st.expander(item["topic"]):
                st.write(item["why_it_matters"])
                st.markdown(f"**Consider:** {item['question']}")

    with rewrite_tab:
        st.caption(
            "Rewrites are suggestions for your review. They must preserve "
            "your original facts; do not use a version that misrepresents you."
        )
        bullets = _candidate_bullets(resume_text, analysis)
        if bullets:
            selected_bullet = st.selectbox(
                "Select a bullet point from your resume",
                options=bullets,
                key="bullet_to_rewrite",
            )
            if st.button(
                "Rewrite selected bullet",
                key="rewrite_selected_bullet",
            ):
                on_rewrite(selected_bullet)
        else:
            st.info("No selectable resume lines were found.")

        rewrites = st.session_state.get("rewritten_bullets", [])
        if rewrites:
            st.subheader("Before and after")
            for index, item in enumerate(rewrites):
                left, right = st.columns(2)
                with left:
                    with st.container(border=True):
                        st.caption("ORIGINAL")
                        st.write(item["original_bullet"])
                with right:
                    with st.container(border=True):
                        st.caption("SUGGESTED")
                        st.code(item["rewritten_bullet"], language=None)

    with keyword_tab:
        supported, to_verify = st.columns(2)
        with supported:
            st.subheader("Supported by resume evidence")
            for item in dashboard["supported_keywords"]:
                with st.container(border=True):
                    st.markdown(f"**{item['keyword']}**")
                    st.caption(item["evidence"])
            if not dashboard["supported_keywords"]:
                st.caption("No job keywords had clear resume evidence.")
        with to_verify:
            st.subheader("Verify or learn")
            st.caption(
                "These terms were not explicitly evidenced in the resume. "
                "Verify your experience before treating them as learning gaps."
            )
            for item in dashboard["skills_to_verify_or_learn"]:
                with st.container(border=True):
                    st.markdown(f"**{item['keyword']}**")
                    st.caption(item["reason"])
            if not dashboard["skills_to_verify_or_learn"]:
                st.caption("No additional skills were flagged.")

    with checklist_tab:
        for item in dashboard["checklist"]:
            st.markdown(
                f"- [ ] {item['task']} ({item['priority']})"
            )
        if not dashboard["checklist"]:
            st.caption("No checklist items were generated.")

    st.subheader("Downloadable improvement report")
    phase2_analysis = st.session_state.get("phase2_analysis")
    semantic_results = st.session_state.get("semantic_results")
    if not phase2_analysis or not semantic_results:
        st.info(
            "Run Resume Analyzer and Semantic Matching before generating the "
            "complete PDF report."
        )
    else:
        if st.button("Prepare PDF report", key="prepare_improvement_report"):
            on_generate_report()
        report_bytes = st.session_state.get("improvement_report_bytes")
        if report_bytes:
            st.download_button(
                "Download improvement report",
                data=report_bytes,
                file_name="careermate-resume-improvement-report.pdf",
                mime="application/pdf",
                key="download_improvement_report",
            )
            st.caption(
                "The report is generated in memory. It does not overwrite or "
                "save changes to your original resume."
            )


def render_about():
    st.title("About CareerMate AI")
    st.write(
        "CareerMate AI combines resume extraction, job-specific analysis, "
        "semantic matching, and careful resume improvement suggestions in one "
        "Streamlit workspace."
    )
    phases = [
        (
            "01 · PDF extraction",
            "PyMuPDF extracts readable text locally and reports common PDF issues.",
        ),
        (
            "02 · AI analysis",
            "Groq analyzes the resume and job description when you explicitly request it.",
        ),
        (
            "03 · Semantic matching",
            "Sentence Transformers and FAISS compare text meaning locally.",
        ),
        (
            "04 · Improvement studio",
            "Grounded recommendations and rewrites are provided for candidate review.",
        ),
    ]
    for title, description in phases:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.write(description)

    st.subheader("Privacy and responsible use")
    st.markdown(
        "- Resume text is extracted on your computer.\n"
        "- Groq requests are made only when you select an analysis action.\n"
        "- Semantic matching runs locally after the model is downloaded.\n"
        "- API keys should remain in your local `.env` file.\n"
        "- Similarity scores are not hiring probabilities.\n"
        "- Review every AI suggestion and never add skills or achievements "
        "that do not reflect your real experience."
    )

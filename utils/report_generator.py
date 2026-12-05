"""Generate downloadable CareerMate AI improvement reports with PyMuPDF."""

import math

import fitz

from utils.groq_analyzer import validate_job_description


_PAGE_WIDTH = 595
_PAGE_HEIGHT = 842
_LEFT_MARGIN = 48
_RIGHT_MARGIN = 48
_TOP_LIMIT = 62
_BOTTOM_LIMIT = 790
_NAVY = (0.08, 0.13, 0.25)
_BLUE = (0.16, 0.34, 0.65)
_MUTED = (0.36, 0.40, 0.48)
_DARK = (0.12, 0.15, 0.20)

_DASHBOARD_FIELDS = {
    "resume_strengths": ("strength", "evidence"),
    "weak_sections": (
        "section",
        "issue",
        "evidence",
        "recommendation",
        "priority",
    ),
    "vague_bullet_points": ("original_bullet", "issue"),
    "missing_information": ("topic", "why_it_matters", "question"),
    "priority_improvements": ("recommendation", "reason", "priority"),
    "supported_keywords": ("keyword", "evidence"),
    "skills_to_verify_or_learn": ("keyword", "reason"),
    "rewritten_bullets": ("original_bullet", "rewritten_bullet"),
    "checklist": ("task", "category", "priority"),
}


def _validate_records(records, field_name, required_fields):
    if not isinstance(records, list):
        raise ValueError(f"{field_name} must be a list.")
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Every {field_name} entry must be an object.")
        for required_field in required_fields:
            value = record.get(required_field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Every {field_name} entry needs {required_field} text."
                )


def _validate_report_data(report_data):
    if not isinstance(report_data, dict):
        raise TypeError("Report data must be provided as a dictionary.")

    validate_job_description(report_data.get("job_description"))
    for field_name in ("resume_summary", "job_description_summary"):
        value = report_data.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")

    semantic_results = report_data.get("semantic_results")
    if not isinstance(semantic_results, dict):
        raise ValueError("Semantic matching results are required for the report.")
    overall_score = semantic_results.get("overall_similarity_percent")
    if (
        not isinstance(overall_score, (int, float))
        or isinstance(overall_score, bool)
        or not math.isfinite(overall_score)
        or not -100 <= overall_score <= 100
    ):
        raise ValueError("The overall semantic score must be between -100 and 100.")
    requirements = semantic_results.get("requirements")
    if not isinstance(requirements, list):
        raise ValueError("Semantic requirements must be provided as a list.")
    for requirement in requirements:
        if (
            not isinstance(requirement, dict)
            or not isinstance(requirement.get("requirement"), str)
            or not requirement["requirement"].strip()
            or not isinstance(requirement.get("matches"), list)
        ):
            raise ValueError("Each semantic requirement must include match results.")
        for match in requirement["matches"]:
            score = match.get("similarity_percent") if isinstance(match, dict) else None
            if (
                not isinstance(match, dict)
                or not isinstance(match.get("text"), str)
                or not match["text"].strip()
                or not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not math.isfinite(score)
                or not -100 <= score <= 100
            ):
                raise ValueError("Each semantic match must include valid evidence and score.")

    dashboard = report_data.get("improvement_dashboard")
    if not isinstance(dashboard, dict):
        raise ValueError("Improvement dashboard data is required for the report.")
    for field_name, required_fields in _DASHBOARD_FIELDS.items():
        _validate_records(
            dashboard.get(field_name),
            field_name,
            required_fields,
        )


def _safe_text(text, font):
    normalized_text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    return "".join(
        character if font.has_glyph(ord(character)) else "?"
        for character in normalized_text
    )


def _wrap_text(text, font, font_size, max_width):
    if not text.split():
        return [""]

    lines = []
    current_line = ""
    for word in text.split():
        word_parts = []
        if font.text_length(word, fontsize=font_size) > max_width:
            part = ""
            for character in word:
                candidate_part = part + character
                if (
                    part
                    and font.text_length(candidate_part, fontsize=font_size)
                    > max_width
                ):
                    word_parts.append(part)
                    part = character
                else:
                    part = candidate_part
            if part:
                word_parts.append(part)
        else:
            word_parts.append(word)

        for word_part in word_parts:
            candidate = f"{current_line} {word_part}".strip()
            if (
                current_line
                and font.text_length(candidate, fontsize=font_size) > max_width
            ):
                lines.append(current_line)
                current_line = word_part
            else:
                current_line = candidate

    if current_line:
        lines.append(current_line)
    return lines


def generate_improvement_report(report_data):
    """Return a professionally formatted PDF report as in-memory bytes."""
    _validate_report_data(report_data)

    document = fitz.open()
    regular_font = fitz.Font("helv")
    bold_font = fitz.Font("hebo")
    current_page = None
    y_position = 0

    def add_page():
        nonlocal current_page, y_position
        current_page = document.new_page(
            width=_PAGE_WIDTH,
            height=_PAGE_HEIGHT,
        )
        current_page.draw_rect(
            fitz.Rect(0, 0, _PAGE_WIDTH, 8),
            color=_NAVY,
            fill=_NAVY,
        )
        current_page.insert_text(
            (_LEFT_MARGIN, 36),
            "CAREERMATE AI  |  RESUME IMPROVEMENT REPORT",
            fontname="hebo",
            fontsize=8,
            color=_MUTED,
        )
        y_position = _TOP_LIMIT

    def add_paragraph(text, font_size=10, bold=False, color=_DARK, gap=5):
        nonlocal y_position
        font = bold_font if bold else regular_font
        font_name = "hebo" if bold else "helv"
        safe_text = _safe_text(text, font)
        lines = _wrap_text(
            safe_text,
            font,
            font_size,
            _PAGE_WIDTH - _LEFT_MARGIN - _RIGHT_MARGIN,
        )
        line_height = font_size * 1.45

        for line in lines:
            if y_position + line_height > _BOTTOM_LIMIT:
                add_page()
            current_page.insert_text(
                (_LEFT_MARGIN, y_position + font_size),
                line,
                fontname=font_name,
                fontsize=font_size,
                color=color,
            )
            y_position += line_height
        y_position += gap

    def add_heading(text):
        nonlocal y_position
        if y_position + 30 > _BOTTOM_LIMIT:
            add_page()
        add_paragraph(text, font_size=14, bold=True, color=_NAVY, gap=4)

    def add_record(label, value):
        add_paragraph(f"{label}: {value}")

    add_page()
    add_paragraph(
        "Resume Improvement Report",
        font_size=22,
        bold=True,
        color=_NAVY,
        gap=3,
    )
    add_paragraph(
        "CareerMate AI  |  Private candidate report",
        font_size=10,
        color=_MUTED,
        gap=12,
    )

    add_heading("Resume summary")
    add_paragraph(report_data["resume_summary"])

    add_heading("Job description summary")
    add_paragraph(report_data["job_description_summary"])

    add_heading("Original job description")
    add_paragraph(report_data["job_description"])

    semantic_results = report_data["semantic_results"]
    add_heading("Semantic matching")
    add_record(
        "Overall estimated cosine similarity",
        f"{semantic_results['overall_similarity_percent']:.1f}%",
    )
    add_paragraph(
        "Cosine similarity multiplied by 100 is a text-similarity measure, "
        "not a hiring probability or a validated job-fit score.",
        color=_MUTED,
    )
    for requirement in semantic_results["requirements"]:
        add_paragraph(
            f"Job requirement: {requirement['requirement']}",
            bold=True,
            color=_BLUE,
        )
        if not requirement["matches"]:
            add_paragraph("No resume evidence was available for this section.")
        for match in requirement["matches"]:
            add_paragraph(
                f"Resume evidence ({match['similarity_percent']:.1f}%): "
                f"{match['text']}"
            )

    dashboard = report_data["improvement_dashboard"]

    add_heading("Resume strengths")
    for item in dashboard["resume_strengths"]:
        add_record(item["strength"], item["evidence"])
    if not dashboard["resume_strengths"]:
        add_paragraph("No clear strengths were identified in the analysis.")

    add_heading("Weak sections and recommendations")
    for item in dashboard["weak_sections"]:
        add_paragraph(
            f"{item['priority']} priority - {item['section']}: {item['issue']}",
            bold=True,
        )
        add_record("Resume evidence", item["evidence"])
        add_record("Recommendation", item["recommendation"])
    if not dashboard["weak_sections"]:
        add_paragraph("No weak sections were identified in the analysis.")

    add_heading("Priority improvements")
    for item in dashboard["priority_improvements"]:
        add_paragraph(
            f"{item['priority']} priority - {item['recommendation']}",
            bold=True,
        )
        add_record("Why it matters", item["reason"])
    if not dashboard["priority_improvements"]:
        add_paragraph("No priority improvements were identified.")

    add_heading("Suggested bullet-point rewrites")
    for item in dashboard["rewritten_bullets"]:
        add_record("Original", item["original_bullet"])
        add_record("Suggested rewrite", item["rewritten_bullet"])
    if not dashboard["rewritten_bullets"]:
        add_paragraph("No bullet-point rewrites have been requested.")

    add_heading("Vague or unclear bullet points")
    for item in dashboard["vague_bullet_points"]:
        add_record("Original bullet", item["original_bullet"])
        add_record("What could be clearer", item["issue"])
    if not dashboard["vague_bullet_points"]:
        add_paragraph("No vague bullet points were identified.")

    add_heading("ATS keywords supported by resume evidence")
    for item in dashboard["supported_keywords"]:
        add_record(item["keyword"], item["evidence"])
    if not dashboard["supported_keywords"]:
        add_paragraph("No job keywords had clear resume evidence.")

    add_heading("Skills to verify or learn")
    add_paragraph(
        "These terms were not explicitly evidenced in the resume. Verify your "
        "experience before deciding whether you need to learn them."
    )
    for item in dashboard["skills_to_verify_or_learn"]:
        add_record(item["keyword"], item["reason"])
    if not dashboard["skills_to_verify_or_learn"]:
        add_paragraph("No additional skills were flagged for verification.")

    add_heading("Missing information to clarify")
    for item in dashboard["missing_information"]:
        add_paragraph(item["topic"], bold=True)
        add_record("Why it matters", item["why_it_matters"])
        add_record("Question to consider", item["question"])
    if not dashboard["missing_information"]:
        add_paragraph("No missing-information questions were identified.")

    add_heading("Improvement checklist")
    for item in dashboard["checklist"]:
        add_paragraph(
            f"[ ] {item['task']} ({item['category']} - {item['priority']})"
        )
    if not dashboard["checklist"]:
        add_paragraph("There are no checklist items for this analysis.")

    for page_number, page in enumerate(document, start=1):
        page.insert_text(
            (_PAGE_WIDTH - _RIGHT_MARGIN - 45, _PAGE_HEIGHT - 24),
            f"{page_number} / {len(document)}",
            fontname="helv",
            fontsize=8,
            color=_MUTED,
        )

    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes

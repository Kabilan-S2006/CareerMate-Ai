"""Smoke tests for application startup and sidebar navigation."""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest


_JOB_DESCRIPTION_MARKER = (
    "JD-TRACE-MARKER-7F3A: Build an inventory application."
)


def _valid_analysis_response():
    return {
        "resume": {
            "summary": "A student resume.",
            "technical_skills": [],
            "soft_skills": [],
            "programming_languages": [],
            "tools_and_technologies": [],
            "education": [],
            "projects": [],
            "relevant_experience": [],
        },
        "job_description": {
            "job_title": "Intern",
            "required_technical_skills": [],
            "preferred_skills": [],
            "responsibilities": [],
            "experience_requirements": [],
            "summary": "An internship.",
        },
        "comparison": {
            "matching_technical_skills": [],
            "missing_technical_skills": [],
            "matching_soft_skills": [],
            "missing_or_unclear_qualifications": [],
            "relevant_resume_projects": [],
            "areas_to_improve": [],
        },
        "suggestions": {
            "skills_to_highlight": [],
            "relevant_projects_to_highlight": [],
            "sections_to_improve": [],
            "keywords_to_consider": [],
            "description_rewrites": [],
        },
    }


def _valid_improvement_response():
    return {
        "resume_strengths": [],
        "weak_sections": [],
        "vague_bullet_points": [],
        "missing_information": [],
        "priority_improvements": [],
        "supported_keywords": [],
        "skills_to_verify_or_learn": [],
    }


def _completion_response(data):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(data))
            )
        ]
    )


class NavigationTests(unittest.TestCase):
    def test_dashboard_navigation_uses_callback_and_preserves_job_description(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()

        app.sidebar.radio[0].set_value("Resume Analyzer").run()
        app.text_area[0].set_value(_JOB_DESCRIPTION_MARKER).run()
        app.sidebar.radio[0].set_value("Dashboard").run()

        destinations = (
            ("Open Resume Analyzer", "Resume Analyzer", "Resume Analyzer"),
            ("Open Semantic Matching", "Semantic Matching", "Semantic Matching"),
            (
                "Open AI Resume Improvement",
                "AI Resume Improvement",
                "AI Resume Improvement Studio",
            ),
            ("About the project", "About CareerMate AI", "About CareerMate AI"),
        )
        for button_label, page_name, expected_title in destinations:
            with self.subTest(page=page_name):
                next(
                    button
                    for button in app.button
                    if button.label == button_label
                ).click().run()

                self.assertFalse(app.exception)
                self.assertEqual(
                    app.session_state["active_page"],
                    page_name,
                )
                self.assertEqual(
                    app.session_state["job_description"],
                    _JOB_DESCRIPTION_MARKER,
                )
                self.assertTrue(
                    any(
                        expected_title in element.value
                        for element in app.title
                    )
                )

                app.sidebar.radio[0].set_value("Dashboard").run()

    def test_sidebar_navigation_loads_each_application_page(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()

        self.assertEqual(app.sidebar.radio[0].value, "Dashboard")
        self.assertFalse(app.exception)

        app.sidebar.radio[0].set_value("Resume Analyzer").run()
        app.text_area[0].set_value(_JOB_DESCRIPTION_MARKER).run()
        self.assertEqual(
            app.session_state["job_description"],
            _JOB_DESCRIPTION_MARKER,
        )

        pages = (
            ("Resume Analyzer", "Resume Analyzer"),
            ("Semantic Matching", "Semantic Matching"),
            ("AI Resume Improvement", "AI Resume Improvement Studio"),
            ("About CareerMate AI", "About CareerMate AI"),
            ("Dashboard", "Welcome to CareerMate AI"),
        )
        for page_name, expected_title in pages:
            with self.subTest(page=page_name):
                app.sidebar.radio[0].set_value(page_name).run()
                self.assertFalse(app.exception)
                self.assertTrue(
                    any(
                        expected_title in element.value
                        for element in app.title
                    )
                )
                self.assertEqual(
                    app.session_state["job_description"],
                    _JOB_DESCRIPTION_MARKER,
                )
                if page_name == "Resume Analyzer":
                    self.assertEqual(
                        app.text_area[0].value,
                        _JOB_DESCRIPTION_MARKER,
                    )

    def test_groq_analysis_is_not_repeated_for_unchanged_inputs(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()
        app.sidebar.radio[0].set_value("Resume Analyzer").run()
        app.session_state["resume_text"] = "Built an inventory application."
        app.session_state["resume_filename"] = "resume.pdf"
        app.text_area[0].set_value(_JOB_DESCRIPTION_MARKER).run()

        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(_valid_analysis_response())
                    )
                )
            ]
        )
        completion = Mock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "test-model"},
        ):
            with patch("utils.groq_analyzer.Groq", return_value=client):
                app.run()
                self.assertEqual(completion.call_count, 0)

                app.button[0].click().run()
                self.assertEqual(completion.call_count, 1)

                app.button[0].click().run()
                self.assertEqual(completion.call_count, 1)

        self.assertEqual(
            app.session_state["phase2_analysis"]["resume"]["summary"],
            "A student resume.",
        )

    def test_improvement_and_bullet_results_are_reused_for_same_inputs(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()
        app.sidebar.radio[0].set_value("Resume Analyzer").run()
        app.session_state["resume_text"] = (
            "- Built an inventory application."
        )
        app.session_state["resume_filename"] = "resume.pdf"
        app.text_area[0].set_value(_JOB_DESCRIPTION_MARKER).run()
        app.sidebar.radio[0].set_value("AI Resume Improvement").run()

        request = Mock(
            side_effect=[
                _completion_response(_valid_improvement_response()),
                _completion_response(
                    {
                        "rewritten_bullet": (
                            "Developed an inventory application."
                        ),
                        "unsupported_claims": [],
                    }
                ),
            ]
        )
        with patch(
            "utils.resume_improver.request_groq_completion",
            request,
        ):
            app.button[0].click().run()
            self.assertEqual(request.call_count, 1)

            app.button[0].click().run()
            self.assertEqual(request.call_count, 1)

            app.button[1].click().run()
            self.assertEqual(request.call_count, 2)

            app.button[1].click().run()
            self.assertEqual(request.call_count, 2)

    def test_report_generator_receives_original_description_and_phase2_summary(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()
        phase2_analysis = _valid_analysis_response()
        phase2_analysis["job_description"]["summary"] = (
            "Validated summary for JD-TRACE-MARKER-7F3A."
        )
        semantic_results = {
            "overall_similarity_percent": 75.0,
            "requirements": [],
        }
        improvement_dashboard = {
            "resume_strengths": [],
            "weak_sections": [],
            "priority_improvements": [],
            "supported_keywords": [],
            "skills_to_verify_or_learn": [],
            "missing_information": [],
            "vague_bullet_points": [],
            "rewritten_bullets": [],
            "checklist": [],
        }
        app.session_state["resume_text"] = "A resume sentence."
        app.session_state["job_description"] = _JOB_DESCRIPTION_MARKER
        app.session_state["phase2_analysis"] = phase2_analysis
        app.session_state["semantic_results"] = semantic_results
        app.session_state["improvement_analysis"] = _valid_improvement_response()
        app.session_state["improvement_dashboard"] = improvement_dashboard
        app.sidebar.radio[0].set_value("AI Resume Improvement").run()

        report_generator = Mock(return_value=b"%PDF-mocked")
        with patch(
            "utils.report_generator.generate_improvement_report",
            report_generator,
        ):
            app.button[2].click().run()

        report_data = report_generator.call_args.args[0]
        self.assertEqual(
            report_data["job_description"],
            _JOB_DESCRIPTION_MARKER,
        )
        self.assertEqual(
            report_data["job_description_summary"],
            phase2_analysis["job_description"]["summary"],
        )
        self.assertEqual(report_data["semantic_results"], semantic_results)
        self.assertEqual(
            report_data["improvement_dashboard"],
            improvement_dashboard,
        )


if __name__ == "__main__":
    unittest.main()

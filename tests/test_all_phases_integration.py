"""Offline end-to-end coverage across the four CareerMate AI phases."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fitz
import numpy as np

from utils.groq_analyzer import InvalidAIResponseError, analyze_resume_and_job
from utils.pdf_extractor import extract_pdf_text
from utils.report_generator import generate_improvement_report
from utils.resume_improver import (
    analyze_resume_improvements,
    build_improvement_dashboard,
    rewrite_resume_bullet,
)
from utils.semantic_matcher import analyze_semantic_match


_RESUME_TEXT = "Built an inventory management application using C++."
_JOB_DESCRIPTION = (
    "JD-TRACE-MARKER-7F3A: Develop inventory management software and apply "
    "database design."
)


def _phase2_response():
    return {
        "resume": {
            "summary": "A software candidate with a C++ inventory project.",
            "technical_skills": ["C++"],
            "soft_skills": [],
            "programming_languages": ["C++"],
            "tools_and_technologies": [],
            "education": [],
            "projects": ["Inventory management application"],
            "relevant_experience": [],
        },
        "job_description": {
            "job_title": "Software intern",
            "required_technical_skills": ["Inventory software"],
            "preferred_skills": ["Database design"],
            "responsibilities": ["Develop inventory management software"],
            "experience_requirements": [],
            "summary": _JOB_DESCRIPTION,
        },
        "comparison": {
            "matching_technical_skills": ["C++"],
            "missing_technical_skills": [],
            "matching_soft_skills": [],
            "missing_or_unclear_qualifications": [],
            "relevant_resume_projects": ["Inventory management application"],
            "areas_to_improve": [],
        },
        "suggestions": {
            "skills_to_highlight": ["C++"],
            "relevant_projects_to_highlight": ["Inventory management application"],
            "sections_to_improve": [],
            "keywords_to_consider": ["inventory management"],
            "description_rewrites": [],
        },
    }


def _phase4_response():
    return {
        "resume_strengths": [
            {
                "strength": "Practical project experience",
                "evidence": _RESUME_TEXT,
            }
        ],
        "weak_sections": [
            {
                "section": "Project description",
                "issue": "The project's purpose could be clearer.",
                "evidence": _RESUME_TEXT,
                "recommendation": "Describe what the application manages.",
                "priority": "High",
            }
        ],
        "vague_bullet_points": [
            {
                "original_bullet": _RESUME_TEXT,
                "issue": "The project outcome is not described.",
            }
        ],
        "missing_information": [
            {
                "topic": "Project outcome",
                "why_it_matters": "The role asks for software development.",
                "question": "What did the application help its users do?",
            }
        ],
        "priority_improvements": [
            {
                "recommendation": "Clarify the project's purpose.",
                "reason": "The role focuses on inventory management.",
                "priority": "High",
            }
        ],
        "supported_keywords": [
            {"keyword": "inventory", "evidence": _RESUME_TEXT}
        ],
        "skills_to_verify_or_learn": [
            {
                "keyword": "database design",
                "reason": "The job description requests database design.",
            }
        ],
    }


def _completion_response(data):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(data))
            )
        ]
    )


class FixtureEmbeddingModel:
    def __init__(self):
        self.encoded_batches = []

    def encode(self, texts, convert_to_numpy, show_progress_bar):
        del convert_to_numpy, show_progress_bar
        self.encoded_batches.append(list(texts))
        return np.asarray(
            [
                [1.0, 0.0]
                if "inventory" in text.lower()
                else [0.0, 1.0]
                for text in texts
            ],
            dtype=np.float32,
        )


class AllPhasesIntegrationTests(unittest.TestCase):
    def test_empty_groq_job_analysis_is_rejected_before_report_generation(self):
        empty_analysis = _phase2_response()
        empty_analysis["job_description"] = {
            "job_title": "",
            "required_technical_skills": [],
            "preferred_skills": [],
            "responsibilities": [],
            "experience_requirements": [],
            "summary": "",
        }
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(
                        return_value=_completion_response(empty_analysis)
                    )
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=client):
                with patch(
                    f"{__name__}.generate_improvement_report"
                ) as report_generator:
                    with self.assertRaises(InvalidAIResponseError):
                        phase2 = analyze_resume_and_job(
                            _RESUME_TEXT,
                            _JOB_DESCRIPTION,
                        )
                        generate_improvement_report(
                            {
                                "resume_summary": phase2["resume"]["summary"],
                                "job_description": _JOB_DESCRIPTION,
                                "job_description_summary": (
                                    phase2["job_description"]["summary"]
                                ),
                                "semantic_results": {},
                                "improvement_dashboard": {},
                            }
                        )

        report_generator.assert_not_called()

    def test_pdf_flows_through_analysis_matching_improvement_and_report(self):
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), _RESUME_TEXT)
        pdf_bytes = pdf.tobytes()
        pdf.close()

        resume_text, extraction_error = extract_pdf_text(pdf_bytes)
        self.assertIsNone(extraction_error)
        self.assertIn(_RESUME_TEXT, resume_text)

        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(
                        return_value=_completion_response(_phase2_response())
                    )
                )
            )
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                phase2 = analyze_resume_and_job(
                    resume_text,
                    _JOB_DESCRIPTION,
                )

        phase2_input = json.loads(
            groq_client.chat.completions.create.call_args.kwargs[
                "messages"
            ][1]["content"]
        )
        self.assertEqual(phase2_input["job_description"], _JOB_DESCRIPTION)

        embedding_model = FixtureEmbeddingModel()
        phase3 = analyze_semantic_match(
            resume_text,
            _JOB_DESCRIPTION,
            model=embedding_model,
        )
        self.assertEqual(phase3["overall_similarity_percent"], 100.0)
        self.assertEqual(
            embedding_model.encoded_batches[1],
            [_JOB_DESCRIPTION],
        )

        rewrite_response = {
            "rewritten_bullet": (
                "Developed an inventory management application using C++."
            ),
            "unsupported_claims": [],
        }
        completion_request = Mock(
            side_effect=[
                _completion_response(_phase4_response()),
                _completion_response(rewrite_response),
            ]
        )
        with patch(
            "utils.resume_improver.request_groq_completion",
            completion_request,
        ):
            improvement = analyze_resume_improvements(
                resume_text,
                _JOB_DESCRIPTION,
            )
            rewrite = rewrite_resume_bullet(
                resume_text,
                resume_text,
                _JOB_DESCRIPTION,
            )

        improvement_input = json.loads(
            completion_request.call_args_list[0].kwargs["messages"][1]["content"]
        )
        rewrite_input = json.loads(
            completion_request.call_args_list[1].kwargs["messages"][1]["content"]
        )
        self.assertEqual(improvement_input["job_description"], _JOB_DESCRIPTION)
        self.assertEqual(rewrite_input["job_description"], _JOB_DESCRIPTION)

        dashboard = build_improvement_dashboard(
            resume_text,
            _JOB_DESCRIPTION,
            improvement,
            rewritten_bullets=[rewrite],
        )
        with patch(
            f"{__name__}.generate_improvement_report",
            wraps=generate_improvement_report,
        ) as report_generator:
            pdf_report = generate_improvement_report(
                {
                    "resume_summary": phase2["resume"]["summary"],
                    "job_description": _JOB_DESCRIPTION,
                    "job_description_summary": (
                        phase2["job_description"]["summary"]
                    ),
                    "semantic_results": phase3,
                    "improvement_dashboard": dashboard,
                }
            )
        report_data = report_generator.call_args.args[0]
        self.assertEqual(report_data["job_description"], _JOB_DESCRIPTION)
        self.assertEqual(
            report_data["job_description_summary"],
            phase2["job_description"]["summary"],
        )
        self.assertEqual(
            report_data["job_description_summary"],
            _JOB_DESCRIPTION,
        )
        self.assertEqual(report_data["semantic_results"], phase3)
        self.assertEqual(report_data["improvement_dashboard"], dashboard)

        self.assertTrue(pdf_report.startswith(b"%PDF-"))
        report = fitz.open(stream=pdf_report, filetype="pdf")
        report_text = "\n".join(page.get_text() for page in report)
        report.close()
        self.assertIn("A software candidate", report_text)
        self.assertIn(_JOB_DESCRIPTION, report_text)
        self.assertIn("Overall estimated cosine similarity", report_text)
        self.assertIn("Clarify the project's purpose.", report_text)
        self.assertIn("database design", report_text)
        self.assertIn("Developed an inventory management application", report_text)


if __name__ == "__main__":
    unittest.main()

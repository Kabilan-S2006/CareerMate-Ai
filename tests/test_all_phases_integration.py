"""Offline end-to-end coverage across the four CareerMate AI phases."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fitz
import numpy as np

from utils.groq_analyzer import analyze_resume_and_job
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
    "Develop inventory management software and apply database design."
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
            "summary": "Develop software for inventory management.",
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
    def encode(self, texts, convert_to_numpy, show_progress_bar):
        del convert_to_numpy, show_progress_bar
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

        phase3 = analyze_semantic_match(
            resume_text,
            _JOB_DESCRIPTION,
            model=FixtureEmbeddingModel(),
        )
        self.assertEqual(phase3["overall_similarity_percent"], 100.0)

        rewrite_response = {
            "rewritten_bullet": (
                "Developed an inventory management application using C++."
            ),
            "unsupported_claims": [],
        }
        with patch(
            "utils.resume_improver.request_groq_completion",
            side_effect=[
                _completion_response(_phase4_response()),
                _completion_response(rewrite_response),
            ],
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

        dashboard = build_improvement_dashboard(
            resume_text,
            _JOB_DESCRIPTION,
            improvement,
            rewritten_bullets=[rewrite],
        )
        pdf_report = generate_improvement_report(
            {
                "resume_summary": phase2["resume"]["summary"],
                "job_description_summary": phase2["job_description"]["summary"],
                "semantic_results": phase3,
                "improvement_dashboard": dashboard,
            }
        )

        self.assertTrue(pdf_report.startswith(b"%PDF-"))
        report = fitz.open(stream=pdf_report, filetype="pdf")
        report_text = "\n".join(page.get_text() for page in report)
        report.close()
        self.assertIn("A software candidate", report_text)
        self.assertIn("Develop software for inventory management.", report_text)
        self.assertIn("Overall estimated cosine similarity", report_text)
        self.assertIn("Clarify the project's purpose.", report_text)
        self.assertIn("database design", report_text)
        self.assertIn("Developed an inventory management application", report_text)


if __name__ == "__main__":
    unittest.main()

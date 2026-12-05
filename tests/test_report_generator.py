"""Offline tests for generated resume improvement PDF reports."""

import unittest

import fitz

from utils.groq_analyzer import InputTooLongError, MAX_INPUT_CHARS
from utils.report_generator import generate_improvement_report


def create_report_data():
    return {
        "resume_summary": "A software candidate with a C++ inventory project.",
        "job_description": "Develop inventory management software.",
        "job_description_summary": "The role develops inventory management software.",
        "semantic_results": {
            "overall_similarity_percent": 82.5,
            "requirements": [
                {
                    "requirement": "Develop inventory software.",
                    "matches": [
                        {
                            "text": "Built an inventory application in C++.",
                            "similarity_percent": 82.5,
                        }
                    ],
                }
            ],
        },
        "improvement_dashboard": {
            "resume_strengths": [
                {
                    "strength": "Practical project experience",
                    "evidence": "Built an inventory application in C++.",
                }
            ],
            "weak_sections": [
                {
                    "section": "Project description",
                    "issue": "The project outcome is unclear.",
                    "evidence": "Built an inventory application in C++.",
                    "recommendation": "Clarify the application's purpose.",
                    "priority": "High",
                }
            ],
            "vague_bullet_points": [
                {
                    "original_bullet": "Worked on an inventory project.",
                    "issue": "The contribution is unclear.",
                }
            ],
            "missing_information": [
                {
                    "topic": "Project outcome",
                    "why_it_matters": "The role focuses on software delivery.",
                    "question": "What did the project help users do?",
                }
            ],
            "priority_improvements": [
                {
                    "recommendation": "Clarify the project's purpose.",
                    "reason": "The job description emphasizes inventory software.",
                    "priority": "High",
                }
            ],
            "supported_keywords": [
                {
                    "keyword": "inventory",
                    "evidence": "Built an inventory application in C++.",
                }
            ],
            "skills_to_verify_or_learn": [
                {
                    "keyword": "database design",
                    "reason": "The job description asks for database experience.",
                }
            ],
            "rewritten_bullets": [
                {
                    "original_bullet": "Worked on an inventory project.",
                    "rewritten_bullet": "Contributed to an inventory project.",
                }
            ],
            "checklist": [
                {
                    "task": "Clarify the project's purpose.",
                    "category": "Priority improvement",
                    "priority": "High",
                }
            ],
        },
    }


class ReportGeneratorTests(unittest.TestCase):
    def test_report_contains_phase_summaries_and_improvement_sections(self):
        report_bytes = generate_improvement_report(create_report_data())

        self.assertTrue(report_bytes.startswith(b"%PDF-"))
        document = fitz.open(stream=report_bytes, filetype="pdf")
        report_text = "\n".join(page.get_text() for page in document)
        document.close()

        for expected_text in (
            "Resume summary",
            "A software candidate",
            "Original job description",
            "Develop inventory management software.",
            "Job description summary",
            "Semantic matching",
            "82.5%",
            "Resume strengths",
            "Weak sections and recommendations",
            "Suggested bullet-point rewrites",
            "Vague or unclear bullet points",
            "Worked on an inventory project.",
            "ATS keywords supported by resume evidence",
            "Skills to verify or learn",
            "Improvement checklist",
            "Built an inventory application in C++.",
            "Contributed to an inventory project.",
        ):
            with self.subTest(expected_text=expected_text):
                self.assertIn(expected_text, report_text)

    def test_long_report_is_paginated(self):
        data = create_report_data()
        data["improvement_dashboard"]["priority_improvements"][0][
            "recommendation"
        ] = "Improve the resume. " * 1200

        report_bytes = generate_improvement_report(data)
        document = fitz.open(stream=report_bytes, filetype="pdf")
        report_text = "\n".join(page.get_text() for page in document)

        self.assertGreater(document.page_count, 1)
        self.assertIn("Improve the resume.", report_text)
        document.close()

    def test_missing_or_invalid_report_data_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_improvement_report({})

        invalid_data = create_report_data()
        invalid_data["semantic_results"]["overall_similarity_percent"] = 150
        with self.assertRaisesRegex(ValueError, "between -100 and 100"):
            generate_improvement_report(invalid_data)

    def test_report_accepts_job_description_at_character_limit(self):
        data = create_report_data()
        data["job_description"] = "J" * MAX_INPUT_CHARS

        report_bytes = generate_improvement_report(data)

        self.assertTrue(report_bytes.startswith(b"%PDF-"))

    def test_report_rejects_job_description_over_character_limit(self):
        data = create_report_data()
        data["job_description"] = "J" * (MAX_INPUT_CHARS + 1)

        with self.assertRaises(InputTooLongError):
            generate_improvement_report(data)

    def test_report_rejects_empty_job_description(self):
        data = create_report_data()
        data["job_description"] = " \t\r\n "

        with self.assertRaises(ValueError):
            generate_improvement_report(data)

    def test_missing_dashboard_fields_are_rejected(self):
        invalid_data = create_report_data()
        del invalid_data["improvement_dashboard"]["checklist"]

        with self.assertRaisesRegex(ValueError, "checklist must be a list"):
            generate_improvement_report(invalid_data)


if __name__ == "__main__":
    unittest.main()

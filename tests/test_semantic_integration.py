"""Offline tests joining PDF extraction, Groq analysis, and semantic matching."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fitz
import numpy as np

from utils.groq_analyzer import analyze_resume_and_job
from utils.pdf_extractor import extract_pdf_text
from utils.semantic_matcher import analyze_semantic_match


def create_valid_analysis():
    """Return a minimal complete response accepted by the Phase 2 validator."""
    return {
        "resume": {
            "summary": "A software project resume.",
            "technical_skills": ["C++"],
            "soft_skills": [],
            "programming_languages": ["C++"],
            "tools_and_technologies": [],
            "education": [],
            "projects": ["Inventory application"],
            "relevant_experience": [],
        },
        "job_description": {
            "job_title": "Software intern",
            "required_technical_skills": ["Inventory software experience"],
            "preferred_skills": [],
            "responsibilities": ["Build stock management software"],
            "experience_requirements": [],
            "summary": "Build inventory management software.",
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


class FixtureEmbeddingModel:
    """Small deterministic encoder for offline pipeline tests."""

    def encode(self, texts, convert_to_numpy, show_progress_bar):
        del convert_to_numpy, show_progress_bar
        vectors = []
        for text in texts:
            if "inventory" in text.lower() or "stock" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class ExistingPhaseIntegrationTests(unittest.TestCase):
    def test_pdf_text_flows_through_groq_and_semantic_analysis(self):
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "Developed an inventory management application using C++.",
        )
        pdf_bytes = pdf.tobytes()
        pdf.close()

        resume_text, extraction_error = extract_pdf_text(pdf_bytes)
        self.assertIsNone(extraction_error)
        self.assertIn("inventory management application", resume_text.lower())

        job_description = (
            "Experience developing inventory and stock management software."
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(create_valid_analysis())
                    )
                )
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(return_value=response),
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=client):
                phase2_result = analyze_resume_and_job(
                    resume_text,
                    job_description,
                )

        self.assertEqual(
            phase2_result["resume"]["summary"],
            "A software project resume.",
        )
        phase2_input = json.loads(
            client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        )
        self.assertEqual(phase2_input["resume"], resume_text)
        self.assertEqual(phase2_input["job_description"], job_description)

        phase3_result = analyze_semantic_match(
            resume_text,
            job_description,
            model=FixtureEmbeddingModel(),
        )
        self.assertEqual(phase3_result["overall_similarity_percent"], 100.0)
        self.assertIn(
            "Developed an inventory management application",
            phase3_result["requirements"][0]["matches"][0]["text"],
        )


if __name__ == "__main__":
    unittest.main()

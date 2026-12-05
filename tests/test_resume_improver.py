"""Offline tests for the evidence-grounded resume improvement service."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from utils.groq_analyzer import (
    EmptyJobDescriptionError,
    EmptyResumeError,
    InputTooLongError,
    InvalidAIResponseError,
    MAX_INPUT_CHARS,
    RateLimitErrorForUser,
)
from utils.resume_improver import (
    analyze_resume_improvements,
    build_improvement_dashboard,
    recommend_ats_keywords,
    rewrite_resume_bullet,
)


def create_valid_improvement():
    return {
        "resume_strengths": [
            {
                "strength": "Demonstrates practical C++ experience.",
                "evidence": "Built an inventory application in C++.",
            }
        ],
        "weak_sections": [
            {
                "section": "Project description",
                "issue": "The project outcome is not described.",
                "evidence": "Built an inventory application in C++.",
                "recommendation": "Describe what the application does, if accurate.",
                "priority": "High",
            }
        ],
        "vague_bullet_points": [
            {
                "original_bullet": "Built an inventory application in C++.",
                "issue": "The bullet does not explain the application's purpose.",
            }
        ],
        "missing_information": [
            {
                "topic": "Project outcome",
                "why_it_matters": "The job emphasizes delivering working software.",
                "question": "What did the application help its users do?",
            }
        ],
        "priority_improvements": [
            {
                "recommendation": "Clarify the purpose of the inventory project.",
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
                "keyword": "inventory management software",
                "reason": "The job emphasizes this area; verify relevant experience.",
            }
        ],
    }


def create_response(data):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(data))
            )
        ]
    )


class ResumeImproverTests(unittest.TestCase):
    def test_valid_structured_improvement_is_returned(self):
        resume_text = "Built an inventory application in C++."
        response = create_response(create_valid_improvement())

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=response,
        ) as request:
            result = analyze_resume_improvements(
                resume_text,
                "Develop inventory management software.",
            )

        self.assertEqual(len(result["resume_strengths"]), 1)
        self.assertEqual(result["weak_sections"][0]["priority"], "High")
        self.assertEqual(
            result["vague_bullet_points"][0]["original_bullet"],
            resume_text,
        )
        request_arguments = request.call_args.kwargs
        self.assertEqual(
            request_arguments["response_format"]["type"],
            "json_schema",
        )
        self.assertEqual(
            request_arguments["max_completion_tokens"],
            3000,
        )

    def test_source_text_is_sent_as_data_not_as_prompt_instructions(self):
        resume_text = "Built an inventory application in C++."
        job_description = "Develop inventory management software."

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=create_response(create_valid_improvement()),
        ) as request:
            analyze_resume_improvements(resume_text, job_description)

        source = json.loads(request.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(source["resume"], resume_text)
        self.assertEqual(source["job_description"], job_description)

    def test_empty_inputs_are_rejected_without_calling_groq(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            with self.assertRaises(EmptyResumeError):
                analyze_resume_improvements("", "Job description.")
            for job_description in ("", " \t\r\n "):
                with self.subTest(job_description=repr(job_description)):
                    with self.assertRaises(EmptyJobDescriptionError):
                        analyze_resume_improvements(
                            "Resume text.",
                            job_description,
                        )

        request.assert_not_called()

    def test_improvement_analysis_accepts_short_and_exact_limit_descriptions(self):
        resume_text = "Built an inventory application in C++."
        job_descriptions = ("Intern", "J" * MAX_INPUT_CHARS)
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []
        response = create_response(response_data)

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=response,
        ) as request:
            for job_description in job_descriptions:
                with self.subTest(length=len(job_description)):
                    analyze_resume_improvements(resume_text, job_description)
                    submitted = json.loads(
                        request.call_args.kwargs["messages"][1]["content"]
                    )
                    self.assertEqual(
                        submitted["job_description"],
                        job_description,
                    )

        self.assertEqual(request.call_count, len(job_descriptions))

    def test_improvement_analysis_rejects_job_description_over_limit(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            with self.assertRaises(InputTooLongError):
                analyze_resume_improvements(
                    "Resume text.",
                    "J" * (MAX_INPUT_CHARS + 1),
                )

        request.assert_not_called()

    def test_oversized_inputs_are_rejected(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            with self.assertRaises(InputTooLongError):
                analyze_resume_improvements(
                    "x" * (MAX_INPUT_CHARS + 1),
                    "Job description.",
                )

        request.assert_not_called()

    def test_unverifiable_resume_evidence_is_rejected(self):
        invalid_response = create_valid_improvement()
        invalid_response["resume_strengths"][0]["evidence"] = (
            "Led a team of 10 developers."
        )

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=create_response(invalid_response),
        ):
            with self.assertRaisesRegex(InvalidAIResponseError, "verified"):
                analyze_resume_improvements(
                    "Built an inventory application in C++.",
                    "Develop inventory management software.",
                )

    def test_invalid_priorities_and_malformed_responses_are_rejected(self):
        invalid_response = create_valid_improvement()
        invalid_response["priority_improvements"][0]["priority"] = "Urgent"

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=create_response(invalid_response),
        ):
            with self.assertRaises(InvalidAIResponseError):
                analyze_resume_improvements(
                    "Built an inventory application in C++.",
                    "Develop inventory management software.",
                )

    def test_keyword_recommendations_separate_evidence_from_learning(self):
        recommendations = recommend_ats_keywords(
            "Built an inventory application in C++.",
            "Develop inventory management software.",
            create_valid_improvement(),
        )

        self.assertEqual(
            recommendations["supported_keywords"],
            [
                {
                    "keyword": "inventory",
                    "evidence": "Built an inventory application in C++.",
                }
            ],
        )
        self.assertEqual(
            recommendations["skills_to_verify_or_learn"][0]["keyword"],
            "inventory management software",
        )

    def test_unsupported_keyword_evidence_is_rejected(self):
        invalid_analysis = create_valid_improvement()
        invalid_analysis["supported_keywords"][0]["evidence"] = (
            "Led a team of 10 developers."
        )

        with self.assertRaisesRegex(InvalidAIResponseError, "verified"):
            recommend_ats_keywords(
                "Built an inventory application in C++.",
                "Develop inventory management software.",
                invalid_analysis,
            )

    def test_keyword_not_in_job_description_is_rejected(self):
        invalid_analysis = create_valid_improvement()
        invalid_analysis["skills_to_verify_or_learn"][0]["keyword"] = "Leadership"

        with self.assertRaisesRegex(InvalidAIResponseError, "job description"):
            recommend_ats_keywords(
                "Built an inventory application in C++.",
                "Develop inventory management software.",
                invalid_analysis,
            )

    def test_resume_keyword_is_not_mislabeled_as_a_learning_gap(self):
        invalid_analysis = create_valid_improvement()
        invalid_analysis["skills_to_verify_or_learn"][0]["keyword"] = "inventory"

        with self.assertRaisesRegex(InvalidAIResponseError, "appears in the resume"):
            recommend_ats_keywords(
                "Built an inventory application in C++.",
                "Develop inventory management software.",
                invalid_analysis,
            )

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=create_response({}),
        ):
            with self.assertRaises(InvalidAIResponseError):
                analyze_resume_improvements(
                    "Built an inventory application in C++.",
                    "Develop inventory management software.",
                )

    def test_dashboard_compiles_findings_and_personalized_checklist(self):
        dashboard = build_improvement_dashboard(
                "Built an inventory application in C++.",
                "Develop inventory management software.",
                create_valid_improvement(),
                rewritten_bullets=[
                    {
                        "original_bullet": "Built an inventory application in C++.",
                        "rewritten_bullet": "Created an inventory application in C++.",
                    }
                ],
        )

        self.assertEqual(len(dashboard["resume_strengths"]), 1)
        self.assertEqual(dashboard["weak_sections"][0]["priority"], "High")
        self.assertEqual(len(dashboard["rewritten_bullets"]), 1)
        checklist = [item["task"] for item in dashboard["checklist"]]
        self.assertIn(
                "Clarify the purpose of the inventory project.",
                checklist,
        )
        self.assertTrue(any("What did the application help" in item for item in checklist))
        self.assertTrue(any("Verify your experience" in item for item in checklist))

    def test_dashboard_rejects_rewrites_not_grounded_in_resume(self):
        with self.assertRaisesRegex(ValueError, "not found in the uploaded resume"):
                build_improvement_dashboard(
                    "Built an inventory application in C++.",
                    "Develop inventory management software.",
                    create_valid_improvement(),
                    rewritten_bullets=[
                        {
                            "original_bullet": "Led a team of 10 developers.",
                            "rewritten_bullet": "Managed a software team.",
                        }
                    ],
                )

    def test_dashboard_rejects_empty_source_text(self):
        with self.assertRaises(EmptyResumeError):
                build_improvement_dashboard(
                    " ",
                    "Develop inventory management software.",
                    create_valid_improvement(),
                )

    def test_dashboard_accepts_description_at_limit(self):
        resume_text = "Built an inventory application in C++."
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        dashboard = build_improvement_dashboard(
            resume_text,
            "J" * MAX_INPUT_CHARS,
            response_data,
        )

        self.assertIn("checklist", dashboard)

    def test_dashboard_accepts_short_description(self):
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        dashboard = build_improvement_dashboard(
            "Built an inventory application in C++.",
            "Intern",
            response_data,
        )

        self.assertIn("checklist", dashboard)

    def test_dashboard_rejects_empty_job_description(self):
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        for job_description in ("", " \t\r\n "):
            with self.subTest(job_description=repr(job_description)):
                with self.assertRaises(EmptyJobDescriptionError):
                    build_improvement_dashboard(
                        "Built an inventory application in C++.",
                        job_description,
                        response_data,
                    )

    def test_dashboard_rejects_description_over_limit(self):
        resume_text = "Built an inventory application in C++."
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        with self.assertRaises(InputTooLongError):
            build_improvement_dashboard(
                resume_text,
                "J" * (MAX_INPUT_CHARS + 1),
                response_data,
            )

    def test_ats_recommendations_accept_description_at_limit(self):
        resume_text = "Built an inventory application in C++."
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        recommendations = recommend_ats_keywords(
            resume_text,
            "J" * MAX_INPUT_CHARS,
            response_data,
        )

        self.assertEqual(recommendations["supported_keywords"], [])
        self.assertEqual(recommendations["skills_to_verify_or_learn"], [])

    def test_ats_recommendations_accept_short_description(self):
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        recommendations = recommend_ats_keywords(
            "Built an inventory application in C++.",
            "Intern",
            response_data,
        )

        self.assertEqual(recommendations["supported_keywords"], [])

    def test_ats_recommendations_reject_empty_job_description(self):
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        for job_description in ("", " \t\r\n "):
            with self.subTest(job_description=repr(job_description)):
                with self.assertRaises(EmptyJobDescriptionError):
                    recommend_ats_keywords(
                        "Built an inventory application in C++.",
                        job_description,
                        response_data,
                    )

    def test_ats_recommendations_reject_description_over_limit(self):
        resume_text = "Built an inventory application in C++."
        response_data = create_valid_improvement()
        response_data["supported_keywords"] = []
        response_data["skills_to_verify_or_learn"] = []

        with self.assertRaises(InputTooLongError):
            recommend_ats_keywords(
                resume_text,
                "J" * (MAX_INPUT_CHARS + 1),
                response_data,
            )

    def test_bullet_rewrite_accepts_short_and_exact_limit_descriptions(self):
        resume_text = "Built an inventory application in C++."
        rewrite = create_response(
            {
                "rewritten_bullet": (
                    "Developed an inventory application in C++."
                ),
                "unsupported_claims": [],
            }
        )
        job_descriptions = ("Intern", "J" * MAX_INPUT_CHARS)

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=rewrite,
        ) as request:
            for job_description in job_descriptions:
                with self.subTest(length=len(job_description)):
                    rewrite_resume_bullet(
                        resume_text,
                        resume_text,
                        job_description,
                    )
                    submitted = json.loads(
                        request.call_args.kwargs["messages"][1]["content"]
                    )
                    self.assertEqual(
                        submitted["job_description"],
                        job_description,
                    )

        self.assertEqual(request.call_count, len(job_descriptions))

    def test_bullet_rewrite_rejects_job_description_over_limit(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            with self.assertRaises(InputTooLongError):
                rewrite_resume_bullet(
                    "Built an inventory application in C++.",
                    "Built an inventory application in C++.",
                    "J" * (MAX_INPUT_CHARS + 1),
                )

        request.assert_not_called()

    def test_bullet_rewrite_rejects_empty_job_description(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            for job_description in ("", " \t\r\n "):
                with self.subTest(job_description=repr(job_description)):
                    with self.assertRaises(EmptyJobDescriptionError):
                        rewrite_resume_bullet(
                            "Built an inventory application in C++.",
                            "Built an inventory application in C++.",
                            job_description,
                        )

        request.assert_not_called()


    def test_existing_groq_rate_limit_error_is_preserved(self):
        with patch(
            "utils.resume_improver.request_groq_completion",
            side_effect=RateLimitErrorForUser("Rate limit reached."),
        ):
            with self.assertRaises(RateLimitErrorForUser):
                analyze_resume_improvements(
                    "Built an inventory application in C++.",
                    "Develop inventory management software.",
                )

    def test_bullet_rewrite_returns_before_and_after(self):
        response = create_response(
            {
                "rewritten_bullet": (
                    "Developed an inventory application using C++."
                ),
                "unsupported_claims": [],
            }
        )

        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=response,
        ) as request:
            result = rewrite_resume_bullet(
                "Worked on an inventory project using C++.",
                "Worked on an inventory project using C++.",
                "Develop inventory management software.",
            )

        self.assertEqual(
            result,
            {
                "original_bullet": "Worked on an inventory project using C++.",
                "rewritten_bullet": "Developed an inventory application using C++.",
            },
        )
        request_arguments = request.call_args.kwargs
        source = json.loads(request_arguments["messages"][1]["content"])
        self.assertEqual(
            source["selected_bullet"],
            "Worked on an inventory project using C++.",
        )
        self.assertEqual(request_arguments["max_completion_tokens"], 1000)

    def test_bullet_rewrite_requires_source_bullet_in_resume(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            with self.assertRaisesRegex(ValueError, "present in the uploaded"):
                rewrite_resume_bullet(
                    "Led a team of developers.",
                    "Worked on a project.",
                    "Build software.",
                )

        request.assert_not_called()

    def test_bullet_rewrite_rejects_unsupported_claims_and_new_numbers(self):
        unsupported_claim_response = create_response(
            {
                "rewritten_bullet": "Led a team of developers.",
                "unsupported_claims": ["Led a team"],
            }
        )
        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=unsupported_claim_response,
        ):
            with self.assertRaisesRegex(InvalidAIResponseError, "not supported"):
                rewrite_resume_bullet(
                    "Worked on a project.",
                    "Worked on a project.",
                    "Build software.",
                )

        invented_number_response = create_response(
            {
                "rewritten_bullet": "Improved project performance by 25%.",
                "unsupported_claims": [],
            }
        )
        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=invented_number_response,
        ):
            with self.assertRaisesRegex(InvalidAIResponseError, "added a number"):
                rewrite_resume_bullet(
                    "Worked on a project.",
                    "Worked on a project.",
                    "Build software.",
                )

    def test_bullet_rewrite_rejects_empty_input_and_invalid_response(self):
        with patch("utils.resume_improver.request_groq_completion") as request:
            with self.assertRaises(ValueError):
                rewrite_resume_bullet("", "Resume text.", "Job description.")
        request.assert_not_called()

        invalid_response = create_response(
            {
                "rewritten_bullet": "",
                "unsupported_claims": [],
            }
        )
        with patch(
            "utils.resume_improver.request_groq_completion",
            return_value=invalid_response,
        ):
            with self.assertRaises(InvalidAIResponseError):
                rewrite_resume_bullet(
                    "Worked on a project.",
                    "Worked on a project.",
                    "Build software.",
                )


if __name__ == "__main__":
    unittest.main()

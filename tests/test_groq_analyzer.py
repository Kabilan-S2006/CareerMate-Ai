"""Offline tests for Groq analysis validation and input handling."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APIConnectionError, AuthenticationError, RateLimitError

from utils.groq_analyzer import (
    EmptyJobDescriptionError,
    EmptyResumeError,
    GroqConnectionErrorForUser,
    InvalidAPIKeyError,
    InputTooLongError,
    InvalidAIResponseError,
    MAX_INPUT_CHARS,
    MissingAPIKeyError,
    RateLimitErrorForUser,
    analyze_resume_and_job,
)


def create_valid_response():
    """Build the smallest response that contains every required field."""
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


class GroqAnalyzerTests(unittest.TestCase):
    def test_empty_resume_is_rejected(self):
        with self.assertRaises(EmptyResumeError):
            analyze_resume_and_job("", "Internship description")

    def test_empty_job_description_is_rejected(self):
        with self.assertRaises(EmptyJobDescriptionError):
            analyze_resume_and_job("Resume text", "  ")

    def test_very_long_resume_is_rejected_without_truncating(self):
        long_resume = "x" * (MAX_INPUT_CHARS + 1)
        with self.assertRaises(InputTooLongError):
            analyze_resume_and_job(long_resume, "Internship description")

    def test_missing_api_key_is_reported_without_calling_groq(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with patch("utils.groq_analyzer.Groq") as groq_client:
                with self.assertRaises(MissingAPIKeyError):
                    analyze_resume_and_job("Resume text", "Internship description")
        groq_client.assert_not_called()

    def test_valid_structured_response_is_returned(self):
        response_json = json.dumps(create_valid_response())
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=response_json)
                )
            ]
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(return_value=response)
                )
            )
        )

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "test-model"},
        ):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                result = analyze_resume_and_job(
                    "Resume text",
                    "Internship description",
                )

        self.assertEqual(result["resume"]["summary"], "A student resume.")
        call = groq_client.chat.completions.create.call_args
        self.assertEqual(call.kwargs["model"], "test-model")
        self.assertEqual(call.kwargs["response_format"]["type"], "json_schema")

    def test_invalid_json_response_is_rejected(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="not JSON"))
            ]
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(return_value=response)
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                with self.assertRaises(InvalidAIResponseError):
                    analyze_resume_and_job("Resume text", "Internship description")

    def test_incomplete_json_response_is_rejected(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="{}"))
            ]
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(return_value=response)
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                with self.assertRaises(InvalidAIResponseError):
                    analyze_resume_and_job("Resume text", "Internship description")

    def test_invalid_api_key_message_does_not_expose_sdk_details(self):
        sdk_error = AuthenticationError(
            "secret-test-key was rejected",
            response=httpx.Response(
                401,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body={"message": "secret-test-key"},
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(side_effect=sdk_error)
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "secret-test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                with self.assertRaises(InvalidAPIKeyError) as error:
                    analyze_resume_and_job("Resume text", "Internship description")

        self.assertNotIn("secret-test-key", str(error.exception))

    def test_connection_errors_are_shown_safely(self):
        sdk_error = APIConnectionError(
            message="secret-test-key connection detail",
            request=httpx.Request("POST", "https://api.groq.com"),
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(side_effect=sdk_error)
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "secret-test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                with self.assertRaises(GroqConnectionErrorForUser) as error:
                    analyze_resume_and_job("Resume text", "Internship description")

        self.assertNotIn("secret-test-key", str(error.exception))

    def test_rate_limit_has_a_safe_user_message(self):
        sdk_error = RateLimitError(
            "secret-test-key rate limit detail",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body={"message": "secret-test-key"},
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(side_effect=sdk_error)
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "secret-test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                with self.assertRaises(RateLimitErrorForUser) as error:
                    analyze_resume_and_job("Resume text", "Internship description")

        self.assertNotIn("secret-test-key", str(error.exception))


if __name__ == "__main__":
    unittest.main()

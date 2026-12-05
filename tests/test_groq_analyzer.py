"""Offline tests for Groq analysis validation and input handling."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    RateLimitError,
)

from utils.groq_analyzer import (
    EmptyJobDescriptionError,
    EmptyResumeError,
    GroqConnectionErrorForUser,
    GroqServiceError,
    InvalidAPIKeyError,
    InputTooLongError,
    InvalidAIResponseError,
    MAX_INPUT_CHARS,
    MissingAPIKeyError,
    QuotaExhaustedError,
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
        with patch("utils.groq_analyzer.Groq") as groq_client:
            for job_description in ("", " \t\r\n "):
                with self.subTest(job_description=repr(job_description)):
                    with self.assertRaises(EmptyJobDescriptionError):
                        analyze_resume_and_job("Resume text", job_description)
        groq_client.assert_not_called()

    def test_short_and_exact_limit_job_descriptions_are_sent_unchanged(self):
        response_json = json.dumps(create_valid_response())
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=response_json)
                )
            ]
        )
        completion = unittest.mock.Mock(return_value=response)
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )
        descriptions = ("Intern", "J" * MAX_INPUT_CHARS)

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                for job_description in descriptions:
                    with self.subTest(length=len(job_description)):
                        analyze_resume_and_job("Resume text", job_description)
                        submitted = json.loads(
                            completion.call_args.kwargs["messages"][1]["content"]
                        )
                        self.assertEqual(
                            submitted["job_description"],
                            job_description,
                        )

        self.assertEqual(completion.call_count, len(descriptions))

    def test_job_description_one_character_over_limit_is_rejected(self):
        with patch("utils.groq_analyzer.Groq") as groq_client:
            with self.assertRaises(InputTooLongError):
                analyze_resume_and_job(
                    "Resume text",
                    "J" * (MAX_INPUT_CHARS + 1),
                )
        groq_client.assert_not_called()

    def test_shape_valid_but_empty_job_analysis_is_rejected(self):
        for summary in ("", "Could not find the description."):
            empty_analysis = create_valid_response()
            empty_analysis["job_description"] = {
                "job_title": "",
                "required_technical_skills": [],
                "preferred_skills": [],
                "responsibilities": [],
                "experience_requirements": [],
                "summary": summary,
            }
            response = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(empty_analysis)
                        )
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

            with self.subTest(summary=summary):
                with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
                    with patch(
                        "utils.groq_analyzer.Groq",
                        return_value=groq_client,
                    ):
                        with self.assertRaises(InvalidAIResponseError):
                            analyze_resume_and_job(
                                "Resume text",
                                "JD-TRACE-MARKER-7F3A: Build an inventory application.",
                            )

            groq_client.chat.completions.create.assert_called_once()

    def test_empty_optional_job_fields_are_preserved(self):
        response_data = create_valid_response()
        response_data["job_description"] = {
            "job_title": "",
            "required_technical_skills": [],
            "preferred_skills": [],
            "responsibilities": [],
            "experience_requirements": [],
            "summary": "An internship opportunity.",
        }
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(response_data)
                    )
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

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                result = analyze_resume_and_job(
                    "Resume text",
                    "Intern",
                )

        self.assertEqual(result["job_description"]["job_title"], "")
        self.assertEqual(
            result["job_description"]["required_technical_skills"],
            [],
        )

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
            with patch("utils.groq_analyzer.time.sleep"):
                with patch("utils.groq_analyzer.Groq", return_value=groq_client):
                    with self.assertRaises(RateLimitErrorForUser) as error:
                        analyze_resume_and_job(
                            "Resume text",
                            "Internship description",
                        )

        self.assertNotIn("secret-test-key", str(error.exception))
        self.assertEqual(groq_client.chat.completions.create.call_count, 3)

    def test_temporary_rate_limit_respects_retry_after_header(self):
        rate_limit = RateLimitError(
            "temporary limit",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
                headers={"retry-after": "1.25"},
            ),
            body={"error": {"code": "rate_limit_exceeded"}},
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(create_valid_response())
                    )
                )
            ]
        )
        completion = unittest.mock.Mock(side_effect=[rate_limit, response])
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.time.sleep") as sleep:
                with patch(
                    "utils.groq_analyzer.Groq",
                    return_value=groq_client,
                ) as groq_factory:
                    result = analyze_resume_and_job(
                        "Resume text",
                        "Internship description",
                    )

        self.assertEqual(result["resume"]["summary"], "A student resume.")
        self.assertEqual(completion.call_count, 2)
        sleep.assert_called_once_with(1.25)
        self.assertEqual(groq_factory.call_args.kwargs["max_retries"], 0)

    def test_retry_after_milliseconds_header_is_respected(self):
        rate_limit = RateLimitError(
            "temporary limit",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
                headers={"retry-after-ms": "250"},
            ),
            body={"error": {"message": "try again"}},
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(create_valid_response())
                    )
                )
            ]
        )
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(
                        side_effect=[rate_limit, response]
                    )
                )
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.time.sleep") as sleep:
                with patch(
                    "utils.groq_analyzer.Groq",
                    return_value=groq_client,
                ):
                    analyze_resume_and_job("Resume text", "Internship description")

        sleep.assert_called_once_with(0.25)

    def test_exhausted_quota_is_not_retried(self):
        sdk_error = RateLimitError(
            "quota exhausted",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
                headers={"retry-after": "1"},
            ),
            body={
                "error": {
                    "code": "insufficient_quota",
                    "message": "You exceeded your current quota.",
                }
            },
        )
        completion = unittest.mock.Mock(side_effect=sdk_error)
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.time.sleep") as sleep:
                with patch(
                    "utils.groq_analyzer.Groq",
                    return_value=groq_client,
                ):
                    with self.assertRaises(QuotaExhaustedError) as error:
                        analyze_resume_and_job(
                            "Resume text",
                            "Internship description",
                        )

        self.assertEqual(completion.call_count, 1)
        sleep.assert_not_called()
        self.assertIn("Groq Console", str(error.exception))
        self.assertIn("cannot verify", str(error.exception))

    def test_ambiguous_rate_limit_retries_only_to_the_fixed_limit(self):
        sdk_error = RateLimitError(
            "secret-test-key",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body={"error": {"message": "rate limit"}},
        )
        completion = unittest.mock.Mock(side_effect=sdk_error)
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.time.sleep") as sleep:
                with patch(
                    "utils.groq_analyzer.Groq",
                    return_value=groq_client,
                ):
                    with self.assertRaises(RateLimitErrorForUser) as error:
                        analyze_resume_and_job(
                            "Resume text",
                            "Internship description",
                        )

        self.assertEqual(completion.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [1, 2],
        )
        self.assertNotIn("secret-test-key", str(error.exception))
        self.assertIn("exact limit could not be determined", str(error.exception))

    def test_long_retry_after_is_not_retried_early(self):
        sdk_error = RateLimitError(
            "temporary limit",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
                headers={"retry-after": "120"},
            ),
            body={"error": {"code": "rate_limit_exceeded"}},
        )
        completion = unittest.mock.Mock(side_effect=sdk_error)
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.time.sleep") as sleep:
                with patch(
                    "utils.groq_analyzer.Groq",
                    return_value=groq_client,
                ):
                    with self.assertRaises(RateLimitErrorForUser) as error:
                        analyze_resume_and_job(
                            "Resume text",
                            "Internship description",
                        )

        self.assertEqual(completion.call_count, 1)
        sleep.assert_not_called()
        self.assertIn("120 seconds", str(error.exception))

    def test_non_429_status_is_not_retried(self):
        sdk_error = APIStatusError(
            "server error",
            response=httpx.Response(
                500,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body={"message": "server error"},
        )
        completion = unittest.mock.Mock(side_effect=sdk_error)
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=completion)
            )
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("utils.groq_analyzer.time.sleep") as sleep:
                with patch(
                    "utils.groq_analyzer.Groq",
                    return_value=groq_client,
                ) as groq_factory:
                    with self.assertRaises(GroqServiceError):
                        analyze_resume_and_job(
                            "Resume text",
                            "Internship description",
                        )

        self.assertEqual(completion.call_count, 1)
        self.assertEqual(groq_factory.call_args.kwargs["max_retries"], 0)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()

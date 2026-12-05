"""Offline tests for the demo access-code gate."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from utils.access_control import AUTHENTICATED_KEY


_ACCESS_CODE = "offline-test-code"


def _app_path():
    return Path(__file__).resolve().parents[1] / "app.py"


def _run_with_secrets(secrets):
    app = AppTest.from_file(str(_app_path()))
    with patch("utils.access_control.st.secrets", secrets):
        app.run()
    return app


def _submit_code(app, entered_code, secrets):
    with patch("utils.access_control.st.secrets", secrets):
        app.text_input[0].set_value(entered_code)
        next(
            button for button in app.button if button.label == "Unlock"
        ).click().run()


def _authentication_state(app):
    try:
        return app.session_state[AUTHENTICATED_KEY]
    except KeyError:
        return None


class AccessControlTests(unittest.TestCase):
    def test_valid_code_opens_the_application(self):
        app = _run_with_secrets({"DEMO_ACCESS_CODE": _ACCESS_CODE})
        _submit_code(app, _ACCESS_CODE, {"DEMO_ACCESS_CODE": _ACCESS_CODE})

        self.assertIs(_authentication_state(app), True)
        self.assertTrue(app.sidebar.radio)
        self.assertTrue(
            any("Welcome to CareerMate AI" in title.value for title in app.title)
        )
        self.assertFalse(app.exception)

    def test_invalid_code_is_rejected_without_disclosing_configured_code(self):
        app = _run_with_secrets({"DEMO_ACCESS_CODE": _ACCESS_CODE})
        _submit_code(app, "incorrect-code", {"DEMO_ACCESS_CODE": _ACCESS_CODE})

        self.assertIsNone(_authentication_state(app))
        self.assertTrue(
            any("Invalid access code." in error.value for error in app.error)
        )
        self.assertFalse(app.sidebar.radio)
        self.assertNotIn(_ACCESS_CODE, str([error.value for error in app.error]))

    def test_missing_or_empty_secret_fails_closed(self):
        for secrets in ({}, {"DEMO_ACCESS_CODE": ""}):
            with self.subTest(secrets=secrets):
                app = _run_with_secrets(secrets)

                self.assertIsNone(_authentication_state(app))
                self.assertTrue(
                    any(
                        "Demo access is not configured" in error.value
                        for error in app.error
                    )
                )
                self.assertFalse(app.text_input)
                self.assertFalse(app.sidebar.radio)
                self.assertFalse(app.exception)

    def test_authentication_persists_across_streamlit_reruns(self):
        app = _run_with_secrets({"DEMO_ACCESS_CODE": _ACCESS_CODE})
        _submit_code(app, _ACCESS_CODE, {"DEMO_ACCESS_CODE": _ACCESS_CODE})

        app.run()

        self.assertIs(_authentication_state(app), True)
        self.assertTrue(app.sidebar.radio)
        self.assertFalse(app.text_input)
        self.assertFalse(app.exception)

    def test_logout_clears_authentication_and_returns_to_gate(self):
        secrets = {"DEMO_ACCESS_CODE": _ACCESS_CODE}
        app = _run_with_secrets(secrets)
        _submit_code(app, _ACCESS_CODE, secrets)

        with patch("utils.access_control.st.secrets", secrets):
            next(
                button
                for button in app.sidebar.button
                if button.label == "Log out"
            ).click().run()

        self.assertIsNone(_authentication_state(app))
        self.assertTrue(app.text_input)
        self.assertFalse(app.sidebar.radio)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()

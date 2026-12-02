"""Smoke tests for application startup and sidebar navigation."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class NavigationTests(unittest.TestCase):
    def test_sidebar_navigation_loads_each_application_page(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()

        self.assertEqual(app.sidebar.radio[0].value, "Dashboard")
        self.assertFalse(app.exception)

        app.sidebar.radio[0].set_value("Resume Analyzer").run()
        app.text_area[0].set_value("Develop inventory management software.").run()
        self.assertEqual(
            app.session_state["job_description"],
            "Develop inventory management software.",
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
                if page_name == "Resume Analyzer":
                    self.assertEqual(
                        app.text_area[0].value,
                        "Develop inventory management software.",
                    )


if __name__ == "__main__":
    unittest.main()

"""Offline tests for semantic text preprocessing and chunking."""

import unittest
from unittest.mock import patch

import numpy as np

from utils.groq_analyzer import MAX_INPUT_CHARS
from utils.semantic_matcher import (
    DEFAULT_EMBEDDING_MODEL,
    analyze_semantic_match,
    chunk_text,
    clean_text,
    build_faiss_index,
    generate_embeddings,
    load_embedding_model,
    search_similar_resume_sections,
)


class SemanticTextPreprocessingTests(unittest.TestCase):
    def test_clean_text_normalizes_whitespace_and_preserves_paragraphs(self):
        text = (
            "  Python\tDeveloper \r\n\r\n"
            " Developed\u00a0software \n\n\nBuilt apps  "
        )

        self.assertEqual(
            clean_text(text),
            "Python Developer\n\nDeveloped software\n\nBuilt apps",
        )

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text(" \n\t "), [])

    def test_sentences_are_grouped_without_being_split(self):
        chunks = chunk_text(
            "Built an inventory application. Improved stock tracking.",
            max_chars=30,
        )

        self.assertEqual(
            chunks,
            [
                "Built an inventory application.",
                "Improved stock tracking.",
            ],
        )

    def test_common_abbreviations_do_not_create_sentence_splits(self):
        chunks = chunk_text(
            "Used tools, e.g. Python and SQL. Led two projects.",
            max_chars=25,
        )

        self.assertEqual(
            chunks,
            [
                "Used tools, e.g. Python and SQL.",
                "Led two projects.",
            ],
        )

    def test_bullet_lines_remain_separate_when_the_limit_requires_it(self):
        chunks = chunk_text("• Built APIs\n• Tested services", max_chars=12)

        self.assertEqual(chunks, ["• Built APIs", "• Tested services"])

    def test_long_sentence_is_kept_intact(self):
        sentence = "Designed and implemented a comprehensive inventory system."

        self.assertEqual(chunk_text(sentence, max_chars=10), [sentence])

    def test_non_string_text_is_rejected(self):
        with self.assertRaises(TypeError):
            chunk_text(None)

    def test_invalid_chunk_size_is_rejected(self):
        for size in (0, -1, 1.5, True):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    chunk_text("Resume text.", max_chars=size)

    def test_embeddings_are_float32_and_l2_normalized(self):
        model = unittest.mock.Mock()
        model.encode.return_value = np.array([[3.0, 4.0], [0.0, 2.0]])

        embeddings = generate_embeddings(["resume", "requirement"], model=model)

        np.testing.assert_allclose(
            embeddings,
            np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32),
        )
        self.assertEqual(embeddings.dtype, np.float32)
        self.assertTrue(embeddings.flags.c_contiguous)
        model.encode.assert_called_once_with(
            ["resume", "requirement"],
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def test_empty_embedding_input_does_not_load_model(self):
        with patch("utils.semantic_matcher.load_embedding_model") as load_model:
            embeddings = generate_embeddings([])

        self.assertEqual(embeddings.shape, (0, 0))
        self.assertEqual(embeddings.dtype, np.float32)
        load_model.assert_not_called()

    def test_embedding_model_is_loaded_lazily_on_cpu(self):
        fake_model = object()
        sentence_transformer = unittest.mock.Mock(return_value=fake_model)

        with patch.dict(
            "sys.modules",
            {
                "sentence_transformers": unittest.mock.Mock(
                    SentenceTransformer=sentence_transformer
                )
            },
        ):
            model = load_embedding_model()

        self.assertIs(model, fake_model)
        sentence_transformer.assert_called_once_with(
            DEFAULT_EMBEDDING_MODEL,
            device="cpu",
        )

    def test_invalid_embedding_text_is_rejected(self):
        with self.assertRaises(TypeError):
            generate_embeddings("not a list")
        with self.assertRaises(TypeError):
            generate_embeddings(["valid", 4])
        with self.assertRaises(ValueError):
            generate_embeddings(["  "])

    def test_invalid_embedding_output_is_rejected(self):
        model = unittest.mock.Mock()
        model.encode.return_value = np.array([[0.0, 0.0]])

        with self.assertRaisesRegex(ValueError, "zero-length"):
            generate_embeddings(["resume"], model=model)

    def test_faiss_index_search_returns_cosine_sorted_matches(self):
        resume_chunks = ["inventory app", "weather dashboard"]
        resume_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        query_embeddings = np.array([[0.8, 0.6]], dtype=np.float32)
        index = build_faiss_index(resume_embeddings)

        results = search_similar_resume_sections(
            index,
            resume_chunks,
            ["stock management software"],
            query_embeddings,
            top_k=2,
        )

        self.assertEqual(results[0]["requirement"], "stock management software")
        self.assertEqual(
            [match["text"] for match in results[0]["matches"]],
            ["inventory app", "weather dashboard"],
        )
        self.assertAlmostEqual(
            results[0]["matches"][0]["cosine_similarity"],
            0.8,
            places=6,
        )
        self.assertAlmostEqual(
            results[0]["matches"][0]["similarity_percent"],
            80.0,
            places=5,
        )

    def test_similarity_scores_stay_within_cosine_boundaries(self):
        index = build_faiss_index(
            np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
        )

        results = search_similar_resume_sections(
            index,
            ["aligned", "opposite"],
            ["same direction"],
            np.array([[1.0, 0.0]], dtype=np.float32),
            top_k=2,
        )

        self.assertEqual(
            [match["cosine_similarity"] for match in results[0]["matches"]],
            [1.0, -1.0],
        )
        self.assertEqual(
            [match["similarity_percent"] for match in results[0]["matches"]],
            [100.0, -100.0],
        )

    def test_empty_resume_returns_requirements_without_matches(self):
        results = search_similar_resume_sections(
            None,
            [],
            ["Build inventory software"],
            np.empty((1, 0), dtype=np.float32),
        )

        self.assertEqual(
            results,
            [{"requirement": "Build inventory software", "matches": []}],
        )

    def test_empty_requirements_return_no_search_results(self):
        self.assertEqual(
            search_similar_resume_sections(None, ["resume chunk"], [], None),
            [],
        )

    def test_invalid_faiss_index_input_is_rejected(self):
        for embeddings in (
            np.empty((0, 3), dtype=np.float32),
            np.array([[0.0, 0.0]], dtype=np.float32),
            np.array([[np.inf, 1.0]], dtype=np.float32),
        ):
            with self.subTest(embeddings=embeddings):
                with self.assertRaises(ValueError):
                    build_faiss_index(embeddings)

    def test_search_rejects_mismatched_embedding_counts(self):
        index = build_faiss_index(np.array([[1.0, 0.0]], dtype=np.float32))

        with self.assertRaisesRegex(ValueError, "number of embeddings"):
            search_similar_resume_sections(
                index,
                ["resume chunk"],
                ["requirement one", "requirement two"],
                np.array([[1.0, 0.0]], dtype=np.float32),
            )

    def test_invalid_top_k_is_rejected(self):
        with self.assertRaises(ValueError):
            search_similar_resume_sections(
                None,
                [],
                [],
                None,
                top_k=0,
            )

    def test_end_to_end_semantic_analysis_uses_one_model(self):
        model = unittest.mock.Mock()
        model.encode.side_effect = [
            np.array([[1.0, 0.0]], dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float32),
        ]

        result = analyze_semantic_match(
            "Developed an inventory application.",
            "Experience building inventory management software.",
            model=model,
        )

        self.assertEqual(result["overall_similarity_percent"], 100.0)
        self.assertEqual(
            result["requirements"][0]["matches"][0]["text"],
            "Developed an inventory application.",
        )
        self.assertEqual(model.encode.call_count, 2)

    def test_short_and_exact_limit_job_descriptions_are_embedded_unchanged(self):
        for job_description in ("Intern", "J" * MAX_INPUT_CHARS):
            with self.subTest(length=len(job_description)):
                model = unittest.mock.Mock()
                model.encode.side_effect = [
                    np.array([[1.0, 0.0]], dtype=np.float32),
                    np.array([[1.0, 0.0]], dtype=np.float32),
                ]

                analyze_semantic_match(
                    "Resume experience.",
                    job_description,
                    model=model,
                )

                self.assertEqual(
                    model.encode.call_args_list[1].args[0],
                    [job_description],
                )

    def test_job_description_over_limit_is_rejected_before_embedding(self):
        model = unittest.mock.Mock()
        model.encode.side_effect = [
            np.array([[1.0, 0.0]], dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float32),
        ]

        with self.assertRaises(ValueError):
            analyze_semantic_match(
                "Resume experience.",
                "J" * (MAX_INPUT_CHARS + 1),
                model=model,
            )

        model.encode.assert_not_called()

    def test_end_to_end_analysis_rejects_empty_resume_and_job_description(self):
        with self.assertRaisesRegex(ValueError, "resume text"):
            analyze_semantic_match("", "Job requirement.")
        for job_description in ("", " \t\r\n "):
            with self.subTest(job_description=repr(job_description)):
                with self.assertRaisesRegex(ValueError, "job description"):
                    analyze_semantic_match("Resume text.", job_description)


if __name__ == "__main__":
    unittest.main()

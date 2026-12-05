"""Text preparation helpers for semantic resume-to-job matching."""

import re

import numpy as np
import faiss

from utils.groq_analyzer import validate_job_description


DEFAULT_CHUNK_SIZE = 800
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_BULLET_PREFIX = re.compile(r"^(?:[•▪◦‣⁃*]\s+|[-–—]\s+|\d+[.)]\s+)")
_ABBREVIATION = re.compile(
    r"\b(?:e\.g|i\.e|mr|mrs|ms|dr|prof|sr|jr|vs|u\.s|u\.k)\.",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_PLACEHOLDER = "\ue000"


def clean_text(text):
    """Normalize whitespace while retaining paragraph and line boundaries."""
    if not isinstance(text, str):
        raise TypeError("Text to clean must be a string.")

    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "")

    lines = []
    for line in text.split("\n"):
        normalized_line = re.sub(r"\s+", " ", line).strip()
        if normalized_line:
            lines.append(normalized_line)
        elif lines and lines[-1] != "":
            lines.append("")

    while lines and lines[-1] == "":
        lines.pop()

    return "\n".join(lines)


def _split_sentences(text):
    """Split at likely sentence endings without treating common abbreviations as ends."""
    protected = _ABBREVIATION.sub(
        lambda match: match.group().replace(".", _PLACEHOLDER),
        text,
    )
    sentences = _SENTENCE_BOUNDARY.split(protected)
    return [
        sentence.replace(_PLACEHOLDER, ".").strip()
        for sentence in sentences
        if sentence.strip()
    ]


def _chunk_paragraph(paragraph, max_chars):
    """Group whole sentence units without splitting a sentence to meet the limit."""
    lines = paragraph.splitlines()
    units = []
    current_unit = []

    for line in lines:
        if _BULLET_PREFIX.match(line):
            if current_unit:
                units.append(" ".join(current_unit))
            current_unit = [line]
        elif current_unit:
            current_unit.append(line)
        else:
            current_unit = [line]

    if current_unit:
        units.append(" ".join(current_unit))

    chunks = []
    current_chunk = ""
    for unit in units:
        for sentence in _split_sentences(unit):
            candidate = f"{current_chunk} {sentence}".strip()
            if current_chunk and len(candidate) > max_chars:
                chunks.append(current_chunk)
                current_chunk = sentence
            else:
                current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_text(text, max_chars=DEFAULT_CHUNK_SIZE):
    """Clean text and group sentences into semantic chunks.

    The character limit guides grouping; a single long sentence is kept whole.
    """
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")

    cleaned_text = clean_text(text)
    if not cleaned_text:
        return []

    paragraphs = re.split(r"\n\s*\n", cleaned_text)
    chunks = []
    for paragraph in paragraphs:
        if paragraph.strip():
            chunks.extend(_chunk_paragraph(paragraph, max_chars))
    return chunks


def load_embedding_model(model_name=DEFAULT_EMBEDDING_MODEL):
    """Load a Sentence Transformer model on CPU when embeddings are needed."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name.strip(), device="cpu")


def generate_embeddings(texts, model=None, model_name=DEFAULT_EMBEDDING_MODEL):
    """Encode text into normalized float32 vectors using Sentence Transformers."""
    if not isinstance(texts, (list, tuple)):
        raise TypeError("Texts to embed must be provided as a list or tuple.")
    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Every text to embed must be a string.")
    if any(not text.strip() for text in texts):
        raise ValueError("Texts to embed cannot be empty.")
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    embedding_model = model if model is not None else load_embedding_model(model_name)
    encoded = embedding_model.encode(
        list(texts),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(encoded, dtype=np.float32)

    if (
        embeddings.ndim != 2
        or embeddings.shape[0] != len(texts)
        or embeddings.shape[1] == 0
    ):
        raise ValueError("The embedding model returned vectors with an invalid shape.")
    if not np.isfinite(embeddings).all():
        raise ValueError("The embedding model returned non-finite vector values.")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("The embedding model returned a zero-length vector.")

    return np.ascontiguousarray(embeddings / norms, dtype=np.float32)


def _normalize_vectors(vectors, expected_rows=None):
    """Validate a vector matrix and normalize its rows for cosine search."""
    try:
        normalized_vectors = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("Embeddings must be a numeric two-dimensional array.") from None

    if normalized_vectors.ndim != 2 or normalized_vectors.shape[1] == 0:
        raise ValueError("Embeddings must be a non-empty two-dimensional array.")
    if normalized_vectors.shape[0] == 0:
        raise ValueError("At least one embedding is required.")
    if expected_rows is not None and normalized_vectors.shape[0] != expected_rows:
        raise ValueError("The number of embeddings must match the supplied text.")
    if not np.isfinite(normalized_vectors).all():
        raise ValueError("Embeddings must contain only finite values.")

    norms = np.linalg.norm(normalized_vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embeddings cannot contain zero-length vectors.")

    return np.ascontiguousarray(normalized_vectors / norms, dtype=np.float32)


def build_faiss_index(embeddings):
    """Build an exact FAISS inner-product index from normalized vectors."""
    normalized_embeddings = _normalize_vectors(embeddings)
    index = faiss.IndexFlatIP(normalized_embeddings.shape[1])
    index.add(normalized_embeddings)
    return index


def search_similar_resume_sections(
    index,
    resume_chunks,
    requirements,
    requirement_embeddings,
    top_k=3,
):
    """Find the most similar resume chunks for each job requirement.

    Scores are cosine similarity because both indexed and query vectors are
    normalized before using FAISS inner-product search.
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not isinstance(resume_chunks, (list, tuple)) or not all(
        isinstance(chunk, str) for chunk in resume_chunks
    ):
        raise TypeError("Resume chunks must be a list or tuple of strings.")
    if not isinstance(requirements, (list, tuple)) or not all(
        isinstance(requirement, str) for requirement in requirements
    ):
        raise TypeError("Requirements must be a list or tuple of strings.")
    if any(not requirement.strip() for requirement in requirements):
        raise ValueError("Requirements cannot be empty.")
    if not requirements:
        return []
    if not resume_chunks:
        return [
            {"requirement": requirement, "matches": []}
            for requirement in requirements
        ]
    if index is None:
        raise ValueError("A FAISS index is required when resume chunks are provided.")
    if index.ntotal != len(resume_chunks):
        raise ValueError("The FAISS index must contain one vector per resume chunk.")

    normalized_queries = _normalize_vectors(
        requirement_embeddings,
        expected_rows=len(requirements),
    )
    if normalized_queries.shape[1] != index.d:
        raise ValueError("Query and resume embeddings must have the same dimensions.")

    scores, indices = index.search(
        normalized_queries,
        min(top_k, len(resume_chunks)),
    )
    results = []
    for requirement, requirement_scores, requirement_indices in zip(
        requirements,
        scores,
        indices,
    ):
        matches = []
        for score, chunk_index in zip(requirement_scores, requirement_indices):
            if chunk_index < 0:
                continue
            cosine_similarity = min(1.0, max(-1.0, float(score)))
            matches.append(
                {
                    "text": resume_chunks[int(chunk_index)],
                    "cosine_similarity": cosine_similarity,
                    "similarity_percent": cosine_similarity * 100,
                }
            )
        results.append({"requirement": requirement, "matches": matches})
    return results


def analyze_semantic_match(resume_text, job_description, model=None, top_k=3):
    """Compare job-description chunks with resume chunks using cosine similarity."""
    if not isinstance(resume_text, str):
        raise TypeError("Resume text must be a string.")
    if not isinstance(job_description, str):
        raise TypeError("Job description must be a string.")

    validate_job_description(job_description)
    resume_chunks = chunk_text(resume_text)
    requirements = chunk_text(job_description)
    if not resume_chunks:
        raise ValueError("No readable resume text is available for semantic matching.")
    if not requirements:
        raise ValueError("The job description has no text to compare.")

    embedding_model = model if model is not None else load_embedding_model()
    resume_embeddings = generate_embeddings(resume_chunks, model=embedding_model)
    requirement_embeddings = generate_embeddings(
        requirements,
        model=embedding_model,
    )
    index = build_faiss_index(resume_embeddings)
    requirement_results = search_similar_resume_sections(
        index,
        resume_chunks,
        requirements,
        requirement_embeddings,
        top_k=top_k,
    )

    best_scores = [
        requirement["matches"][0]["cosine_similarity"]
        for requirement in requirement_results
        if requirement["matches"]
    ]
    overall_similarity = float(np.mean(best_scores))
    return {
        "overall_cosine_similarity": overall_similarity,
        "overall_similarity_percent": overall_similarity * 100,
        "requirements": requirement_results,
    }

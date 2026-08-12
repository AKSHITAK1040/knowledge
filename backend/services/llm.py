"""OpenAI-compatible LLM abstraction with deterministic mock mode."""

from __future__ import annotations

import re
import json
import logging
from typing import Iterable

from backend.config import Settings
from backend.schemas import AssessmentQuestion, Citation, QuestionType, RetrievedChunk


logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_error: str | None = None

    @property
    def is_mock(self) -> bool:
        return self.settings.use_mock_llm or not self.settings.openai_api_key

    def status(self) -> dict[str, str | bool | None]:
        return {
            "mode": "mock" if self.is_mock else "openai_compatible",
            "model": self.settings.openai_model,
            "base_url": self.settings.openai_base_url or "default",
            "configured": bool(self.settings.openai_api_key) or self.is_mock,
            "last_error": self._last_error,
        }

    def generate_answer(
        self, query: str, retrieved_chunks: list[RetrievedChunk]
    ) -> tuple[str, list[Citation], list[str]]:
        if not retrieved_chunks:
            return (
                "I do not have enough retrieved document context to answer that.",
                [],
                [],
            )
        if self.is_mock:
            return self._mock_answer(query, retrieved_chunks)
        return self._openai_answer(query, retrieved_chunks)

    def generate_assessment(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        question_count: int,
        question_type: QuestionType,
    ) -> list[AssessmentQuestion]:
        if not retrieved_chunks:
            return []
        if not self.is_mock:
            return self._openai_assessment(
                query=query,
                retrieved_chunks=retrieved_chunks,
                question_count=question_count,
                question_type=question_type,
            )
        return self._mock_assessment(
            query=query,
            retrieved_chunks=retrieved_chunks,
            question_count=question_count,
            question_type=question_type,
        )

    def _openai_answer(
        self, query: str, retrieved_chunks: list[RetrievedChunk]
    ) -> tuple[str, list[Citation], list[str]]:
        try:
            client = self._openai_client()
            context = self._format_context(retrieved_chunks)
            response = client.chat.completions.create(
                model=self.settings.openai_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer only from the supplied context. "
                            "If the context is insufficient, say so clearly. "
                            "Use inline citations like [Document: name, Page N]."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {query}\n\nContext:\n{context}",
                    },
                ],
                temperature=0.1,
            )
            answer = response.choices[0].message.content or ""
            cited_chunks = retrieved_chunks[: min(3, len(retrieved_chunks))]
            citations = [self._citation_from_chunk(chunk) for chunk in cited_chunks]
            self._last_error = None
            return answer, citations, [chunk.chunk_id for chunk in cited_chunks]
        except Exception as exc:  # pragma: no cover - depends on external API
            self._last_error = self._format_exception(exc)
            logger.warning("OpenAI answer failed; using mock fallback: %s", self._last_error)
            return self._mock_answer(query, retrieved_chunks)

    def _openai_assessment(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        question_count: int,
        question_type: QuestionType,
    ) -> list[AssessmentQuestion]:
        try:
            client = self._openai_client()
            context = self._format_context(retrieved_chunks)
            response = client.chat.completions.create(
                model=self.settings.openai_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Create assessment questions only from the supplied context. "
                            "Return valid JSON with a top-level 'questions' array. "
                            "Each item must include question, options, correct_answer, "
                            "explanation, and source_chunk_id. Use only chunk IDs that "
                            "appear in the context."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Request: {query}\n"
                            f"Question count: {question_count}\n"
                            f"Question type: {question_type}\n\n"
                            f"Context:\n{context}"
                        ),
                    },
                ],
                temperature=0.2,
            )
            content = response.choices[0].message.content or ""
            assessment = self._assessment_from_json(
                content=content,
                retrieved_chunks=retrieved_chunks,
                question_count=question_count,
                question_type=question_type,
            )
            self._last_error = None
            return assessment
        except Exception as exc:  # pragma: no cover - depends on external API
            self._last_error = self._format_exception(exc)
            logger.warning(
                "OpenAI assessment failed; using mock fallback: %s", self._last_error
            )
            return self._mock_assessment(
                query=query,
                retrieved_chunks=retrieved_chunks,
                question_count=question_count,
                question_type=question_type,
            )

    def _mock_answer(
        self, query: str, retrieved_chunks: list[RetrievedChunk]
    ) -> tuple[str, list[Citation], list[str]]:
        query_terms = self._keywords(query)
        selected = self._select_answer_sentences(query_terms, retrieved_chunks)
        source_chunks = [chunk for _, chunk, _ in selected] or retrieved_chunks[:1]
        context_terms = self._keywords(" ".join(chunk.text for chunk in source_chunks))
        if query_terms and not query_terms.intersection(context_terms):
            return (
                "The retrieved context is insufficient to answer that without guessing.",
                [],
                [],
            )

        parts: list[str] = []
        citations: list[Citation] = []
        supporting_ids: list[str] = []
        for sentence, chunk, _score in selected:
            citation = self._citation_from_chunk(chunk)
            parts.append(
                f"{sentence} [Document: {chunk.document_name}, Page {chunk.page_number}]"
            )
            if chunk.chunk_id not in supporting_ids:
                citations.append(citation)
                supporting_ids.append(chunk.chunk_id)

        if not parts:
            chunk = retrieved_chunks[0]
            sentence = self._best_sentence(chunk.text, query_terms)
            citation = self._citation_from_chunk(chunk)
            parts.append(
                f"{sentence} [Document: {chunk.document_name}, Page {chunk.page_number}]"
            )
            citations.append(citation)
            supporting_ids.append(chunk.chunk_id)

        answer = " ".join(parts)
        return answer, citations, supporting_ids

    def _mock_assessment(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        question_count: int,
        question_type: QuestionType,
    ) -> list[AssessmentQuestion]:
        del query
        questions: list[AssessmentQuestion] = []
        usable_chunks = retrieved_chunks or []
        for index in range(question_count):
            chunk = usable_chunks[index % len(usable_chunks)]
            sentence = self._best_sentence(chunk.text, set())
            citation = self._citation_from_chunk(chunk)
            if question_type == "short_answer":
                questions.append(
                    AssessmentQuestion(
                        question=(
                            f"According to {chunk.document_name}, page {chunk.page_number}, "
                            "what key point is stated?"
                        ),
                        correct_answer=sentence,
                        explanation="The answer is taken directly from the cited source chunk.",
                        source_citation=citation,
                    )
                )
            elif question_type == "true_false":
                questions.append(
                    AssessmentQuestion(
                        question=(
                            f"True or false: {sentence}"
                        ),
                        options=["True", "False"],
                        correct_answer="True",
                        explanation="The statement appears in the cited source chunk.",
                        source_citation=citation,
                    )
                )
            else:
                distractors = [
                    "The document says this topic is not covered.",
                    "The document requires no process or control.",
                    "The document only discusses unrelated background information.",
                ]
                questions.append(
                    AssessmentQuestion(
                        question=(
                            f"Which statement is supported by {chunk.document_name}, "
                            f"page {chunk.page_number}?"
                        ),
                        options=[sentence, *distractors],
                        correct_answer=sentence,
                        explanation="The correct option is quoted from the retrieved source chunk.",
                        source_citation=citation,
                    )
                )
        return questions

    @classmethod
    def _assessment_from_json(
        cls,
        content: str,
        retrieved_chunks: list[RetrievedChunk],
        question_count: int,
        question_type: QuestionType,
    ) -> list[AssessmentQuestion]:
        payload = cls._load_json_object(content)
        raw_questions = payload.get("questions", [])
        if not isinstance(raw_questions, list):
            raise ValueError("Assessment response did not include a questions array.")

        chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
        questions: list[AssessmentQuestion] = []
        for index, item in enumerate(raw_questions[:question_count]):
            if not isinstance(item, dict):
                continue
            fallback_chunk = retrieved_chunks[index % len(retrieved_chunks)]
            source_chunk_id = str(item.get("source_chunk_id") or fallback_chunk.chunk_id)
            source_chunk = chunks_by_id.get(source_chunk_id, fallback_chunk)
            options = item.get("options", [])
            if not isinstance(options, list):
                options = []
            options = [str(option) for option in options if str(option).strip()]
            correct_answer = str(item.get("correct_answer") or "").strip()
            if question_type == "short_answer":
                options = []
            elif question_type == "true_false":
                options = ["True", "False"]
                if correct_answer not in {"True", "False"}:
                    correct_answer = "True"
            elif correct_answer and correct_answer not in options:
                options = [correct_answer, *options]

            question = str(item.get("question") or "").strip()
            explanation = str(item.get("explanation") or "").strip()
            if not question or not correct_answer:
                continue

            questions.append(
                AssessmentQuestion(
                    question=question,
                    options=options,
                    correct_answer=correct_answer,
                    explanation=explanation
                    or "The answer is supported by the cited source chunk.",
                    source_citation=cls._citation_from_chunk(source_chunk),
                )
            )

        if not questions:
            raise ValueError("Assessment response did not contain usable questions.")
        return questions

    @staticmethod
    def _load_json_object(content: str) -> dict:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not match:
                raise
            payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise ValueError("Assessment response JSON must be an object.")
        return payload

    @staticmethod
    def _format_exception(exc: Exception) -> str:
        message = f"{type(exc).__name__}: {exc}"
        cause = getattr(exc, "__cause__", None)
        if cause is not None:
            message = f"{message}; cause={type(cause).__name__}: {cause}"
        return message

    def _openai_client(self):
        from openai import OpenAI

        return OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url or "https://api.openai.com/v1",
        )

    @staticmethod
    def _format_context(chunks: Iterable[RetrievedChunk]) -> str:
        blocks = []
        for chunk in chunks:
            blocks.append(
                f"[Document: {chunk.document_name}, Page {chunk.page_number}, "
                f"Chunk: {chunk.chunk_id}, Score: {chunk.similarity_score:.2f}]\n"
                f"{chunk.text}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _citation_from_chunk(chunk: RetrievedChunk) -> Citation:
        preview = chunk.text[:220].strip()
        return Citation(
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            chunk_id=chunk.chunk_id,
            text_preview=preview,
        )

    @staticmethod
    def _best_sentence(text: str, query_terms: set[str]) -> str:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        if not sentences:
            return text[:260].strip()
        if not query_terms:
            return sentences[0][:320]
        scored = []
        for sentence in sentences:
            terms = LLMService._keywords(sentence)
            scored.append((len(terms.intersection(query_terms)), sentence))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1][:320]

    @staticmethod
    def _select_answer_sentences(
        query_terms: set[str], retrieved_chunks: list[RetrievedChunk]
    ) -> list[tuple[str, RetrievedChunk, float]]:
        candidates: list[tuple[str, RetrievedChunk, float]] = []
        for chunk in retrieved_chunks:
            sentences = [
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+", chunk.text)
                if part.strip()
            ]
            for sentence in sentences:
                terms = LLMService._keywords(sentence)
                overlap = len(terms.intersection(query_terms)) if query_terms else 1
                if query_terms and overlap == 0:
                    continue
                score = (2.0 * overlap) + chunk.similarity_score
                candidates.append((sentence[:320], chunk, score))

        candidates.sort(key=lambda item: item[2], reverse=True)
        selected: list[tuple[str, RetrievedChunk, float]] = []
        seen_sentences: set[str] = set()
        for sentence, chunk, score in candidates:
            normalized = re.sub(r"\W+", " ", sentence.lower()).strip()
            if normalized in seen_sentences:
                continue
            selected.append((sentence, chunk, score))
            seen_sentences.add(normalized)
            if len(selected) >= 2:
                break
        return selected

    @staticmethod
    def _keywords(text: str) -> set[str]:
        stopwords = {
            "about",
            "after",
            "also",
            "and",
            "are",
            "document",
            "for",
            "from",
            "has",
            "have",
            "how",
            "into",
            "policy",
            "say",
            "says",
            "the",
            "this",
            "that",
            "uploaded",
            "what",
            "when",
            "where",
            "which",
            "with",
        }
        terms = set()
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower()):
            if token in stopwords:
                continue
            for suffix in ("ing", "ed", "s"):
                if len(token) > len(suffix) + 3 and token.endswith(suffix):
                    token = token[: -len(suffix)]
                    break
            terms.add(token)
        return terms

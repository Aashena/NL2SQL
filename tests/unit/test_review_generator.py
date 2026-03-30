"""
Unit tests for src/generation/review_generator.py

Tests Generator E (Review Generator) with mocked LLM and execution calls.
No live API calls are made.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from src.llm.base import LLMResponse
from src.data.database import ExecutionResult
from src.generation.base_generator import SQLCandidate
from src.generation.review_generator import (
    ReviewGenerator,
    _normalize_value,
    _cluster_key,
    _generator_rank,
)
from src.schema_linking.schema_linker import LinkedSchemas


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def schemas():
    """Minimal LinkedSchemas for review generator tests."""
    return LinkedSchemas(
        s1_fields=[("students", "id"), ("students", "gpa")],
        s2_fields=[
            ("students", "id"), ("students", "gpa"),
            ("schools", "id"), ("schools", "name"),
        ],
        s1_ddl="CREATE TABLE students (id INTEGER PRIMARY KEY, gpa REAL);",
        s2_ddl=(
            "CREATE TABLE students (id INTEGER PRIMARY KEY, gpa REAL);\n"
            "CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT);"
        ),
        s1_markdown="## Table: students\n| Column | Type |\n|--------|------|\n| id | INTEGER |",
        s2_markdown="## Table: students\n| Column | Type |\n|--------|------|\n| id | INTEGER |",
        selection_reasoning="test",
    )


@pytest.fixture
def generator():
    return ReviewGenerator()


def _make_candidate(
    sql: str = "SELECT id FROM students",
    generator_id: str = "reasoning_A1",
    error_flag: bool = False,
) -> SQLCandidate:
    return SQLCandidate(
        sql=sql,
        generator_id=generator_id,
        schema_used="s1",
        schema_format="ddl",
        error_flag=error_flag,
    )


def _make_exec_result(
    rows: list | None = None,
    success: bool = True,
    error: str | None = None,
    column_names: list[str] | None = None,
) -> ExecutionResult:
    if rows is None:
        rows = [(1,), (2,)]
    if column_names is None:
        column_names = []
    return ExecutionResult(
        success=success,
        rows=rows,
        error=error,
        execution_time=0.01,
        is_empty=len(rows) == 0 if success else False,
        column_names=column_names,
    )


def _make_review_response(
    is_correct: bool = True,
    correct_sql: str = "",
    analysis: str = "The query is correct.",
) -> LLMResponse:
    return LLMResponse(
        tool_inputs=[{
            "analysis": analysis,
            "is_correct": is_correct,
            "correct_sql": correct_sql,
        }],
        text=None,
        thinking=None,
        input_tokens=200,
        output_tokens=100,
    )


def _make_mock_client(response: LLMResponse) -> AsyncMock:
    mock_client = AsyncMock()
    mock_client.generate = AsyncMock(return_value=response)
    return mock_client


# ---------------------------------------------------------------------------
# Clustering helper tests
# ---------------------------------------------------------------------------

class TestNormalizeValue:
    def test_none(self):
        assert _normalize_value(None) == "NULL"

    def test_float(self):
        assert _normalize_value(3.14) == "3.140000"

    def test_int(self):
        assert _normalize_value(42) == "42"

    def test_str(self):
        assert _normalize_value("hello") == "hello"


class TestClusterKey:
    def test_same_rows_different_order(self):
        rows_a = [(1, "a"), (2, "b")]
        rows_b = [(2, "b"), (1, "a")]
        assert _cluster_key(rows_a) == _cluster_key(rows_b)

    def test_different_rows(self):
        rows_a = [(1, "a")]
        rows_b = [(2, "b")]
        assert _cluster_key(rows_a) != _cluster_key(rows_b)

    def test_empty_rows(self):
        assert _cluster_key([]) == _cluster_key([])


class TestGeneratorRank:
    def test_reasoning(self):
        assert _generator_rank("reasoning_A1") == 0

    def test_review(self):
        assert _generator_rank("review_E1") == 1

    def test_icl(self):
        assert _generator_rank("icl_C1") == 2

    def test_standard(self):
        assert _generator_rank("standard_B1_s1") == 3


# ---------------------------------------------------------------------------
# ReviewGenerator tests
# ---------------------------------------------------------------------------

class TestReviewGeneratorEmpty:
    """Edge cases: empty or all-error candidate lists."""

    @pytest.mark.asyncio
    async def test_empty_candidates(self, generator, schemas):
        result = await generator.generate(
            candidates=[],
            question="What is the average GPA?",
            evidence="",
            schemas=schemas,
            db_path="/fake/db.sqlite",
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_all_error_candidates(self, generator, schemas):
        candidates = [
            _make_candidate(sql="BAD SQL", generator_id="reasoning_A1", error_flag=True),
            _make_candidate(sql="", generator_id="standard_B1_s1", error_flag=True),
        ]
        result = await generator.generate(
            candidates=candidates,
            question="What is the average GPA?",
            evidence="",
            schemas=schemas,
            db_path="/fake/db.sqlite",
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_all_empty_sql(self, generator, schemas):
        candidates = [
            _make_candidate(sql="", generator_id="reasoning_A1", error_flag=False),
            _make_candidate(sql="   ", generator_id="standard_B1_s1", error_flag=False),
        ]
        result = await generator.generate(
            candidates=candidates,
            question="What is the average GPA?",
            evidence="",
            schemas=schemas,
            db_path="/fake/db.sqlite",
        )
        assert result == []


class TestReviewGeneratorSingleCluster:
    """All candidates agree — produces 1 review candidate."""

    @pytest.mark.asyncio
    async def test_single_cluster_correct(self, generator, schemas):
        """LLM says the candidate is correct → output = original SQL."""
        candidates = [
            _make_candidate("SELECT AVG(gpa) FROM students", "reasoning_A1"),
            _make_candidate("SELECT AVG(gpa) FROM students", "standard_B1_s1"),
        ]
        exec_result = _make_exec_result(rows=[(3.5,)])
        review_resp = _make_review_response(is_correct=True)
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=candidates,
                question="What is the average GPA?",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert len(result) == 1
        assert result[0].generator_id == "review_E1"
        assert result[0].sql == "SELECT AVG(gpa) FROM students"
        assert result[0].schema_used == "s2"
        assert result[0].schema_format == "ddl"
        assert result[0].error_flag is False

    @pytest.mark.asyncio
    async def test_single_cluster_incorrect(self, generator, schemas):
        """LLM says incorrect and provides corrected SQL."""
        candidates = [
            _make_candidate("SELECT gpa FROM students", "reasoning_A1"),
        ]
        exec_result = _make_exec_result(rows=[(3.5,), (3.8,)])
        corrected = "SELECT AVG(gpa) FROM students"
        review_resp = _make_review_response(
            is_correct=False,
            correct_sql=corrected,
            analysis="Missing AVG aggregation.",
        )
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=candidates,
                question="What is the average GPA?",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert len(result) == 1
        assert result[0].sql == corrected
        assert result[0].generator_id == "review_E1"
        assert result[0].reasoning_trace == "Missing AVG aggregation."


class TestReviewGeneratorMultipleClusters:
    """Candidates split into multiple clusters."""

    @pytest.mark.asyncio
    async def test_two_clusters_two_candidates(self, generator, schemas):
        """Two different results → 2 clusters → 2 review candidates."""
        cand_a = _make_candidate("SELECT id FROM students WHERE gpa > 3.5", "reasoning_A1")
        cand_b = _make_candidate("SELECT id FROM students WHERE gpa > 3.0", "standard_B1_s1")

        exec_a = _make_exec_result(rows=[(1,)])
        exec_b = _make_exec_result(rows=[(1,), (2,)])

        # Return different exec results per candidate SQL
        def fake_execute(db_path, sql, **kwargs):
            if "3.5" in sql:
                return exec_a
            return exec_b

        call_count = 0
        review_correct = _make_review_response(is_correct=True)
        review_incorrect = _make_review_response(
            is_correct=False,
            correct_sql="SELECT id FROM students WHERE gpa >= 3.5",
        )

        async def mock_generate(**kwargs):
            nonlocal call_count
            call_count += 1
            # First call is for cluster with cand_a (shorter SQL when sorted),
            # second is for cluster with cand_b
            if call_count == 1:
                return review_correct
            return review_incorrect

        mock_client = AsyncMock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)

        with (
            patch("src.generation.review_generator.execute_sql", side_effect=fake_execute),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=[cand_a, cand_b],
                question="Which students have high GPA?",
                evidence="high GPA means > 3.5",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert len(result) == 2
        ids = {c.generator_id for c in result}
        assert "review_E1" in ids
        assert "review_E2" in ids
        assert call_count == 2


class TestReviewGeneratorPicksSimplest:
    """Verifies simplest (shortest SQL) candidate is picked per cluster."""

    @pytest.mark.asyncio
    async def test_picks_shortest_sql(self, generator, schemas):
        short_sql = "SELECT id FROM students"
        long_sql = "SELECT DISTINCT id FROM students WHERE gpa IS NOT NULL"
        cand_short = _make_candidate(short_sql, "standard_B1_s1")
        cand_long = _make_candidate(long_sql, "reasoning_A1")

        # Both produce the same result → same cluster
        exec_result = _make_exec_result(rows=[(1,), (2,)])
        review_resp = _make_review_response(is_correct=True)
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=[cand_long, cand_short],
                question="List student IDs",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert len(result) == 1
        # The review should use the shorter SQL as the representative
        assert result[0].sql == short_sql

        # Verify the user message sent to LLM contains the short SQL
        call_kwargs = mock_client.generate.call_args
        user_msg = call_kwargs.kwargs["messages"][0]["content"]
        assert short_sql in user_msg


class TestReviewGeneratorErrorHandling:
    """LLM failures and invalid corrected SQL."""

    @pytest.mark.asyncio
    async def test_llm_error_skips_cluster(self, generator, schemas):
        """When LLM call fails, that cluster is skipped gracefully."""
        from src.llm import LLMError

        candidates = [_make_candidate("SELECT id FROM students", "reasoning_A1")]
        exec_result = _make_exec_result(rows=[(1,)])

        mock_client = AsyncMock()
        mock_client.generate = AsyncMock(side_effect=LLMError("API error"))

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert result == []

    @pytest.mark.asyncio
    async def test_invalid_corrected_sql_keeps_original(self, generator, schemas):
        """If LLM says incorrect but provides invalid SQL, keep original."""
        candidates = [_make_candidate("SELECT id FROM students", "reasoning_A1")]
        exec_result = _make_exec_result(rows=[(1,)])
        review_resp = _make_review_response(
            is_correct=False,
            correct_sql="NOT VALID SQL AT ALL",  # no SELECT/FROM
            analysis="Query is wrong.",
        )
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert len(result) == 1
        assert result[0].sql == "SELECT id FROM students"

    @pytest.mark.asyncio
    async def test_empty_tool_inputs_skips(self, generator, schemas):
        """If response has no tool_inputs, skip that cluster."""
        candidates = [_make_candidate("SELECT id FROM students", "reasoning_A1")]
        exec_result = _make_exec_result(rows=[(1,)])
        empty_resp = LLMResponse(
            tool_inputs=[],
            text="some text",
            thinking=None,
            input_tokens=100,
            output_tokens=50,
        )
        mock_client = _make_mock_client(empty_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        assert result == []


class TestReviewGeneratorFailedExecution:
    """Candidates that fail execution get unique clusters."""

    @pytest.mark.asyncio
    async def test_failed_candidates_separate_clusters(self, generator, schemas):
        """Failed candidates each get their own cluster."""
        cand_a = _make_candidate("SELECT bad FROM nowhere", "reasoning_A1")
        cand_b = _make_candidate("SELECT also_bad FROM nowhere2", "standard_B1_s1")

        exec_fail = _make_exec_result(rows=[], success=False, error="no such table")

        review_resp = _make_review_response(
            is_correct=False,
            correct_sql="SELECT id FROM students",
        )
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_fail),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            result = await generator.generate(
                candidates=[cand_a, cand_b],
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        # Each failed candidate → unique cluster → 2 review candidates
        assert len(result) == 2


class TestReviewGeneratorExecutionPreview:
    """Verify that execution result preview is included in the LLM prompt."""

    @pytest.mark.asyncio
    async def test_success_preview_in_prompt(self, generator, schemas):
        """Successful execution result rows should appear in the user message."""
        candidates = [_make_candidate("SELECT id, gpa FROM students", "reasoning_A1")]
        exec_result = _make_exec_result(
            rows=[(1, 3.5), (2, 3.8)],
            column_names=["id", "gpa"],
        )
        review_resp = _make_review_response(is_correct=True)
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        user_msg = mock_client.generate.call_args.kwargs["messages"][0]["content"]
        assert "## Execution Result Preview" in user_msg
        assert "2 row(s)" in user_msg
        assert "| id | gpa |" in user_msg
        assert "3.5" in user_msg

    @pytest.mark.asyncio
    async def test_failed_execution_preview_in_prompt(self, generator, schemas):
        """Failed execution should show the error in the prompt."""
        candidates = [_make_candidate("SELECT bad FROM nowhere", "reasoning_A1")]
        exec_result = _make_exec_result(
            rows=[], success=False, error="no such table: nowhere"
        )
        review_resp = _make_review_response(
            is_correct=False,
            correct_sql="SELECT id FROM students",
        )
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        user_msg = mock_client.generate.call_args.kwargs["messages"][0]["content"]
        assert "failed with error" in user_msg
        assert "no such table" in user_msg

    @pytest.mark.asyncio
    async def test_empty_result_preview_in_prompt(self, generator, schemas):
        """Empty result set should be indicated in the prompt."""
        candidates = [_make_candidate("SELECT id FROM students WHERE id = 9999", "reasoning_A1")]
        exec_result = _make_exec_result(rows=[], success=True)
        review_resp = _make_review_response(is_correct=True)
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        user_msg = mock_client.generate.call_args.kwargs["messages"][0]["content"]
        assert "0 rows" in user_msg


class TestReviewGeneratorResponseSchema:
    """Verify the LLM is called with response_schema and tools=[]."""

    @pytest.mark.asyncio
    async def test_uses_response_schema(self, generator, schemas):
        candidates = [_make_candidate("SELECT id FROM students", "reasoning_A1")]
        exec_result = _make_exec_result(rows=[(1,)])
        review_resp = _make_review_response(is_correct=True)
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        call_kwargs = mock_client.generate.call_args.kwargs
        assert call_kwargs["tools"] == []
        assert call_kwargs["response_schema"] is not None
        assert "is_correct" in call_kwargs["response_schema"]["properties"]

    @pytest.mark.asyncio
    async def test_uses_s2_ddl_in_system(self, generator, schemas):
        candidates = [_make_candidate("SELECT id FROM students", "reasoning_A1")]
        exec_result = _make_exec_result(rows=[(1,)])
        review_resp = _make_review_response(is_correct=True)
        mock_client = _make_mock_client(review_resp)

        with (
            patch("src.generation.review_generator.execute_sql", return_value=exec_result),
            patch("src.generation.review_generator.get_client", return_value=mock_client),
        ):
            await generator.generate(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=schemas,
                db_path="/fake/db.sqlite",
            )

        call_kwargs = mock_client.generate.call_args.kwargs
        system_blocks = call_kwargs["system"]
        # Second system block should be the S2 DDL schema
        assert len(system_blocks) == 2
        assert schemas.s2_ddl in system_blocks[1].text
        assert system_blocks[1].cache is True

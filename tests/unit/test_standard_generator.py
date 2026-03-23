"""
Unit tests for src/generation/standard_generator.py

Tests the Op 7B Standard SQL Generator (B1) with mocked LLM calls.
No live API calls are made.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, patch

from src.llm.base import LLMResponse
from src.indexing.lsh_index import CellMatch
from src.grounding.context_grounder import GroundingContext
from src.schema_linking.schema_linker import LinkedSchemas
from src.generation.base_generator import SQLCandidate
from src.generation.standard_generator import StandardGenerator
from src.config.settings import settings


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def schemas():
    """Minimal LinkedSchemas with Markdown tables for testing."""
    s1_md = (
        "## Table: students\n"
        "| Column | Type | Description |\n"
        "|--------|------|-------------|\n"
        "| id | INTEGER (PK) | student id |\n"
        "| gpa | REAL | grade point average |"
    )
    s2_md = (
        "## Table: students\n"
        "| Column | Type | Description |\n"
        "|--------|------|-------------|\n"
        "| id | INTEGER (PK) | student id |\n"
        "| gpa | REAL | grade point average |\n\n"
        "## Table: schools\n"
        "| Column | Type | Description |\n"
        "|--------|------|-------------|\n"
        "| id | INTEGER (PK) | school id |\n"
        "| name | TEXT | school name |"
    )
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
        s1_markdown=s1_md,
        s2_markdown=s2_md,
        selection_reasoning="Selected gpa for student query",
    )


@pytest.fixture
def grounding():
    """GroundingContext with one matched cell and no few-shot examples."""
    return GroundingContext(
        matched_cells=[
            CellMatch(
                table="schools",
                column="name",
                matched_value="Alameda",
                similarity_score=0.95,
                exact_match=True,
            )
        ],
        schema_hints=[("schools", "name")],
        few_shot_examples=[],
    )


def make_mock_response(
    sql_text: str = "SELECT * FROM students WHERE gpa > 3.5",
) -> LLMResponse:
    """Build a mock LLMResponse with plain SQL text."""
    return LLMResponse(
        tool_inputs=[],
        text=sql_text,
        thinking=None,
        input_tokens=100,
        output_tokens=50,
    )


def make_mock_client(response: LLMResponse | None = None) -> AsyncMock:
    """Create a mock LLM client returning the given response for every call."""
    if response is None:
        response = make_mock_response()
    mock_client = AsyncMock()
    mock_client.generate = AsyncMock(return_value=response)
    return mock_client


# ---------------------------------------------------------------------------
# Test 1: Returns exactly 2 candidates
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_generates_2_candidates_total(schemas, grounding):
    """Returns exactly 2 SQLCandidate objects total (B1_s1 and B1_s2)."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert len(candidates) == 2, f"Expected 2 candidates, got {len(candidates)}"
    for c in candidates:
        assert isinstance(c, SQLCandidate)


# ---------------------------------------------------------------------------
# Test 2: B1 uses fast model
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_b1_uses_fast_model(schemas, grounding):
    """B1 candidates are generated using settings.model_fast."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    call_args_list = mock_client.generate.call_args_list
    assert len(call_args_list) == 2

    fast_model_calls = [
        ca for ca in call_args_list
        if ca.kwargs.get("model") == settings.model_fast_list
    ]
    assert len(fast_model_calls) == 2, (
        f"Expected 2 calls with model_fast_list={settings.model_fast_list!r}, "
        f"got {len(fast_model_calls)}"
    )


# ---------------------------------------------------------------------------
# Test 3: Generator IDs labeled correctly
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_generator_ids_labeled(schemas, grounding):
    """Candidates have the correct generator_id labels."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    ids = {c.generator_id for c in candidates}
    expected_ids = {"standard_B1_s1", "standard_B1_s2"}
    assert ids == expected_ids, f"Expected IDs {expected_ids}, got {ids}"


# ---------------------------------------------------------------------------
# Test 4: Markdown schema in system prompt
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_markdown_schema_in_system_prompt(schemas, grounding):
    """System prompt passed to generate() contains Markdown table syntax (pipe char)."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    call_args_list = mock_client.generate.call_args_list
    for i, ca in enumerate(call_args_list):
        system_blocks = ca.kwargs.get("system", [])
        system_text = " ".join(block.text for block in system_blocks)
        assert "|" in system_text, (
            f"Call {i}: system prompt does not contain '|' (Markdown table syntax). "
            f"System text: {system_text[:200]!r}"
        )


# ---------------------------------------------------------------------------
# Test 5: Schema scope varies — S1 and S2
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_schema_scope_varies(schemas, grounding):
    """One S1 and one S2 candidate."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    s1_candidates = [c for c in candidates if c.schema_used == "s1"]
    s2_candidates = [c for c in candidates if c.schema_used == "s2"]
    assert len(s1_candidates) == 1, f"Expected 1 S1 candidate, got {len(s1_candidates)}"
    assert len(s2_candidates) == 1, f"Expected 1 S2 candidate, got {len(s2_candidates)}"


# ---------------------------------------------------------------------------
# Test 6: No extended thinking
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_no_extended_thinking(schemas, grounding):
    """The 'thinking' kwarg passed to generate() is None (no extended thinking)."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    for i, ca in enumerate(mock_client.generate.call_args_list):
        thinking_arg = ca.kwargs.get("thinking")
        assert thinking_arg is None, (
            f"Call {i}: expected thinking=None, got {thinking_arg!r}"
        )


# ---------------------------------------------------------------------------
# Test 7: SQL clean extracted (no markdown code fences)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sql_clean_extracted(schemas, grounding):
    """Returned candidates' sql field has no markdown code fences."""
    fenced_sql = "```sql\nSELECT * FROM students WHERE gpa > 3.5\n```"
    mock_response = make_mock_response(sql_text=fenced_sql)
    mock_client = make_mock_client(mock_response)

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    for c in candidates:
        assert "```" not in c.sql, (
            f"Candidate {c.generator_id}: SQL still contains code fences: {c.sql!r}"
        )
        assert c.sql == "SELECT * FROM students WHERE gpa > 3.5", (
            f"Expected clean SQL, got: {c.sql!r}"
        )


# ---------------------------------------------------------------------------
# Test 8: S1==S2 — alternative prompt used for s2 variant
# ---------------------------------------------------------------------------

@pytest.fixture
def schemas_s1_eq_s2():
    """LinkedSchemas where S1 and S2 cover the same fields (no recall expansion)."""
    md = (
        "## Table: students\n"
        "| Column | Type | Description |\n"
        "|--------|------|-------------|\n"
        "| id | INTEGER (PK) | student id |\n"
        "| gpa | REAL | grade point average |"
    )
    fields = [("students", "id"), ("students", "gpa")]
    return LinkedSchemas(
        s1_fields=fields,
        s2_fields=fields,          # identical — triggers the alt-prompt branch
        s1_ddl="CREATE TABLE students (id INTEGER PRIMARY KEY, gpa REAL);",
        s2_ddl="CREATE TABLE students (id INTEGER PRIMARY KEY, gpa REAL);",
        s1_markdown=md,
        s2_markdown=md,
        selection_reasoning="",
    )


@pytest.mark.asyncio
async def test_s1_eq_s2_uses_alternative_prompt(schemas_s1_eq_s2, grounding):
    """When S1==S2, the s2 variant receives the 'alternative' system prompt."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas_s1_eq_s2,
            grounding=grounding,
        )

    assert len(candidates) == 2

    call_args_list = mock_client.generate.call_args_list
    assert len(call_args_list) == 2

    # Call 0 = B1_s1: should NOT use alternative prompt
    system_text_s1 = " ".join(
        block.text for block in call_args_list[0].kwargs["system"]
    ).lower()
    assert "alternative" not in system_text_s1, (
        f"Call 0 (s1 variant) should NOT use alternative prompt; "
        f"got: {system_text_s1[:200]!r}"
    )

    # Call 1 = B1_s2 with S1==S2: must use alternative template
    system_text_s2 = " ".join(
        block.text for block in call_args_list[1].kwargs["system"]
    ).lower()
    assert "alternative" in system_text_s2, (
        f"Call 1 (s2 variant with S1==S2) should use alternative prompt; "
        f"got: {system_text_s2[:200]!r}"
    )


@pytest.mark.asyncio
async def test_s1_neq_s2_uses_standard_prompt(schemas, grounding):
    """When S1!=S2, the s2 variant receives the standard (non-alternative) prompt."""
    mock_client = make_mock_client()

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,       # existing fixture: S1 != S2
            grounding=grounding,
        )

    call_args_list = mock_client.generate.call_args_list

    # Call 1 = B1_s2: must NOT use alternative template when S1!=S2
    system_text = " ".join(
        block.text for block in call_args_list[1].kwargs["system"]
    ).lower()
    assert "alternative" not in system_text, (
        f"Call 1 (s2 variant with S1!=S2) should NOT use alternative prompt; "
        f"got: {system_text[:200]!r}"
    )


# ---------------------------------------------------------------------------
# Test 9: Parallel generation (both calls complete)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parallel_generation(schemas, grounding):
    """Both generate() calls complete without race conditions (asyncio.gather test)."""
    completed_calls: list[str] = []

    base_response = make_mock_response()

    async def tracked_generate(**kwargs):
        # Yield control to exercise concurrent scheduling
        await asyncio.sleep(0)
        model = kwargs.get("model", "unknown")
        completed_calls.append(model)
        return base_response

    mock_client = AsyncMock()
    mock_client.generate = tracked_generate

    with patch("src.generation.standard_generator.get_client", return_value=mock_client):
        gen = StandardGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert len(candidates) == 2, f"Expected 2 candidates, got {len(candidates)}"
    assert len(completed_calls) == 2, (
        f"Expected 2 completed API calls, got {len(completed_calls)}"
    )
    # All candidates should have no error
    for c in candidates:
        assert not c.error_flag, f"Unexpected error_flag=True on {c.generator_id}"

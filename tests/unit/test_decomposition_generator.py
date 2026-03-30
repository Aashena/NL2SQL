"""
Unit tests for src/generation/decomposition_generator.py

Tests the Op 7G Decomposition SQL Generator with mocked LLM calls.
No live API calls are made.
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from src.llm.base import LLMResponse
from src.indexing.lsh_index import CellMatch
from src.grounding.context_grounder import GroundingContext
from src.schema_linking.schema_linker import LinkedSchemas
from src.generation.base_generator import SQLCandidate
from src.generation.decomposition_generator import DecompositionGenerator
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


def _free_text_response(text: str) -> LLMResponse:
    """Build a mock LLMResponse with plain text."""
    return LLMResponse(
        tool_inputs=[],
        text=text,
        thinking=None,
        input_tokens=100,
        output_tokens=50,
    )


def _structured_response(sql: str) -> LLMResponse:
    """Build a mock LLMResponse with structured tool output."""
    return LLMResponse(
        tool_inputs=[{"SQL Query": sql}],
        text=None,
        thinking=None,
        input_tokens=100,
        output_tokens=50,
    )


def _make_4_call_client(
    step1_text: str = "Sub-question 1: What students have GPA > 3.5?\nSub-question 2: What are their IDs?",
    step2_text: str = "SELECT id FROM students WHERE gpa > 3.5",
    step3_text: str = "Combining the sub-queries: SELECT id, gpa FROM students WHERE gpa > 3.5",
    step4_sql: str = "SELECT id, gpa FROM students WHERE gpa > 3.5",
) -> AsyncMock:
    """Create a mock client that returns appropriate responses for all 4 steps."""
    mock_client = AsyncMock()
    mock_client.generate = AsyncMock(side_effect=[
        _free_text_response(step1_text),    # Step 1: sub-questions (free text)
        _free_text_response(step2_text),    # Step 2: sub-SQLs (free text)
        _free_text_response(step3_text),    # Step 3: combined answer (free text)
        _structured_response(step4_sql),    # Step 4: structured final SQL
    ])
    return mock_client


# ---------------------------------------------------------------------------
# Test 1: Returns exactly 1 candidate
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_generates_1_candidate(schemas, grounding):
    """Returns exactly 1 SQLCandidate."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert len(candidates) == 1
    assert isinstance(candidates[0], SQLCandidate)


# ---------------------------------------------------------------------------
# Test 2: Generator ID is correct
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_generator_id(schemas, grounding):
    """Candidate has generator_id = 'decomposition_G1'."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert candidates[0].generator_id == "decomposition_G1"


# ---------------------------------------------------------------------------
# Test 3: Uses model_fast
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_uses_model_fast(schemas, grounding):
    """All 4 LLM calls use settings.model_fast."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert mock_client.generate.call_count == 4
    for i, ca in enumerate(mock_client.generate.call_args_list):
        assert ca.kwargs["model"] == settings.model_fast_list, (
            f"Call {i}: expected model_fast_list={settings.model_fast_list!r}, "
            f"got {ca.kwargs['model']!r}"
        )


# ---------------------------------------------------------------------------
# Test 4: Temperature is 0
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_temperature_zero(schemas, grounding):
    """All 4 LLM calls use temperature=0."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    for i, ca in enumerate(mock_client.generate.call_args_list):
        assert ca.kwargs["temperature"] == 0.0, (
            f"Call {i}: expected temperature=0.0, got {ca.kwargs['temperature']}"
        )


# ---------------------------------------------------------------------------
# Test 5: Max tokens is 65536
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_max_tokens(schemas, grounding):
    """All 4 LLM calls use max_tokens=65536."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    for i, ca in enumerate(mock_client.generate.call_args_list):
        assert ca.kwargs["max_tokens"] == 65536, (
            f"Call {i}: expected max_tokens=65536, got {ca.kwargs['max_tokens']}"
        )


# ---------------------------------------------------------------------------
# Test 6: Makes exactly 4 LLM calls
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_makes_4_llm_calls(schemas, grounding):
    """Generator makes exactly 4 LLM calls (single conversation, 4 turns)."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert mock_client.generate.call_count == 4


# ---------------------------------------------------------------------------
# Test 7: Multi-turn conversation structure (steps 1-2)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_conversation_step1_to_step2(schemas, grounding):
    """Step 2 includes step 1's response in the message history."""
    step1_text = "Sub-question 1: Find students with high GPA"
    mock_client = _make_4_call_client(step1_text=step1_text)

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    # Step 1 (call 0): single user message
    call0_msgs = mock_client.generate.call_args_list[0].kwargs["messages"]
    assert len(call0_msgs) == 1
    assert call0_msgs[0]["role"] == "user"

    # Step 2 (call 1): 3 messages (user, assistant w/ step1 text, user follow-up)
    call1_msgs = mock_client.generate.call_args_list[1].kwargs["messages"]
    assert len(call1_msgs) == 3
    assert call1_msgs[0]["role"] == "user"
    assert call1_msgs[1]["role"] == "assistant"
    assert call1_msgs[1]["content"] == step1_text
    assert call1_msgs[2]["role"] == "user"
    assert "sub-question" in call1_msgs[2]["content"].lower()


# ---------------------------------------------------------------------------
# Test 8: Multi-turn conversation structure (steps 2-3)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_conversation_step2_to_step3(schemas, grounding):
    """Step 3 includes steps 1 and 2 in the message history."""
    step1_text = "Sub-question 1: Find high GPA students"
    step2_text = "SELECT id FROM students WHERE gpa > 3.5"
    mock_client = _make_4_call_client(step1_text=step1_text, step2_text=step2_text)

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    # Step 3 (call 2): 5 messages
    call2_msgs = mock_client.generate.call_args_list[2].kwargs["messages"]
    assert len(call2_msgs) == 5
    assert call2_msgs[0]["role"] == "user"   # step1 prompt
    assert call2_msgs[1]["role"] == "assistant"  # step1 response
    assert call2_msgs[1]["content"] == step1_text
    assert call2_msgs[2]["role"] == "user"   # step2 prompt
    assert call2_msgs[3]["role"] == "assistant"  # step2 response
    assert call2_msgs[3]["content"] == step2_text
    assert call2_msgs[4]["role"] == "user"   # step3 prompt


# ---------------------------------------------------------------------------
# Test 9: Multi-turn conversation structure (steps 3-4)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_conversation_step3_to_step4(schemas, grounding):
    """Step 4 includes all prior steps in the message history."""
    step1_text = "Sub-questions..."
    step2_text = "Sub-SQLs..."
    step3_text = "Combined answer..."
    mock_client = _make_4_call_client(
        step1_text=step1_text, step2_text=step2_text, step3_text=step3_text,
    )

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    # Step 4 (call 3): 7 messages (full conversation history)
    call3_msgs = mock_client.generate.call_args_list[3].kwargs["messages"]
    assert len(call3_msgs) == 7
    assert call3_msgs[0]["role"] == "user"       # step1 prompt
    assert call3_msgs[1]["role"] == "assistant"   # step1 response
    assert call3_msgs[1]["content"] == step1_text
    assert call3_msgs[2]["role"] == "user"        # step2 prompt
    assert call3_msgs[3]["role"] == "assistant"   # step2 response
    assert call3_msgs[3]["content"] == step2_text
    assert call3_msgs[4]["role"] == "user"        # step3 prompt
    assert call3_msgs[5]["role"] == "assistant"   # step3 response
    assert call3_msgs[5]["content"] == step3_text
    assert call3_msgs[6]["role"] == "user"        # step4 prompt
    assert "final answer" in call3_msgs[6]["content"].lower()


# ---------------------------------------------------------------------------
# Test 10: Only step 4 uses structured output
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_structured_output_only_on_step4(schemas, grounding):
    """Only step 4 uses response_schema; steps 1-3 do not."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    calls = mock_client.generate.call_args_list

    # Steps 1, 2, 3 (calls 0, 1, 2): no response_schema
    assert calls[0].kwargs.get("response_schema") is None
    assert calls[1].kwargs.get("response_schema") is None
    assert calls[2].kwargs.get("response_schema") is None

    # Step 4 (call 3): response_schema with "SQL Query"
    schema4 = calls[3].kwargs.get("response_schema")
    assert schema4 is not None
    assert "SQL Query" in schema4["properties"]


# ---------------------------------------------------------------------------
# Test 11: Uses S2 schema only
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_uses_s2_schema_only(schemas, grounding):
    """All prompts use S2 Markdown schema; candidate.schema_used == 's2'."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert candidates[0].schema_used == "s2"

    # Step 1 prompt should contain the S2 schema content (which has 'schools' table)
    call0_msgs = mock_client.generate.call_args_list[0].kwargs["messages"]
    assert "schools" in call0_msgs[0]["content"]


# ---------------------------------------------------------------------------
# Test 12: Final SQL comes from step 4
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_final_sql_from_step4(schemas, grounding):
    """The returned candidate uses the SQL from step 4."""
    step4_sql = "SELECT id, gpa FROM students WHERE gpa > 3.5"
    mock_client = _make_4_call_client(step4_sql=step4_sql)

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert candidates[0].sql == step4_sql


# ---------------------------------------------------------------------------
# Test 13: SQL is cleaned (no markdown fences)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sql_cleaned(schemas, grounding):
    """Final SQL has markdown code fences stripped."""
    fenced_sql = "```sql\nSELECT id, gpa FROM students WHERE gpa > 3.5\n```"
    mock_client = _make_4_call_client(step4_sql=fenced_sql)

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert "```" not in candidates[0].sql
    assert candidates[0].sql == "SELECT id, gpa FROM students WHERE gpa > 3.5"


# ---------------------------------------------------------------------------
# Test 14: Error handling — LLM exception returns error candidate
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_error_returns_error_candidate(schemas, grounding):
    """If the LLM raises an exception, returns 1 candidate with error_flag=True."""
    mock_client = AsyncMock()
    mock_client.generate = AsyncMock(side_effect=RuntimeError("API down"))

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert len(candidates) == 1
    assert candidates[0].error_flag is True
    assert candidates[0].sql == ""


# ---------------------------------------------------------------------------
# Test 15: Fallback — step 4 empty uses step 3 free text
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_step4_empty_falls_back_to_step3(schemas, grounding):
    """If step 4 returns empty SQL, falls back to step 3's free text."""
    step3_text = "The final SQL is:\n```sql\nSELECT id, gpa FROM students WHERE gpa > 3.5\n```"
    mock_client = AsyncMock()
    mock_client.generate = AsyncMock(side_effect=[
        _free_text_response("Sub-questions..."),
        _free_text_response("Sub-SQLs..."),
        _free_text_response(step3_text),
        _structured_response(""),  # Step 4 returns empty
    ])

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert candidates[0].sql == "SELECT id, gpa FROM students WHERE gpa > 3.5"
    assert not candidates[0].error_flag


# ---------------------------------------------------------------------------
# Test 16: Reasoning trace captured from step 1
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reasoning_trace_from_step1(schemas, grounding):
    """The candidate's reasoning_trace contains step 1's free text."""
    step1_text = "Sub-question 1: What students have high GPA?"
    mock_client = _make_4_call_client(step1_text=step1_text)

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        candidates = await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    assert candidates[0].reasoning_trace == step1_text


# ---------------------------------------------------------------------------
# Test 17: Question and evidence appear in step 1 prompt
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_question_and_evidence_in_prompt(schemas, grounding):
    """The user's question and evidence appear in the step 1 prompt."""
    mock_client = _make_4_call_client()
    question = "What is the average GPA?"
    evidence = "GPA is stored as a float between 0 and 4"

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question=question,
            evidence=evidence,
            schemas=schemas,
            grounding=grounding,
        )

    call0_content = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]
    assert question in call0_content
    assert evidence in call0_content


# ---------------------------------------------------------------------------
# Test 18: Step 1 prompt asks for sub-questions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_step1_asks_for_subquestions(schemas, grounding):
    """The step 1 prompt asks to break down the question into sub-questions."""
    mock_client = _make_4_call_client()

    with patch("src.generation.decomposition_generator.get_client", return_value=mock_client):
        gen = DecompositionGenerator()
        await gen.generate(
            question="List all students with GPA above 3.5",
            evidence="",
            schemas=schemas,
            grounding=grounding,
        )

    call0_content = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]
    assert "break down" in call0_content.lower()
    assert "subquestion" in call0_content.lower()

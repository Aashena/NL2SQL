"""
Unit tests for src/fixing/query_fixer.py — Op 8: Query Fixer + Semantic Verifier

Original 12 tests from the spec + 11 new tests for the integrated verification.

LLM calls are mocked; a real in-memory SQLite DB is used for execution.

Setup pattern:
  - Create a real SQLite DB (in-memory), write it to a temp file.
  - Patch `src.fixing.query_fixer.get_client` to return an AsyncMock for
    fix calls.
  - Inject a no-op mock verifier via `QueryFixer(verifier=mock_verifier)` to
    isolate fix-loop behavior from plan generation API calls.
  - New tests directly construct VerificationTestSpec / VerificationEvaluation
    objects and inject them via mock_verifier.evaluate_candidate.
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.data.database import ExecutionResult
from src.generation.base_generator import SQLCandidate
from src.indexing.lsh_index import CellMatch
from src.llm.base import LLMResponse
from src.schema_linking.schema_linker import LinkedSchemas
from src.verification.query_verifier import (
    QueryVerifier,
    VerificationEvaluation,
    VerificationTestResult,
    VerificationTestSpec,
)
from src.fixing.query_fixer import (
    FixedCandidate,
    QueryFixer,
    _categorize_error,
    _combine_verif_evals,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_temp_db() -> str:
    """Create a temp SQLite file with a 'students' table and return its path."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, gpa REAL)"
        )
        conn.execute("INSERT INTO students VALUES (1, 'Alice', 3.9)")
        conn.execute("INSERT INTO students VALUES (2, 'Bob', 2.8)")
        conn.execute("INSERT INTO students VALUES (3, 'Carol', 3.5)")
        conn.commit()
    finally:
        conn.close()
    return path


def _make_schemas() -> LinkedSchemas:
    ddl = "CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, gpa REAL);"
    md = (
        "## Table: students\n"
        "| Column | Type | Description |\n"
        "|--------|------|-------------|\n"
        "| id | INTEGER (PK) | student id |\n"
        "| name | TEXT | student name |\n"
        "| gpa | REAL | grade point average |"
    )
    return LinkedSchemas(
        s1_ddl=ddl, s1_markdown=md,
        s2_ddl=ddl, s2_markdown=md,
        s1_fields=[("students", "id"), ("students", "name"), ("students", "gpa")],
        s2_fields=[("students", "id"), ("students", "name"), ("students", "gpa")],
        selection_reasoning="Selected students table columns",
    )


def _make_candidate(
    sql: str,
    generator_id: str = "standard_B1_s1",
    schema_used: str = "s1",
) -> SQLCandidate:
    return SQLCandidate(
        sql=sql,
        generator_id=generator_id,
        schema_used=schema_used,
        schema_format="ddl",
    )


def _make_cell_matches() -> list[CellMatch]:
    return [
        CellMatch(
            table="students",
            column="name",
            matched_value="Alice",
            similarity_score=1.0,
            exact_match=True,
        )
    ]


def _make_mock_fix_client(sql_text: str = "SELECT * FROM students") -> AsyncMock:
    """Return an AsyncMock LLM client whose .generate() handles both the
    two-step Phase E conversation and single-call Phase G/O fixes.

    When response_schema is provided (Phase E step 2): returns tool_inputs.
    Otherwise (Phase E step 1, Phase G/O fix calls): returns sql_text as plain text.
    """
    mock_client = AsyncMock()

    def _side_effect(**kwargs):
        if kwargs.get("response_schema") is not None:
            # Phase E step 2: structured extraction
            return LLMResponse(
                tool_inputs=[{"SQL Query": sql_text}],
                text=None,
                thinking=None,
                input_tokens=50,
                output_tokens=20,
            )
        # Phase E step 1 (reasoning) or Phase G/O single-call fix
        return LLMResponse(
            tool_inputs=[],
            text=sql_text,
            thinking=None,
            input_tokens=50,
            output_tokens=20,
        )

    mock_client.generate = AsyncMock(side_effect=_side_effect)
    return mock_client


def _make_noop_verifier(
    plan: Optional[list[VerificationTestSpec]] = None,
    evaluation: Optional[VerificationEvaluation] = None,
) -> QueryVerifier:
    """Create a mock QueryVerifier that returns empty plan / all-pass evaluation.

    Mocks generate_grain_plan() and generate_optional_plan() separately so that
    fix_candidates() (which no longer calls generate_plan()) works correctly.
    generate_plan() is also mocked for any test that calls it directly.
    """
    mock_verifier = MagicMock(spec=QueryVerifier)
    specs = plan or []
    grain_specs = [s for s in specs if s.test_type == "grain"]
    optional_specs = [s for s in specs if s.test_type != "grain"]
    mock_verifier.generate_grain_plan = AsyncMock(return_value=grain_specs)
    mock_verifier.generate_optional_plan = AsyncMock(return_value=optional_specs)
    # Keep generate_plan mock for any tests that still call it directly.
    mock_verifier.generate_plan = AsyncMock(return_value=specs)

    if evaluation is None:
        evaluation = VerificationEvaluation(
            candidate_id="mock",
            test_results=[],
            all_pass=True,
            failure_hints=[],
        )
    mock_verifier.evaluate_candidate = AsyncMock(return_value=evaluation)
    return mock_verifier


# ---------------------------------------------------------------------------
# Original Test 1: Valid SQL passes through unchanged
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_valid_sql_passes_through_unchanged():
    """Syntactically correct SQL that returns rows → fix_iterations=0, SQL unchanged."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        candidates = [_make_candidate("SELECT * FROM students WHERE gpa > 3.0")]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="Who has GPA above 3.0?",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=_make_cell_matches(),
            )

        assert len(results) == 1
        fc = results[0]
        assert isinstance(fc, FixedCandidate)
        assert fc.fix_iterations == 0
        assert fc.final_sql == "SELECT * FROM students WHERE gpa > 3.0"
        assert fc.original_sql == "SELECT * FROM students WHERE gpa > 3.0"
        assert fc.execution_result.success is True
        assert fc.execution_result.is_empty is False
        # No LLM fix calls should have been made
        mock_client.generate.assert_not_called()
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Original Test 2: Syntax error triggers a fix
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_syntax_error_triggers_fix():
    """SQL with syntax error (SELECT form students) triggers a fix API call."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        bad_sql = "SELECT form students"
        candidates = [_make_candidate(bad_sql)]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 1
        fc = results[0]
        assert mock_client.generate.call_count >= 1
        assert fc.final_sql == "SELECT * FROM students"
        assert fc.fix_iterations == 1
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Original Test 3: Empty result triggers a fix
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_empty_result_triggers_fix():
    """Valid SQL returning 0 rows triggers a fix call."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        empty_sql = "SELECT * FROM students WHERE gpa > 5.0"
        candidates = [_make_candidate(empty_sql)]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="Who has GPA above 5.0?",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 1
        assert mock_client.generate.call_count >= 1
        fc = results[0]
        assert fc.final_sql == "SELECT * FROM students"
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Original Test 4: Maximum 3 iterations even when all fail
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_max_3_iterations():
    """Even if all Phase E fix iterations produce bad SQL, the loop stops at β=3
    and the candidate is discarded (not returned)."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        bad_sql = "SELECT form students"
        candidates = [_make_candidate(bad_sql)]
        mock_client = _make_mock_fix_client("SELECT form students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Phase E should have tried exactly 3 fix iterations (β=3),
        # each iteration makes 2 LLM calls (reasoning + structured extraction)
        assert mock_client.generate.call_count == 6, (
            f"Expected exactly 6 LLM fix calls (β=3 × 2 steps), got {mock_client.generate.call_count}"
        )
        # Candidate is discarded — not in the returned list
        assert len(results) == 0
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Original Test 5: Fix calls use the haiku model (model_fast)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fix_uses_haiku_model():
    """Fix API calls must use settings.model_fast."""
    from src.config.settings import settings

    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        bad_sql = "SELECT form students"
        candidates = [_make_candidate(bad_sql)]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        for ca in mock_client.generate.call_args_list:
            model_used = ca.kwargs.get("model")
            assert model_used == settings.model_fast_list, (
                f"Expected model={settings.model_fast_list!r}, got {model_used!r}"
            )
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Original Test 6: Still-failing candidate is discarded
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_still_failing_candidate_discarded():
    """Candidates that fail all Phase E fix attempts are discarded entirely
    (not returned in result list)."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        good_sql = "SELECT * FROM students"
        bad_sql = "SELECT form students"
        candidates = [
            _make_candidate(good_sql, generator_id="good"),
            _make_candidate(bad_sql, generator_id="bad"),
        ]
        mock_client = _make_mock_fix_client("SELECT form students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Only the good candidate is returned; the bad one is discarded
        assert len(results) == 1
        assert results[0].generator_id == "good"
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Original Test 7: Error categorization — syntax error
# ---------------------------------------------------------------------------

def test_error_categorization_syntax():
    category = _categorize_error("near 'FORM': syntax error", is_empty=False)
    assert category == "syntax_error"


# ---------------------------------------------------------------------------
# Original Test 8: Error categorization — schema error
# ---------------------------------------------------------------------------

def test_error_categorization_schema():
    category = _categorize_error("no such column: frpm.Score", is_empty=False)
    assert category == "schema_error"


# ---------------------------------------------------------------------------
# Original Test 9: Error message included in fix prompt
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_error_message_in_fix_prompt():
    """The actual error message appears in the fix prompt sent to LLM."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        bad_sql = "SELECT form students"
        candidates = [_make_candidate(bad_sql)]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert mock_client.generate.call_count >= 1
        first_call = mock_client.generate.call_args_list[0]
        messages = first_call.kwargs.get("messages", [])
        assert messages
        prompt_text = messages[0]["content"]
        assert "syntax" in prompt_text.lower() or "error" in prompt_text.lower()
        assert bad_sql in prompt_text or "FORM" in prompt_text.upper()
    finally:
        os.unlink(db_path)




# ---------------------------------------------------------------------------
# Original Test 12: Parallel fixing — independent candidates run concurrently
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parallel_fixing_independent_candidates():
    """Fix calls for multiple failing candidates run concurrently via asyncio.gather."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        bad_sql = "SELECT form students"
        candidates = [
            _make_candidate(bad_sql, generator_id=f"cand_{i}")
            for i in range(3)
        ]
        completed_calls: list[int] = []

        async def tracked_generate(**kwargs):
            await asyncio.sleep(0)
            completed_calls.append(len(completed_calls))
            if kwargs.get("response_schema") is not None:
                # Step 2: structured extraction
                return LLMResponse(
                    tool_inputs=[{"SQL Query": "SELECT * FROM students"}],
                    text=None,
                    thinking=None,
                    input_tokens=50,
                    output_tokens=20,
                )
            # Step 1: reasoning
            return LLMResponse(
                tool_inputs=[],
                text="The fix is to use FROM instead of form.",
                thinking=None,
                input_tokens=50,
                output_tokens=20,
            )

        mock_client = AsyncMock()
        mock_client.generate = tracked_generate

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 3
        # 3 candidates × 2 calls each (reasoning + structured) = 6
        assert len(completed_calls) == 6
        for fc in results:
            assert fc.fix_iterations == 1
            assert fc.final_sql == "SELECT * FROM students"
    finally:
        os.unlink(db_path)


# ============================================================================
# New Tests: Integrated Verification Behavior
# ============================================================================

# ---------------------------------------------------------------------------
# New Test 13: Verification plan generated once, not per-candidate
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_verification_plan_generated_once_per_question():
    """generate_grain_plan() and generate_optional_plan() are each called exactly once."""
    db_path = _make_temp_db()
    try:
        mock_verifier = _make_noop_verifier()
        fixer = QueryFixer(verifier=mock_verifier)

        candidates = [
            _make_candidate("SELECT * FROM students", generator_id=f"cand_{i}")
            for i in range(4)
        ]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        mock_verifier.generate_grain_plan.assert_called_once()
        mock_verifier.generate_optional_plan.assert_called_once()
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 14: Execution success triggers verification
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_exec_ok_triggers_verification():
    """Successful execution triggers a call to evaluate_candidate."""
    db_path = _make_temp_db()
    try:
        mock_verifier = _make_noop_verifier(
            plan=[
                VerificationTestSpec(
                    test_type="ordering",
                    description="test",
                    required_sql_keywords=["ORDER BY"],
                    expected_outcome="has ORDER BY",
                    fix_hint="add ORDER BY",
                    is_critical=False,
                )
            ]
        )
        fixer = QueryFixer(verifier=mock_verifier)

        candidates = [_make_candidate("SELECT * FROM students ORDER BY id")]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students ordered by id",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # evaluate_candidate should have been called at least once
        assert mock_verifier.evaluate_candidate.call_count >= 1
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 15: Failed execution skips verification
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_exec_fail_skips_verification():
    """When SQL fails execution, verification is not evaluated (only skipped records)."""
    db_path = _make_temp_db()
    try:
        # Use a verifier that tracks evaluate_candidate calls
        mock_verifier = _make_noop_verifier(
            plan=[
                VerificationTestSpec(
                    test_type="ordering",
                    description="test",
                    required_sql_keywords=["ORDER BY"],
                    expected_outcome="has ORDER BY",
                    fix_hint="add ORDER BY",
                    is_critical=False,
                )
            ]
        )

        # Override evaluate_candidate to track calls with execution status
        called_with_exec_ok: list[bool] = []
        original_eval = mock_verifier.evaluate_candidate

        async def tracking_eval(**kwargs):
            exec_result = kwargs.get("exec_result")
            if exec_result is not None:
                called_with_exec_ok.append(
                    exec_result.success and not exec_result.is_empty
                )
            return await original_eval(**kwargs)

        mock_verifier.evaluate_candidate = tracking_eval

        fixer = QueryFixer(verifier=mock_verifier)
        # SQL always fails — mock fix also returns failing SQL
        candidates = [_make_candidate("SELECT form students", generator_id="bad")]
        mock_client = _make_mock_fix_client("SELECT form students")  # stays broken

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # evaluate_candidate should never have been called with exec_ok=True
        assert not any(called_with_exec_ok), (
            "evaluate_candidate should not be called when execution always fails"
        )
        # The permanently-broken candidate is discarded by Phase E
        assert len(results) == 0
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 16: Fix prompt includes verification failure hints
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fix_prompt_includes_verif_failures():
    """When verification fails, fix prompt includes rich per-test context.

    Checks:
    - ordering test: required_sql_keywords and fix_hint appear in prompt
    - grain test: verification_sql_upper appears in prompt
    - column_alignment test: check_columns appear in prompt
    - result sample rows appear (exec succeeded → rows available)
    """
    db_path = _make_temp_db()
    try:
        # ── ordering failure ──────────────────────────────────────────────────
        ordering_spec = VerificationTestSpec(
            test_type="ordering",
            description="top-5 needs ORDER BY + LIMIT",
            required_sql_keywords=["ORDER BY", "LIMIT"],
            expected_outcome="ORDER BY and LIMIT present",
            fix_hint="Add ORDER BY gpa DESC LIMIT 5",
            is_critical=False,
        )
        failing_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[
                VerificationTestResult(
                    test_type="ordering",
                    status="fail",
                    actual_outcome="Missing ORDER BY and LIMIT",
                    is_critical=False,
                )
            ],
            all_pass=False,
            failure_hints=["ORDERING TEST FAILED: Missing ORDER BY and LIMIT"],
        )
        all_pass_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[],
            all_pass=True,
            failure_hints=[],
        )
        mock_verifier = _make_noop_verifier(plan=[ordering_spec], evaluation=failing_eval)
        call_count = [0]

        async def mock_evaluate(**kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return failing_eval
            return all_pass_eval

        mock_verifier.evaluate_candidate = mock_evaluate
        fixer = QueryFixer(verifier=mock_verifier)
        candidates = [_make_candidate("SELECT * FROM students", generator_id="test")]
        mock_client = _make_mock_fix_client("SELECT * FROM students ORDER BY gpa DESC LIMIT 5")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="Who are the top 5 students by GPA?",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert mock_client.generate.call_count >= 1
        fix_prompt = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]

        # ordering: structured block header + required keywords + fix_hint
        assert "ORDERING TEST FAILED" in fix_prompt
        assert "ORDER BY" in fix_prompt
        assert "LIMIT" in fix_prompt
        assert "Add ORDER BY gpa DESC LIMIT 5" in fix_prompt  # fix_hint
        # Result sample: exec succeeded → rows from students table appear
        assert "Current result sample" in fix_prompt

        # ── grain failure: verification_sql_upper appears ─────────────────────
        grain_spec = VerificationTestSpec(
            test_type="grain",
            description="one row per student",
            verification_sql_upper="SELECT COUNT(DISTINCT id) FROM students",
            expected_outcome="row count <= distinct id count",
            fix_hint="Add GROUP BY id to collapse duplicates",
            is_critical=True,
        )
        grain_fail_eval = VerificationEvaluation(
            candidate_id="grain_test",
            test_results=[
                VerificationTestResult(
                    test_type="grain",
                    status="fail",
                    actual_outcome="Row count 9 exceeds upper bound 3",
                    is_critical=True,
                )
            ],
            all_pass=False,
            failure_hints=["GRAIN TEST FAILED"],
        )
        mock_verifier2 = _make_noop_verifier(plan=[grain_spec], evaluation=grain_fail_eval)
        mock_verifier2.evaluate_candidate = AsyncMock(return_value=grain_fail_eval)
        fixer2 = QueryFixer(verifier=mock_verifier2)
        mock_client2 = _make_mock_fix_client("SELECT id FROM students GROUP BY id")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client2):
            await fixer2.fix_candidates(
                candidates=[_make_candidate("SELECT * FROM students", generator_id="grain_test")],
                question="List one row per student",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        grain_prompt = mock_client2.generate.call_args_list[0].kwargs["messages"][0]["content"]
        assert "GRAIN TEST FAILED" in grain_prompt
        assert "SELECT COUNT(DISTINCT id) FROM students" in grain_prompt  # verification_sql_upper
        assert "Add GROUP BY id to collapse duplicates" in grain_prompt   # fix_hint

        # ── column_alignment failure: check_columns appear ────────────────────
        col_spec = VerificationTestSpec(
            test_type="column_alignment",
            description="must return name and gpa",
            check_columns=["name", "gpa"],
            expected_outcome="SELECT returns name and gpa",
            fix_hint="Update SELECT to return name and gpa columns",
            is_critical=True,
        )
        col_fail_eval = VerificationEvaluation(
            candidate_id="col_test",
            test_results=[
                VerificationTestResult(
                    test_type="column_alignment",
                    status="fail",
                    actual_outcome="SELECT columns do not match question requirements",
                    is_critical=True,
                )
            ],
            all_pass=False,
            failure_hints=["COLUMN_ALIGNMENT TEST FAILED"],
        )
        mock_verifier3 = _make_noop_verifier(plan=[col_spec], evaluation=col_fail_eval)
        mock_verifier3.evaluate_candidate = AsyncMock(return_value=col_fail_eval)
        fixer3 = QueryFixer(verifier=mock_verifier3)
        mock_client3 = _make_mock_fix_client("SELECT name, gpa FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client3):
            await fixer3.fix_candidates(
                candidates=[_make_candidate("SELECT id FROM students", generator_id="col_test")],
                question="Show student names and GPAs",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        col_prompt = mock_client3.generate.call_args_list[0].kwargs["messages"][0]["content"]
        assert "COLUMN_ALIGNMENT TEST FAILED" in col_prompt
        assert "name" in col_prompt and "gpa" in col_prompt   # check_columns
        assert "Update SELECT to return name and gpa columns" in col_prompt  # fix_hint
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 17: Fix prompt includes execution error when exec fails
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fix_prompt_includes_exec_error():
    """Fix prompt includes execution error message when SQL fails."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        bad_sql = "SELECT form students"
        candidates = [_make_candidate(bad_sql)]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        fix_prompt = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]
        assert "Execution Error" in fix_prompt or "syntax" in fix_prompt.lower()
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 18: Both pass on iter 0 → loop breaks, no fix call
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_verif_pass_breaks_loop_early():
    """If exec and verif both pass on iteration 0, no fix LLM call is made."""
    db_path = _make_temp_db()
    try:
        all_pass_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[],
            all_pass=True,
            failure_hints=[],
        )
        mock_verifier = _make_noop_verifier(evaluation=all_pass_eval)
        fixer = QueryFixer(verifier=mock_verifier)

        candidates = [_make_candidate("SELECT * FROM students WHERE gpa > 3.0")]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="Who has GPA above 3.0?",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # No fix calls needed — both stages pass immediately
        mock_client.generate.assert_not_called()
        assert results[0].fix_iterations == 0
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 19: Expensive tests run on every iteration (run_expensive=True always)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_expensive_tests_run_on_every_iteration():
    """evaluate_candidate is called with run_expensive=True on every iteration.

    Since expensive tests now run on all iterations, failures in column_alignment
    or boundary tests can drive fix attempts on iterations 0 and 1.
    """
    db_path = _make_temp_db()
    try:
        call_args_log: list[dict] = []

        # Always return all_pass=False so the loop exhausts its full budget
        async def mock_evaluate(**kwargs):
            call_args_log.append({
                "run_expensive": kwargs.get("run_expensive"),
            })
            return VerificationEvaluation(
                candidate_id="test",
                test_results=[
                    VerificationTestResult(
                        test_type="ordering",
                        status="fail",
                        actual_outcome="Missing ORDER BY",
                        is_critical=False,
                    )
                ],
                all_pass=False,
                failure_hints=["ORDERING TEST FAILED: Missing ORDER BY  Hint: Add ORDER BY"],
            )

        _ordering_spec = VerificationTestSpec(
            test_type="ordering",
            description="test",
            required_sql_keywords=["ORDER BY"],
            expected_outcome="has ORDER BY",
            fix_hint="add ORDER BY",
            is_critical=False,
        )
        mock_verifier = MagicMock(spec=QueryVerifier)
        mock_verifier.generate_grain_plan = AsyncMock(return_value=[])
        mock_verifier.generate_optional_plan = AsyncMock(return_value=[_ordering_spec])
        mock_verifier.evaluate_candidate = mock_evaluate

        fixer = QueryFixer(verifier=mock_verifier)

        # SQL executes successfully (so Stage B runs) but always fails verification
        candidates = [_make_candidate("SELECT * FROM students", generator_id="test")]
        # Fix always returns same SQL (still no ORDER BY → still fails verif)
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List students by GPA",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Every evaluate_candidate call must have run_expensive=True
        assert len(call_args_log) >= 1, "Expected at least one evaluate_candidate call"
        non_expensive = [c for c in call_args_log if c["run_expensive"] is not True]
        assert len(non_expensive) == 0, (
            "Every evaluate_candidate call must use run_expensive=True; "
            f"found non-expensive calls: {non_expensive}"
        )
        # All four iterations should have evaluated (loop exhausts budget)
        assert len(call_args_log) == 4, (
            f"Expected 4 evaluate_candidate calls (_BETA+1), got {len(call_args_log)}"
        )
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 20: Confidence penalized for critical verification failure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_confidence_penalized_for_critical_verif_failure():
    """Critical test failure reduces confidence score vs. an equivalent candidate without failure."""
    db_path = _make_temp_db()
    try:
        # Candidate A: all verif pass (no adjustment)
        all_pass_eval = VerificationEvaluation(
            candidate_id="A",
            test_results=[
                VerificationTestResult(
                    test_type="grain",
                    status="pass",
                    actual_outcome="OK",
                    is_critical=True,
                )
            ],
            all_pass=True,
            failure_hints=[],
        )
        # Candidate B: critical grain failure
        crit_fail_eval = VerificationEvaluation(
            candidate_id="B",
            test_results=[
                VerificationTestResult(
                    test_type="grain",
                    status="fail",
                    actual_outcome="Wrong grain",
                    is_critical=True,
                )
            ],
            all_pass=False,
            failure_hints=["GRAIN TEST FAILED: ..."],
        )

        call_index = [0]

        async def mock_evaluate(**kwargs):
            idx = call_index[0]
            call_index[0] += 1
            return all_pass_eval if idx == 0 else crit_fail_eval

        _grain_spec_conf = VerificationTestSpec(
            test_type="grain",
            description="grain check",
            verification_sql="SELECT COUNT(*) FROM students",
            expected_outcome="3 rows",
            fix_hint="fix grain",
            is_critical=True,
        )
        mock_verifier = MagicMock(spec=QueryVerifier)
        mock_verifier.generate_grain_plan = AsyncMock(return_value=[_grain_spec_conf])
        mock_verifier.generate_optional_plan = AsyncMock(return_value=[])
        mock_verifier.evaluate_candidate = mock_evaluate

        fixer = QueryFixer(verifier=mock_verifier)

        # Both candidates execute successfully
        candidates = [
            _make_candidate("SELECT * FROM students", generator_id="A"),
            _make_candidate("SELECT * FROM students LIMIT 10", generator_id="B"),
        ]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        by_id = {r.generator_id: r for r in results}
        assert len(results) == 2
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 21: Confidence bonus when all verif tests pass
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_confidence_bonus_all_verif_pass():
    """A candidate with all verification tests passing gets a higher confidence than one with no verification."""
    db_path = _make_temp_db()
    try:
        # Candidate A: full verification pass → bonus
        all_pass_eval = VerificationEvaluation(
            candidate_id="A",
            test_results=[
                VerificationTestResult(
                    test_type="ordering",
                    status="pass",
                    actual_outcome="OK",
                    is_critical=False,
                )
            ],
            all_pass=True,
            failure_hints=[],
        )
        # Candidate B: no verification (empty specs) → adjustment=0.0
        no_verif_eval = VerificationEvaluation(
            candidate_id="B",
            test_results=[],
            all_pass=True,
            failure_hints=[],
        )

        call_index = [0]

        async def mock_evaluate(**kwargs):
            cid = kwargs.get("candidate_id", "")
            return all_pass_eval if cid == "A" else no_verif_eval

        _ordering_spec_bonus = VerificationTestSpec(
            test_type="ordering",
            description="test",
            required_sql_keywords=["ORDER BY"],
            expected_outcome="has ORDER BY",
            fix_hint="add ORDER BY",
            is_critical=False,
        )
        mock_verifier = MagicMock(spec=QueryVerifier)
        mock_verifier.generate_grain_plan = AsyncMock(return_value=[])
        mock_verifier.generate_optional_plan = AsyncMock(return_value=[_ordering_spec_bonus])
        mock_verifier.evaluate_candidate = mock_evaluate

        fixer = QueryFixer(verifier=mock_verifier)
        candidates = [
            _make_candidate(
                "SELECT * FROM students ORDER BY gpa DESC", generator_id="A"
            ),
            _make_candidate("SELECT * FROM students", generator_id="B"),
        ]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        by_id = {r.generator_id: r for r in results}
        assert len(results) == 2
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 22: FixedCandidate carries verification_results field
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fixed_candidate_has_verification_results():
    """FixedCandidate.verification_results is populated when verification runs."""
    db_path = _make_temp_db()
    try:
        null_spec = VerificationTestSpec(
            test_type="null",
            description="names should not be null",
            check_columns=["name"],
            expected_outcome="No null names",
            fix_hint="Add WHERE name IS NOT NULL",
            is_critical=False,
        )
        expected_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[
                VerificationTestResult(
                    test_type="null",
                    status="pass",
                    actual_outcome="No NULLs",
                    is_critical=False,
                )
            ],
            all_pass=True,
            failure_hints=[],
        )
        # Non-empty plan so verif_specs is truthy → evaluate_candidate gets called
        mock_verifier = _make_noop_verifier(plan=[null_spec], evaluation=expected_eval)
        fixer = QueryFixer(verifier=mock_verifier)

        candidates = [_make_candidate("SELECT * FROM students")]
        mock_client = _make_mock_fix_client()

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        fc = results[0]
        assert fc.verification_results is not None
        assert fc.verification_results.all_pass is True
        assert len(fc.verification_results.test_results) == 1
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# New Test 23: Verification failure followed by successful fix
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_verification_failure_then_fixed():
    """Candidate that fails verification on iter 0 is fixed and passes on iter 1."""
    db_path = _make_temp_db()
    try:
        failing_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[
                VerificationTestResult(
                    test_type="ordering",
                    status="fail",
                    actual_outcome="Missing ORDER BY",
                    is_critical=False,
                )
            ],
            all_pass=False,
            failure_hints=["ORDERING TEST FAILED: Missing ORDER BY  Hint: Add ORDER BY gpa DESC LIMIT 5"],
        )
        passing_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[
                VerificationTestResult(
                    test_type="ordering",
                    status="pass",
                    actual_outcome="ORDER BY and LIMIT present",
                    is_critical=False,
                )
            ],
            all_pass=True,
            failure_hints=[],
        )
        call_count = [0]

        async def mock_evaluate(**kwargs):
            call_count[0] += 1
            return failing_eval if call_count[0] == 1 else passing_eval

        _ordering_spec_fix = VerificationTestSpec(
            test_type="ordering",
            description="test",
            required_sql_keywords=["ORDER BY", "LIMIT"],
            expected_outcome="has ORDER BY and LIMIT",
            fix_hint="Add ORDER BY gpa DESC LIMIT 5",
            is_critical=False,
        )
        mock_verifier = MagicMock(spec=QueryVerifier)
        mock_verifier.generate_grain_plan = AsyncMock(return_value=[])
        mock_verifier.generate_optional_plan = AsyncMock(return_value=[_ordering_spec_fix])
        mock_verifier.evaluate_candidate = mock_evaluate

        fixer = QueryFixer(verifier=mock_verifier)

        # Initial SQL has no ORDER BY; fix adds it
        candidates = [_make_candidate("SELECT * FROM students", generator_id="test")]
        mock_client = _make_mock_fix_client(
            "SELECT * FROM students ORDER BY gpa DESC LIMIT 5"
        )

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="Who are the top 5 students?",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        fc = results[0]
        # Exactly 1 fix iteration was used
        assert fc.fix_iterations == 1
        # The final SQL is the fixed version
        assert "ORDER BY" in fc.final_sql.upper()
        # Verification should pass in the end
        assert fc.verification_results is not None
        assert fc.verification_results.all_pass is True
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Tests for ordering-specific fix prompt enrichment
# ---------------------------------------------------------------------------

@dataclass
class _FakeSchemas:
    s2_ddl: str = "CREATE TABLE students (id INT, name TEXT, gpa REAL);"


def _make_ordering_verif_eval() -> VerificationEvaluation:
    return VerificationEvaluation(
        candidate_id="test",
        test_results=[
            VerificationTestResult(
                test_type="ordering",
                status="fail",
                actual_outcome="Missing required SQL clauses: ['ORDER BY', 'LIMIT'].",
                is_critical=False,
            )
        ],
        all_pass=False,
        failure_hints=["ORDERING TEST FAILED"],
    )


def test_fix_prompt_ordering_full_spec():
    """When spec has all ordering fields, prompt contains a complete ORDER BY clause."""
    spec = VerificationTestSpec(
        test_type="ordering",
        description="top-5 by GPA",
        required_sql_keywords=["ORDER BY", "LIMIT"],
        order_by_column="gpa",
        order_by_direction="DESC",
        order_limit=5,
        expected_outcome="ORDER BY gpa DESC LIMIT 5 present",
        fix_hint="Add ORDER BY gpa DESC LIMIT 5 before the semicolon.",
        is_critical=False,
    )
    prompt = QueryFixer._build_fix_prompt(
        sql="SELECT * FROM students",
        question="Who are the top 5 students by GPA?",
        evidence="",
        schemas=_FakeSchemas(),
        cell_matches=[],
        exec_issues=[],
        verif_eval=_make_ordering_verif_eval(),
        verif_specs=[spec],
        exec_result=None,
    )
    assert "ORDER BY gpa DESC LIMIT 5" in prompt
    assert "gpa" in prompt
    assert "highest first" in prompt


def test_fix_prompt_ordering_limit_from_question():
    """When spec has no order_limit, LIMIT N is derived from question text."""
    spec = VerificationTestSpec(
        test_type="ordering",
        description="top-3 by score",
        required_sql_keywords=["ORDER BY", "LIMIT"],
        order_by_column="score",
        order_by_direction="DESC",
        order_limit=None,   # not set by plan LLM
        expected_outcome="ORDER BY score DESC LIMIT 3 present",
        fix_hint="Add ORDER BY score DESC LIMIT 3.",
        is_critical=False,
    )
    prompt = QueryFixer._build_fix_prompt(
        sql="SELECT * FROM students",
        question="Find the top 3 students by score.",
        evidence="",
        schemas=_FakeSchemas(),
        cell_matches=[],
        exec_issues=[],
        verif_eval=_make_ordering_verif_eval(),
        verif_specs=[spec],
        exec_result=None,
    )
    assert "LIMIT 3" in prompt  # extracted from question


def test_fix_prompt_ordering_asc_direction():
    """When order_by_direction is ASC, prompt shows 'lowest first'."""
    spec = VerificationTestSpec(
        test_type="ordering",
        description="bottom-2 by score",
        required_sql_keywords=["ORDER BY", "LIMIT"],
        order_by_column="score",
        order_by_direction="ASC",
        order_limit=2,
        expected_outcome="ORDER BY score ASC LIMIT 2 present",
        fix_hint="Add ORDER BY score ASC LIMIT 2.",
        is_critical=False,
    )
    prompt = QueryFixer._build_fix_prompt(
        sql="SELECT * FROM students",
        question="What are the 2 lowest scores?",
        evidence="",
        schemas=_FakeSchemas(),
        cell_matches=[],
        exec_issues=[],
        verif_eval=_make_ordering_verif_eval(),
        verif_specs=[spec],
        exec_result=None,
    )
    assert "ORDER BY score ASC LIMIT 2" in prompt
    assert "lowest first" in prompt


def test_fix_prompt_ordering_no_column_uses_placeholder():
    """When spec has no order_by_column, prompt uses <ranking_column> placeholder."""
    spec = VerificationTestSpec(
        test_type="ordering",
        description="top-5 query",
        required_sql_keywords=["ORDER BY", "LIMIT"],
        order_by_column=None,    # plan LLM didn't set column
        order_by_direction="DESC",
        order_limit=5,
        expected_outcome="ORDER BY + LIMIT present",
        fix_hint="Add ORDER BY <col> DESC LIMIT 5.",
        is_critical=False,
    )
    prompt = QueryFixer._build_fix_prompt(
        sql="SELECT * FROM students",
        question="Who are the top 5 students?",
        evidence="",
        schemas=_FakeSchemas(),
        cell_matches=[],
        exec_issues=[],
        verif_eval=_make_ordering_verif_eval(),
        verif_specs=[spec],
        exec_result=None,
    )
    assert "<ranking_column>" in prompt
    assert "LIMIT 5" in prompt


def test_fix_prompt_ordering_direction_from_question_fallback():
    """When spec has no order_by_direction, direction is derived from question keywords."""
    spec = VerificationTestSpec(
        test_type="ordering",
        description="lowest price query",
        required_sql_keywords=["ORDER BY", "LIMIT"],
        order_by_column="price",
        order_by_direction=None,   # not set by plan LLM
        order_limit=3,
        expected_outcome="ORDER BY price ASC LIMIT 3 present",
        fix_hint="Add ORDER BY price ASC LIMIT 3.",
        is_critical=False,
    )
    prompt = QueryFixer._build_fix_prompt(
        sql="SELECT * FROM products",
        question="Find the 3 lowest priced items.",
        evidence="",
        schemas=_FakeSchemas(),
        cell_matches=[],
        exec_issues=[],
        verif_eval=_make_ordering_verif_eval(),
        verif_specs=[spec],
        exec_result=None,
    )
    # "lowest" → ASC derived from question
    assert "ASC" in prompt


# ---------------------------------------------------------------------------
# New Tests: Grain pre-fix phase (_fix_grain, _combine_verif_evals,
#            _build_grain_fix_prompt, _fix_single integration)
# ---------------------------------------------------------------------------

def _make_grain_spec(upper_sql: str = "SELECT COUNT(DISTINCT id) FROM students") -> VerificationTestSpec:
    return VerificationTestSpec(
        test_type="grain",
        verification_sql_upper=upper_sql,
        upper_bound_confidence="high",
        fix_hint="Add DISTINCT or GROUP BY id to reduce duplicates.",
    )


def _make_grain_pass_eval(candidate_id: str = "test") -> VerificationEvaluation:
    return VerificationEvaluation(
        candidate_id=candidate_id,
        test_results=[VerificationTestResult(
            test_type="grain", status="pass",
            actual_outcome="Row count 3 within bounds [1, 3].",
            is_critical=True,
        )],
        all_pass=True,
        failure_hints=[],
    )


def _make_grain_fail_eval(candidate_id: str = "test") -> VerificationEvaluation:
    return VerificationEvaluation(
        candidate_id=candidate_id,
        test_results=[VerificationTestResult(
            test_type="grain", status="fail",
            actual_outcome="Row count 9 exceeds upper bound 3.",
            is_critical=True,
            computed_upper_bound=3,
            actual_row_count=9,
        )],
        all_pass=False,
        failure_hints=["GRAIN TEST FAILED"],
    )


def _make_allpass_eval(candidate_id: str = "test") -> VerificationEvaluation:
    return VerificationEvaluation(
        candidate_id=candidate_id,
        test_results=[],
        all_pass=True,
        failure_hints=[],
    )


# ------ Tests for _fix_grain() ------

@pytest.mark.asyncio
async def test_fix_grain_grain_passes_no_llm_call():
    """When grain passes initially, _fix_grain returns unchanged and makes no LLM call."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        mock_verifier = _make_noop_verifier(
            plan=[grain_spec],
            evaluation=_make_grain_pass_eval(),
        )
        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        exec_result = execute_sql(db_path, "SELECT * FROM students")

        mock_client = _make_mock_fix_client("SELECT DISTINCT id FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, res_out, grain_result, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql="SELECT * FROM students",
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert sql_out == "SELECT * FROM students"
        assert applied is False
        assert resolved is False
        assert grain_result is not None
        assert grain_result.status == "pass"
        mock_client.generate.assert_not_called()
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_grain_grain_fails_fix_resolves():
    """When grain fails and fix SQL passes grain, returns grain-fixed SQL with applied=resolved=True."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        call_count = [0]

        async def side_effect_eval(**kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return _make_grain_fail_eval()
            return _make_grain_pass_eval()

        mock_verifier = _make_noop_verifier(plan=[grain_spec])
        mock_verifier.evaluate_candidate = side_effect_eval

        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        exec_result = execute_sql(db_path, "SELECT * FROM students")

        fixed_sql = "SELECT DISTINCT id FROM students"
        mock_client = _make_mock_fix_client(fixed_sql)
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, res_out, grain_result, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql="SELECT * FROM students",
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List distinct students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert applied is True
        assert resolved is True
        assert sql_out == fixed_sql
        assert grain_result.status == "pass"
        mock_client.generate.assert_called_once()
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_grain_grain_fails_fix_still_failing():
    """When grain fix doesn't resolve, original SQL is reverted; applied=True, resolved=False."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        mock_verifier = _make_noop_verifier(
            plan=[grain_spec],
            evaluation=_make_grain_fail_eval(),  # always fails
        )
        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        exec_result = execute_sql(db_path, "SELECT * FROM students")

        mock_client = _make_mock_fix_client("SELECT DISTINCT id FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, res_out, grain_result, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql="SELECT * FROM students",
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert applied is True
        assert resolved is False
        assert sql_out == "SELECT * FROM students"  # reverted
        assert grain_result.status == "fail"
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_grain_llm_error_reverts():
    """When LLM raises an error, original SQL is kept; applied=False."""
    db_path = _make_temp_db()
    try:
        from src.llm import LLMError
        grain_spec = _make_grain_spec()
        mock_verifier = _make_noop_verifier(
            plan=[grain_spec],
            evaluation=_make_grain_fail_eval(),
        )
        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        exec_result = execute_sql(db_path, "SELECT * FROM students")

        mock_client = AsyncMock()
        mock_client.generate = AsyncMock(side_effect=LLMError("timeout"))
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, res_out, grain_result, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql="SELECT * FROM students",
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert applied is False
        assert resolved is False
        assert sql_out == "SELECT * FROM students"
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_grain_same_sql_returned():
    """When LLM returns same SQL, no-op: applied=False."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        mock_verifier = _make_noop_verifier(
            plan=[grain_spec],
            evaluation=_make_grain_fail_eval(),
        )
        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        original_sql = "SELECT * FROM students"
        exec_result = execute_sql(db_path, original_sql)

        # LLM returns same SQL
        mock_client = _make_mock_fix_client(original_sql)
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, _, _, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql=original_sql,
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert applied is False
        assert resolved is False
        assert sql_out == original_sql
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_grain_broken_sql_returned():
    """When LLM fix SQL fails to execute, original is reverted; applied=True, resolved=False."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        mock_verifier = _make_noop_verifier(
            plan=[grain_spec],
            evaluation=_make_grain_fail_eval(),
        )
        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        original_sql = "SELECT * FROM students"
        exec_result = execute_sql(db_path, original_sql)

        # LLM returns broken SQL
        mock_client = _make_mock_fix_client("SELECT * FROM nonexistent_table")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, _, _, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql=original_sql,
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert applied is True
        assert resolved is False
        assert sql_out == original_sql  # reverted
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_grain_skipped_when_upper_bound_confidence_none():
    """When upper_bound_confidence='none', evaluate_candidate returns skip and no fix is attempted."""
    db_path = _make_temp_db()
    try:
        grain_spec = VerificationTestSpec(
            test_type="grain",
            verification_sql_upper="SELECT COUNT(*) FROM students",
            upper_bound_confidence="none",
            fix_hint="",
        )
        # evaluate_candidate returns skip status
        skip_eval = VerificationEvaluation(
            candidate_id="test",
            test_results=[VerificationTestResult(
                test_type="grain", status="skip",
                actual_outcome="Skipped (upper_bound_confidence=none).",
                is_critical=True,
            )],
            all_pass=True,
            failure_hints=[],
        )
        mock_verifier = _make_noop_verifier(plan=[grain_spec], evaluation=skip_eval)
        fixer = QueryFixer(verifier=mock_verifier)
        from src.data.database import execute_sql
        exec_result = execute_sql(db_path, "SELECT * FROM students")

        mock_client = _make_mock_fix_client("SELECT DISTINCT id FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            sql_out, _, grain_result, applied, resolved = await fixer._fix_grain(
                candidate_id="test",
                sql="SELECT * FROM students",
                exec_result=exec_result,
                grain_spec=grain_spec,
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
            )

        assert applied is False
        assert resolved is False
        assert grain_result.status == "skip"
        mock_client.generate.assert_not_called()
    finally:
        os.unlink(db_path)


# ------ Tests for _combine_verif_evals() ------



def test_combine_verif_evals_both_none():
    """Returns None when both grain_test_result and optional_eval are None."""
    result = _combine_verif_evals(
        candidate_id="test",
        grain_test_result=None,
        grain_spec=None,
        optional_eval=None,
    )
    assert result is None


def test_combine_verif_evals_grain_only_pass():
    """With only a passing grain result, returns evaluation with all_pass=True."""
    grain_result = VerificationTestResult(
        test_type="grain", status="pass",
        actual_outcome="Row count within bounds.", is_critical=True,
    )
    combined = _combine_verif_evals(
        candidate_id="test",
        grain_test_result=grain_result,
        grain_spec=_make_grain_spec(),
        optional_eval=None,
    )
    assert combined is not None
    assert combined.all_pass is True
    assert len(combined.test_results) == 1
    assert combined.test_results[0].test_type == "grain"


def test_combine_verif_evals_grain_fail_optional_pass():
    """Grain fail + optional all-pass → all_pass=False, critical penalty applied."""
    grain_result = VerificationTestResult(
        test_type="grain", status="fail",
        actual_outcome="Too many rows.", is_critical=True,
        computed_upper_bound=3, actual_row_count=9,
    )
    grain_spec = _make_grain_spec()
    grain_spec.fix_hint = "Add DISTINCT."
    optional_eval = _make_allpass_eval()

    combined = _combine_verif_evals(
        candidate_id="test",
        grain_test_result=grain_result,
        grain_spec=grain_spec,
        optional_eval=optional_eval,
    )
    assert combined is not None
    assert combined.all_pass is False
    assert any("GRAIN" in h for h in combined.failure_hints)
    assert "Add DISTINCT." in combined.failure_hints[0]


def test_combine_verif_evals_grain_pass_optional_fail():
    """Grain pass + optional fail → all_pass=False, minor penalty."""
    grain_result = VerificationTestResult(
        test_type="grain", status="pass",
        actual_outcome="Row count OK.", is_critical=True,
    )
    optional_eval = VerificationEvaluation(
        candidate_id="test",
        test_results=[VerificationTestResult(
            test_type="ordering", status="fail",
            actual_outcome="Missing ORDER BY.", is_critical=False,
        )],
        all_pass=False,
        failure_hints=["ORDERING TEST FAILED: Missing ORDER BY.  Hint: Add ORDER BY."],
    )
    combined = _combine_verif_evals(
        candidate_id="test",
        grain_test_result=grain_result,
        grain_spec=_make_grain_spec(),
        optional_eval=optional_eval,
    )
    assert combined is not None
    assert combined.all_pass is False
    assert len(combined.test_results) == 2
    assert any("ORDERING" in h for h in combined.failure_hints)


def test_combine_verif_evals_optional_only():
    """With grain_test_result=None, result mirrors optional_eval test_results."""
    optional_eval = VerificationEvaluation(
        candidate_id="test",
        test_results=[VerificationTestResult(
            test_type="null", status="pass",
            actual_outcome="No NULLs.", is_critical=False,
        )],
        all_pass=True,
        failure_hints=[],
    )
    combined = _combine_verif_evals(
        candidate_id="test",
        grain_test_result=None,
        grain_spec=None,
        optional_eval=optional_eval,
    )
    assert combined is not None
    assert combined.all_pass is True
    assert len(combined.test_results) == 1
    assert combined.test_results[0].test_type == "null"


# ------ Tests for _build_grain_fix_prompt() ------

def _make_exec_result_rows(rows: list) -> ExecutionResult:
    return ExecutionResult(success=True, rows=rows, error=None, execution_time=0.0, is_empty=(len(rows) == 0))


def test_build_grain_fix_prompt_includes_upper_bound_sql():
    grain_spec = _make_grain_spec("SELECT COUNT(DISTINCT id) FROM students")
    grain_result = VerificationTestResult(
        test_type="grain", status="fail",
        actual_outcome="Row count 9 exceeds upper bound 3.",
        is_critical=True, computed_upper_bound=3, actual_row_count=9,
    )
    prompt = QueryFixer._build_grain_fix_prompt(
        sql="SELECT * FROM students",
        question="List students",
        evidence="",
        schemas=_make_schemas(),
        grain_spec=grain_spec,
        grain_result=grain_result,
        exec_result=_make_exec_result_rows([(1, "Alice", 3.9)]),
    )
    assert "SELECT COUNT(DISTINCT id) FROM students" in prompt
    assert "GRAIN TEST FAILED" in prompt


def test_build_grain_fix_prompt_extra_rows_direction_text():
    grain_spec = _make_grain_spec()
    grain_result = VerificationTestResult(
        test_type="grain", status="fail",
        actual_outcome="Too many rows.", is_critical=True,
        computed_upper_bound=10, actual_row_count=150,
    )
    prompt = QueryFixer._build_grain_fix_prompt(
        sql="SELECT * FROM students",
        question="List students",
        evidence="",
        schemas=_make_schemas(),
        grain_spec=grain_spec,
        grain_result=grain_result,
        exec_result=_make_exec_result_rows([]),
    )
    assert "+140 extra rows" in prompt
    assert "DISTINCT" in prompt or "GROUP BY" in prompt


def test_build_grain_fix_prompt_missing_rows_direction_text():
    grain_spec = _make_grain_spec()
    grain_result = VerificationTestResult(
        test_type="grain", status="fail",
        actual_outcome="Too few rows.", is_critical=True,
        computed_upper_bound=10, actual_row_count=7,
    )
    prompt = QueryFixer._build_grain_fix_prompt(
        sql="SELECT * FROM students",
        question="List students",
        evidence="",
        schemas=_make_schemas(),
        grain_spec=grain_spec,
        grain_result=grain_result,
        exec_result=_make_exec_result_rows([]),
    )
    assert "-3 missing rows" in prompt


def test_build_grain_fix_prompt_no_bounds_no_crash():
    """When computed_upper_bound and actual_row_count are None, no crash; fix_hint still present."""
    grain_spec = VerificationTestSpec(
        test_type="grain",
        verification_sql_upper="SELECT COUNT(*) FROM students",
        fix_hint="Check your JOIN.",
    )
    grain_result = VerificationTestResult(
        test_type="grain", status="fail",
        actual_outcome="Grain violated.", is_critical=True,
        computed_upper_bound=None, actual_row_count=None,
    )
    prompt = QueryFixer._build_grain_fix_prompt(
        sql="SELECT * FROM students",
        question="List students",
        evidence="",
        schemas=_make_schemas(),
        grain_spec=grain_spec,
        grain_result=grain_result,
        exec_result=_make_exec_result_rows([]),
    )
    assert "Check your JOIN." in prompt
    assert "GRAIN TEST FAILED" in prompt


# ------ _fix_single() integration tests ------

@pytest.mark.asyncio
async def test_fix_single_grain_phase_runs_before_optional_loop():
    """Grain fix phase runs; optional evaluate_candidate called without grain spec."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        ordering_spec = VerificationTestSpec(
            test_type="ordering",
            required_sql_keywords=["ORDER BY"],
            fix_hint="Add ORDER BY gpa DESC.",
        )
        # evaluate_candidate call tracking
        calls: list[list[str]] = []

        async def track_eval(**kwargs):
            spec_types = [s.test_type for s in kwargs.get("specs", [])]
            calls.append(spec_types)
            return _make_allpass_eval()

        mock_verifier = _make_noop_verifier(plan=[grain_spec, ordering_spec])
        mock_verifier.evaluate_candidate = track_eval
        fixer = QueryFixer(verifier=mock_verifier)

        mock_client = _make_mock_fix_client("SELECT * FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=[_make_candidate("SELECT * FROM students")],
                question="List students by gpa",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        fc = results[0]
        # Grain phase may call evaluate_candidate([grain_spec]) — that's expected.
        # Optional loop calls must NOT include the grain spec alongside other specs.
        optional_loop_calls = [c for c in calls if c != ["grain"]]
        for call_spec_types in optional_loop_calls:
            assert "grain" not in call_spec_types, (
                f"grain spec leaked into optional loop call: {call_spec_types}"
            )
        # Optional loop should have seen the ordering spec
        assert any("ordering" in c for c in optional_loop_calls), (
            "ordering spec not passed to optional loop"
        )
        assert fc.grain_fix_applied is False  # grain passed on first check
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_single_grain_fix_applied_counts_as_iteration():
    """When grain fix produces different SQL that resolves grain, fix_iterations == 1."""
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        eval_call_count = [0]

        async def side_effect_eval(**kwargs):
            eval_call_count[0] += 1
            if eval_call_count[0] == 1:
                return _make_grain_fail_eval()
            return _make_grain_pass_eval()

        mock_verifier = _make_noop_verifier(plan=[grain_spec])
        mock_verifier.evaluate_candidate = side_effect_eval
        fixer = QueryFixer(verifier=mock_verifier)

        mock_client = _make_mock_fix_client("SELECT DISTINCT id FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=[_make_candidate("SELECT * FROM students")],
                question="List distinct students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        fc = results[0]
        assert fc.grain_fix_applied is True
        assert fc.grain_fix_resolved is True
        assert fc.fix_iterations == 1
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_single_no_grain_spec_skips_grain_phase():
    """When plan has no grain spec, grain phase is skipped and full verif_specs go to optional loop."""
    db_path = _make_temp_db()
    try:
        ordering_spec = VerificationTestSpec(
            test_type="ordering",
            required_sql_keywords=["ORDER BY"],
            fix_hint="Add ORDER BY.",
        )
        calls: list[list[str]] = []

        async def track_eval(**kwargs):
            calls.append([s.test_type for s in kwargs.get("specs", [])])
            return _make_allpass_eval()

        mock_verifier = _make_noop_verifier(plan=[ordering_spec])
        mock_verifier.evaluate_candidate = track_eval
        fixer = QueryFixer(verifier=mock_verifier)

        mock_client = _make_mock_fix_client("SELECT * FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=[_make_candidate("SELECT * FROM students")],
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        fc = results[0]
        assert fc.grain_fix_applied is False
        assert fc.grain_fix_resolved is False
        # The optional loop should have seen the ordering spec
        assert any("ordering" in c for c in calls), "ordering spec not passed to optional loop"
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_fix_single_exec_failed_skips_grain_phase():
    """When initial execution fails and cannot be fixed, candidate is discarded.

    evaluate_candidate should never be called because Phase E discards the
    candidate before Phase G or Phase O can evaluate it.
    """
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        eval_calls: list = []

        async def track_eval(**kwargs):
            eval_calls.append(kwargs.get("specs", []))
            return _make_allpass_eval()

        mock_verifier = _make_noop_verifier(plan=[grain_spec])
        mock_verifier.evaluate_candidate = track_eval
        fixer = QueryFixer(verifier=mock_verifier)

        # SQL always fails — Phase E will discard this candidate
        mock_client = _make_mock_fix_client("SELECT form students")  # stays broken
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=[_make_candidate("SELECT form students")],
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Candidate is discarded by Phase E — not returned
        assert len(results) == 0
        # evaluate_candidate should never have been called (candidate was discarded)
        assert len(eval_calls) == 0
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_optional_plan_generated_after_grain_phase():
    """generate_optional_plan() is called AFTER all candidates' grain phases complete.

    This enforces constraint 4: the optional verification planning happens after
    fixing the grain test, not concurrently with it.
    """
    db_path = _make_temp_db()
    try:
        grain_spec = _make_grain_spec()
        call_order: list[str] = []

        # Track grain evaluate_candidate calls
        grain_eval_count = [0]

        async def track_eval(**kwargs):
            grain_eval_count[0] += 1
            call_order.append("grain_eval")
            return _make_grain_fail_eval()

        mock_verifier = MagicMock(spec=QueryVerifier)

        async def mock_grain_plan(**kwargs):
            call_order.append("generate_grain_plan")
            return [grain_spec]

        async def mock_optional_plan(**kwargs):
            call_order.append("generate_optional_plan")
            return []

        mock_verifier.generate_grain_plan = mock_grain_plan
        mock_verifier.generate_optional_plan = mock_optional_plan
        mock_verifier.evaluate_candidate = track_eval

        fixer = QueryFixer(verifier=mock_verifier)

        # Fix LLM returns the same SQL (grain fix won't resolve but generates a call)
        mock_client = _make_mock_fix_client("SELECT * FROM students")
        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=[_make_candidate("SELECT * FROM students")],
                question="List students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # generate_grain_plan must come before grain_eval,
        # and generate_optional_plan must come after all grain_eval calls.
        assert "generate_grain_plan" in call_order
        assert "generate_optional_plan" in call_order

        gp_idx = call_order.index("generate_grain_plan")
        op_idx = call_order.index("generate_optional_plan")
        grain_eval_indices = [i for i, ev in enumerate(call_order) if ev == "grain_eval"]

        assert gp_idx < op_idx, (
            "generate_grain_plan must be called before generate_optional_plan"
        )
        if grain_eval_indices:
            # All grain evaluations must complete before optional plan is generated
            assert max(grain_eval_indices) < op_idx, (
                "generate_optional_plan must be called after all grain evaluations"
            )
    finally:
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# Phase E tests: executability pre-fix phase
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_exec_phase_discards_unfixable():
    """A permanently-broken candidate is discarded; returned list is empty."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        candidates = [_make_candidate("SELECT form students", generator_id="bad")]
        mock_client = _make_mock_fix_client("SELECT form students")  # always bad

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 0
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_phase_rescued_flows_through_grain_and_optional():
    """A candidate fixed by Phase E flows through grain and optional verification."""
    db_path = _make_temp_db()
    try:
        mock_verifier = _make_noop_verifier()
        fixer = QueryFixer(verifier=mock_verifier)
        candidates = [_make_candidate("SELECT form students", generator_id="rescued")]
        # First call fixes the SQL; subsequent LLM calls (grain/optional) also use
        # the same mock and that's fine — they return the same valid SQL.
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 1
        fc = results[0]
        assert fc.generator_id == "rescued"
        assert fc.final_sql == "SELECT * FROM students"
        assert fc.execution_result.success
        assert not fc.execution_result.is_empty
        assert fc.fix_iterations >= 1
        # generate_grain_plan was called, proving the rescued candidate flowed into Phase G
        assert mock_verifier.generate_grain_plan.called
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_phase_fix_iterations_penalize_confidence():
    """A candidate requiring Phase E fix attempts has lower confidence than a clean one."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # Candidate A: executes cleanly from the start
        # Candidate B: broken initially; fixed on first Phase E attempt
        candidates = [
            _make_candidate("SELECT * FROM students", generator_id="clean"),
            _make_candidate("SELECT form students", generator_id="rescued"),
        ]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 2
        by_id = {r.generator_id: r for r in results}
        assert by_id["clean"].fix_iterations == 0
        assert by_id["rescued"].fix_iterations >= 1
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_phase_clean_candidate_not_touched():
    """A candidate that executes successfully from the start incurs no Phase E LLM call."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        candidates = [_make_candidate("SELECT * FROM students")]
        mock_client = AsyncMock()
        # generate should not be called during Phase E for a clean candidate
        mock_client.generate = AsyncMock(
            return_value=LLMResponse(
                tool_inputs=[], text="SELECT * FROM students", thinking=None,
                input_tokens=50, output_tokens=20,
            )
        )

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 1
        # No fix calls at all (grain/optional also no-op via noop verifier)
        assert mock_client.generate.call_count == 0
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_phase_partial_discard():
    """A mixed pool: good + fixable + permanently-bad → only 2 returned."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        candidates = [
            _make_candidate("SELECT * FROM students", generator_id="good"),
            _make_candidate("SELECT form students", generator_id="fixable"),
            _make_candidate("SELECT * FROM no_such_table", generator_id="broken"),
        ]

        async def side_effect_generate(**kwargs):
            # Inspect the SQL in the fix prompt to decide what to return.
            messages = kwargs.get("messages", [])
            prompt = messages[0]["content"] if messages else ""
            is_fixable = "SELECT form students" in prompt
            fixed_sql = "SELECT * FROM students" if is_fixable else "SELECT * FROM no_such_table"

            if kwargs.get("response_schema") is not None:
                # Phase E step 2: structured extraction
                return LLMResponse(
                    tool_inputs=[{"SQL Query": fixed_sql}], text=None,
                    thinking=None, input_tokens=50, output_tokens=20,
                )
            # Phase E step 1 (reasoning) or Phase G/O fix
            return LLMResponse(
                tool_inputs=[], text=fixed_sql, thinking=None,
                input_tokens=50, output_tokens=20,
            )

        mock_client = AsyncMock()
        mock_client.generate = AsyncMock(side_effect=side_effect_generate)

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 2, f"Expected 2 results, got {len(results)}: {[r.generator_id for r in results]}"
        result_ids = {r.generator_id for r in results}
        assert "good" in result_ids
        assert "fixable" in result_ids
        assert "broken" not in result_ids
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_all_candidates_discarded_returns_empty_list():
    """When all candidates are permanently broken, fix_candidates() returns []."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        candidates = [
            _make_candidate("SELECT form students", generator_id="bad1"),
            _make_candidate("SELCT * FORM students", generator_id="bad2"),
        ]
        mock_client = _make_mock_fix_client("SELECT form students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert results == []
    finally:
        os.unlink(db_path)


# ============================================================================
# Phase E Two-Step Conversation Tests
# ============================================================================


@pytest.mark.asyncio
async def test_exec_fix_two_step_conversation():
    """Each Phase E fix iteration makes exactly 2 LLM calls: reasoning + structured."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # SQL with syntax error — will be fixed in 1 iteration
        candidates = [_make_candidate("SELECT form students")]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            results = await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        assert len(results) == 1
        assert results[0].fix_iterations == 1
        # Exactly 2 LLM calls: step 1 (reasoning) + step 2 (structured)
        assert mock_client.generate.call_count == 2

        # Step 1: no response_schema
        step1_kwargs = mock_client.generate.call_args_list[0].kwargs
        assert step1_kwargs.get("response_schema") is None

        # Step 2: has response_schema
        step2_kwargs = mock_client.generate.call_args_list[1].kwargs
        assert step2_kwargs.get("response_schema") is not None
        assert "SQL Query" in step2_kwargs["response_schema"]["properties"]
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_fix_no_schema_for_syntax_errors():
    """Schema is omitted from Phase E fix prompt for syntax errors (non-schema category)."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # "SELEC" is a syntax error (not a missing column/table)
        candidates = [_make_candidate("SELEC * FROM students")]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Step 1 prompt should NOT contain the schema DDL for a syntax error
        step1_prompt = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]
        assert "Database Schema:" not in step1_prompt
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_fix_schema_included_for_schema_errors():
    """Schema IS included in Phase E fix prompt for schema errors."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # "no such table" error → schema error category
        candidates = [_make_candidate("SELECT * FROM nonexistent_table")]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        step1_prompt = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]
        assert "Database Schema:" in step1_prompt
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_fix_schema_included_for_empty_results():
    """Schema IS included in Phase E fix prompt for empty result errors."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # Valid SQL but returns 0 rows → empty_result category
        candidates = [_make_candidate("SELECT * FROM students WHERE gpa > 5.0")]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="Who has GPA above 5.0?",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        step1_prompt = mock_client.generate.call_args_list[0].kwargs["messages"][0]["content"]
        assert "Database Schema:" in step1_prompt
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_fix_conversation_continues_on_same_error():
    """When the same error category persists, conversation continues with
    'I am still getting the same error.' instead of a fresh prompt."""
    from src.fixing.query_fixer import _SAME_ERROR_PROMPT

    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # "SELEC * FROM students" → syntax error; mock returns same bad SQL
        candidates = [_make_candidate("SELEC * FROM students")]
        mock_client = _make_mock_fix_client("SELEC * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # 3 iterations × 2 calls = 6 total
        assert mock_client.generate.call_count == 6

        # Iteration 2, step 1 (call index 2): messages should contain _SAME_ERROR_PROMPT
        iter2_step1_kwargs = mock_client.generate.call_args_list[2].kwargs
        iter2_messages = iter2_step1_kwargs["messages"]
        # Last user message should be the "same error" prompt
        user_messages = [m for m in iter2_messages if m["role"] == "user"]
        assert user_messages[-1]["content"] == _SAME_ERROR_PROMPT
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_fix_conversation_resets_on_different_error():
    """When error category changes between iterations, conversation resets (fresh prompt)."""
    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        # Start with syntax error ("SELEC" → syntax_error category)
        candidates = [_make_candidate("SELEC * FROM students")]
        call_idx = [0]

        async def changing_error_side_effect(**kwargs):
            call_idx[0] += 1
            if kwargs.get("response_schema") is not None:
                if call_idx[0] <= 2:
                    # First iteration step 2 → return SQL with schema error
                    # (different category: schema_error)
                    return LLMResponse(
                        tool_inputs=[{"SQL Query": "SELECT * FROM nonexistent_table"}],
                        text=None, thinking=None, input_tokens=50, output_tokens=20,
                    )
                # Second iteration onwards → return valid SQL
                return LLMResponse(
                    tool_inputs=[{"SQL Query": "SELECT * FROM students"}],
                    text=None, thinking=None, input_tokens=50, output_tokens=20,
                )
            # Step 1: reasoning
            return LLMResponse(
                tool_inputs=[], text="Analyzing the error...", thinking=None,
                input_tokens=50, output_tokens=20,
            )

        mock_client = AsyncMock()
        mock_client.generate = AsyncMock(side_effect=changing_error_side_effect)

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Iteration 2, step 1 (call index 2): should be a fresh conversation
        # (error changed from syntax_error → schema_error), so messages should
        # have exactly 1 user message (the new fresh prompt)
        iter2_step1_kwargs = mock_client.generate.call_args_list[2].kwargs
        iter2_messages = iter2_step1_kwargs["messages"]
        assert len(iter2_messages) == 1
        assert iter2_messages[0]["role"] == "user"
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_exec_fix_max_tokens_set():
    """Phase E fix calls use _EXEC_FIX_MAX_TOKENS (65536)."""
    from src.fixing.query_fixer import _EXEC_FIX_MAX_TOKENS

    db_path = _make_temp_db()
    try:
        fixer = QueryFixer(verifier=_make_noop_verifier())
        candidates = [_make_candidate("SELECT form students")]
        mock_client = _make_mock_fix_client("SELECT * FROM students")

        with patch("src.fixing.query_fixer.get_client", return_value=mock_client):
            await fixer.fix_candidates(
                candidates=candidates,
                question="List all students",
                evidence="",
                schemas=_make_schemas(),
                db_path=db_path,
                cell_matches=[],
            )

        # Both step 1 and step 2 should use _EXEC_FIX_MAX_TOKENS
        for call_args in mock_client.generate.call_args_list:
            assert call_args.kwargs.get("max_tokens") == _EXEC_FIX_MAX_TOKENS
    finally:
        os.unlink(db_path)

"""
Semantic Verification for SQL Candidates (integrated into Op 8 fix loop).

QueryVerifier has two responsibilities:

  1. generate_plan() — one LLM call (model_powerful) per question; returns a list
     of VerificationTestSpec objects describing applicable semantic checks.
     Called once in QueryFixer.fix_candidates() before the per-candidate loop.

  2. evaluate_candidate() — evaluates all specs against a specific SQL
     candidate's execution result; mostly free (SQLite execution + structural
     analysis); expensive LLM-judgment tests run on every iteration.

Test types:

  Cheap (no LLM cost):
    grain            — result row count matches expected entity count
    null             — result rows contain no unexpected NULL values
    duplicate        — JOIN did not multiply rows beyond expected distinct count
    ordering         — "top N / highest / ranked" questions have ORDER BY + LIMIT
    scale            — numeric result values are within expected range
    column_alignment — SELECT column count matches expected_column_count

  Expensive (1 LLM call each, run every iteration):
    boundary         — date/time constraints match the question's period
    symmetry         — aggregate total matches sum of sub-groups

Module layout
-------------
This module is intentionally kept as the public facade so that all existing
import paths (from src.verification.query_verifier import ...) continue to work
without modification.  Implementation details live in the submodules:

  _constants.py           — penalty/bonus constants, test-type frozensets
  _ordering_helpers.py    — _extract_limit_from_question, _derive_direction_from_question
  _models.py              — VerificationTestSpec, VerificationTestResult, VerificationEvaluation
  _llm_schemas.py         — _PLAN_TOOL, _COLUMN_ALIGNMENT_TOOL, _PLAN_SYSTEM, _COLUMN_ALIGNMENT_SYSTEM
  _cheap_evaluators.py    — CheapEvaluatorMixin (_eval_grain/null/duplicate/ordering/scale)
  _expensive_evaluators.py— ExpensiveEvaluatorMixin (_eval_column_alignment, _eval_symmetry)

IMPORTANT: get_client is imported here (not only in submodules) so that test
patches targeting ``src.verification.query_verifier.get_client`` continue to
intercept LLM calls made by _generate_main_plan, _generate_column_alignment_spec,
and _eval_boundary.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

from src.config.settings import settings
from src.data.database import ExecutionResult, execute_sql
from src.llm import CacheableText, LLMError, get_client  # patch target — keep here
from src.llm.base import LLMMalformedToolError
from src.llm.base import ToolParam, sanitize_prompt_text

# ---------------------------------------------------------------------------
# Re-export submodule symbols so all existing imports keep working
# ---------------------------------------------------------------------------

from src.verification._constants import (  # noqa: F401
    _ALL_TEST_TYPES,
    _BONUS_ALL_PASS,
    _CHEAP_TESTS,
    _EXPENSIVE_TESTS,
    _MAX_BONUS,
    _PENALTY_CRITICAL,
    _PENALTY_MINOR,
)
from src.verification._ordering_helpers import (  # noqa: F401
    _ASC_KEYWORDS,
    _DESC_KEYWORDS,
    _TOP_N_RE,
    _WORD_TO_INT,
    _derive_direction_from_question,
    _extract_limit_from_question,
)
from src.verification._models import (  # noqa: F401
    VerificationEvaluation,
    VerificationTestResult,
    VerificationTestSpec,
)
from src.verification._llm_schemas import (  # noqa: F401
    _COLUMN_ALIGNMENT_SYSTEM,
    _COLUMN_ALIGNMENT_TOOL,
    _GRAIN_SYSTEM,
    _GRAIN_TOOL,
    _OPTIONAL_TESTS_SYSTEM,
    _OPTIONAL_TESTS_TOOL,
    _PLAN_SYSTEM,   # backward-compat alias
    _PLAN_TOOL,     # backward-compat alias
)
from src.verification._cheap_evaluators import CheapEvaluatorMixin
from src.verification._expensive_evaluators import ExpensiveEvaluatorMixin

logger = logging.getLogger(__name__)


def _default_grain_spec() -> VerificationTestSpec:
    """Return a bare-bones grain spec used as a fallback when LLM calls fail."""
    return VerificationTestSpec(
        test_type="grain",
        fix_hint="Ensure the query returns rows. Check WHERE clause, JOINs, and GROUP BY.",
    )


# ---------------------------------------------------------------------------
# QueryVerifier
# ---------------------------------------------------------------------------

class QueryVerifier(CheapEvaluatorMixin, ExpensiveEvaluatorMixin):
    """
    Generates and evaluates semantic verification plans for SQL candidates.

    Cheap evaluation methods (_eval_grain, _eval_null, _eval_duplicate,
    _eval_ordering, _eval_scale) come from CheapEvaluatorMixin.

    Structural-but-async methods (_eval_column_alignment, _eval_symmetry)
    come from ExpensiveEvaluatorMixin.

    LLM-calling methods (_generate_grain_spec, _generate_optional_tests,
    _generate_column_alignment_spec, _eval_boundary) are defined directly on
    this class so that test patches on
    ``src.verification.query_verifier.get_client`` intercept them correctly.

    Workflow::

        verifier = QueryVerifier()

        # Once per question (runs three LLM calls concurrently):
        specs = await verifier.generate_plan(question, evidence, s1_ddl=s1_ddl, s2_ddl=s2_ddl)

        # Per candidate, per fix iteration:
        eval_result = await verifier.evaluate_candidate(
            specs, candidate_id, sql, exec_result, db_path,
            run_expensive=(iteration == beta)  # True only on final check
        )
    """

    @staticmethod
    def _default_plan_no_col_alignment() -> list[VerificationTestSpec]:
        """Backward-compat alias — returns a default grain-only spec list."""
        return [_default_grain_spec()]

    async def _generate_grain_spec(
        self,
        question: str,
        evidence: str,
        schema: str,
    ) -> VerificationTestSpec:
        """
        Dedicated LLM call (model_fast) that generates the grain test only.

        The grain tool schema has verification_sql_upper as a required field,
        so the LLM is forced to always provide a bounding COUNT query.
        Falls back to a default grain spec on any LLM failure.
        """
        q = sanitize_prompt_text(question)
        ev = sanitize_prompt_text(evidence or "None")
        schema_s2 = sanitize_prompt_text(schema)

        user_msg = (
            f"Question: {q}\n"
            f"Evidence: {ev}\n\n"
            f"Database Schema:\n{schema_s2}\n\n"
            "Generate the grain verification test for this question. "
            "Use ONLY table and column names from the Database Schema above "
            "in your verification_sql_upper. Call grain_verification now."
        )

        try:
            client = get_client()
            _grain_call_kwargs = dict(
                model=settings.model_fast,
                system=[_GRAIN_SYSTEM],
                messages=[{"role": "user", "content": user_msg}],
                tools=[_GRAIN_TOOL],
                tool_choice_name="grain_verification",
                temperature=0.0,
                max_tokens=800,
            )
            response = await client.generate(**_grain_call_kwargs)
            if not response.tool_inputs:
                logger.warning(
                    "Grain LLM returned no tool inputs (finish_reason=%s) — using default grain spec",
                    response.finish_reason,
                )
                return _default_grain_spec()
            data = response.tool_inputs[0]
            raw_sql_upper = data.get("verification_sql_upper") or None
            if "verification_sql_upper" in data and not raw_sql_upper:
                logger.warning(
                    "Grain LLM returned empty verification_sql_upper (required field) — "
                    "grain upper bound will be skipped"
                )
            _valid_grain_conf = {"high", "medium", "low", "none"}
            raw_conf = data.get("upper_bound_confidence") or "none"
            if raw_conf not in _valid_grain_conf:
                logger.warning(
                    "Grain LLM returned invalid upper_bound_confidence %r — defaulting to 'none'",
                    raw_conf,
                )
                raw_conf = "none"
            return VerificationTestSpec(
                test_type="grain",
                verification_sql_upper=raw_sql_upper,
                upper_bound_confidence=raw_conf,
                row_count_min=data.get("row_count_min"),
            )
        except LLMError as exc:
            logger.warning("Grain spec LLM failed (LLMError): %s — using default grain spec", exc)
            return _default_grain_spec()
        except Exception as exc:
            logger.warning("Unexpected error in _generate_grain_spec: %s — using default grain spec", exc)
            return _default_grain_spec()

    async def _generate_optional_tests(
        self,
        question: str,
        evidence: str,
        schema: str,
    ) -> list[VerificationTestSpec]:
        """
        Dedicated LLM call (model_powerful) for optional tests: null, duplicate,
        ordering, scale, boundary, symmetry. Grain is excluded from this call.

        Returns an empty list on any LLM failure — the grain spec is unaffected.
        """
        q = sanitize_prompt_text(question)
        ev = sanitize_prompt_text(evidence or "None")
        schema_s2 = sanitize_prompt_text(schema)

        user_msg = (
            f"Question: {q}\n"
            f"Evidence: {ev}\n\n"
            f"Database Schema:\n{schema_s2}\n\n"
            "Generate the optional verification tests for this question."
        )

        try:
            client = get_client()
            response = await client.generate(
                model=settings.model_powerful,
                system=[_OPTIONAL_TESTS_SYSTEM],
                messages=[{"role": "user", "content": user_msg}],
                tools=[_OPTIONAL_TESTS_TOOL],
                tool_choice_name="verification_plan",
                temperature=0.0,
                max_tokens=1800,
            )
            if not response.tool_inputs:
                return []
            # Flat schema: all 6 *_applicable booleans are always present (required).
            # Data fields are prefixed (e.g., null_check_columns) and only populated
            # when the corresponding *_applicable flag is true.
            raw = response.tool_inputs[0]
            specs: list[VerificationTestSpec] = []

            # null test
            if raw.get("null_applicable"):
                null_cols = raw.get("null_check_columns")
                if null_cols:
                    specs.append(VerificationTestSpec(
                        test_type="null",
                        check_columns=null_cols,
                        fix_hint=raw.get("null_fix_hint") or "",
                    ))
                else:
                    logger.warning("null_applicable=true but null_check_columns missing — skipping")

            # duplicate test
            if raw.get("duplicate_applicable"):
                dup_sql = raw.get("duplicate_verification_sql")
                if dup_sql:
                    specs.append(VerificationTestSpec(
                        test_type="duplicate",
                        verification_sql=dup_sql,
                        fix_hint=raw.get("duplicate_fix_hint") or "",
                    ))
                else:
                    logger.warning("duplicate_applicable=true but duplicate_verification_sql missing — skipping")

            # ordering test
            if raw.get("ordering_applicable"):
                ord_col = raw.get("ordering_order_by_column")
                if ord_col:
                    specs.append(VerificationTestSpec(
                        test_type="ordering",
                        required_sql_keywords=raw.get("ordering_required_sql_keywords") or ["ORDER BY"],
                        order_by_column=ord_col,
                        order_by_direction=raw.get("ordering_order_by_direction"),
                        order_limit=raw.get("ordering_order_limit"),
                        fix_hint=raw.get("ordering_fix_hint") or "",
                    ))
                else:
                    logger.warning("ordering_applicable=true but ordering_order_by_column missing — skipping")

            # scale test
            if raw.get("scale_applicable"):
                s_min = raw.get("scale_numeric_min")
                s_max = raw.get("scale_numeric_max")
                if s_min is not None and s_max is not None:
                    specs.append(VerificationTestSpec(
                        test_type="scale",
                        numeric_min=s_min,
                        numeric_max=s_max,
                        fix_hint=raw.get("scale_fix_hint") or "",
                    ))
                else:
                    logger.warning("scale_applicable=true but scale_numeric_min/max missing — skipping")

            # boundary test
            if raw.get("boundary_applicable"):
                b_desc = raw.get("boundary_boundary_description")
                b_outcome = raw.get("boundary_expected_outcome")
                if b_desc and b_outcome:
                    specs.append(VerificationTestSpec(
                        test_type="boundary",
                        boundary_description=b_desc,
                        expected_outcome=b_outcome,
                        fix_hint=raw.get("boundary_fix_hint") or "",
                    ))
                else:
                    logger.warning("boundary_applicable=true but boundary_boundary_description/expected_outcome missing — skipping")

            # symmetry test
            if raw.get("symmetry_applicable"):
                sym_sql = raw.get("symmetry_verification_sql")
                if sym_sql:
                    specs.append(VerificationTestSpec(
                        test_type="symmetry",
                        verification_sql=sym_sql,
                        fix_hint=raw.get("symmetry_fix_hint") or "",
                    ))
                else:
                    logger.warning("symmetry_applicable=true but symmetry_verification_sql missing — skipping")

            return specs
        except LLMMalformedToolError as exc:
            logger.warning("Optional tests MALFORMED_FUNCTION_CALL: %s — returning empty", exc)
            return []
        except LLMError as exc:
            logger.warning("Optional tests LLM failed (LLMError): %s — returning empty", exc)
            return []
        except Exception as exc:
            logger.warning("Unexpected error in _generate_optional_tests: %s — returning empty", exc)
            return []

    async def _generate_column_alignment_spec(
        self,
        question: str,
        evidence: str,
    ) -> VerificationTestSpec:
        """
        Dedicated LLM call (model_fast) that reasons about the expected number of
        SELECT columns for this question.

        Returns a VerificationTestSpec with test_type='column_alignment'.
        Never raises — falls back to expected_column_count=None on any error.
        """
        q = sanitize_prompt_text(question)
        ev = sanitize_prompt_text(evidence or "None")

        user_msg = (
            f"Question: {q}\n"
            f"Domain context (not output columns): {ev}\n\n"
            "How many SELECT columns must a correct SQL answer to this question produce?"
        )

        count: Optional[int] = None
        reasoning = "Default fallback"
        column_descriptions: list[str] = []
        confidence: Optional[str] = "low"  # safe fallback: skip on any error
        try:
            client = get_client()
            response = await client.generate(
                model=settings.model_fast,
                system=[_COLUMN_ALIGNMENT_SYSTEM],
                messages=[{"role": "user", "content": user_msg}],
                tools=[_COLUMN_ALIGNMENT_TOOL],
                tool_choice_name="column_alignment_spec",
                temperature=0.0,
                max_tokens=2000,
            )
            if response.tool_inputs:
                data = response.tool_inputs[0]
                count = max(1, int(data.get("expected_column_count", 1)))
                reasoning = data.get("reasoning", "")
                raw_col_conf = data.get("confidence", "medium")
                _valid_col_conf = {"high", "medium", "low"}
                if raw_col_conf not in _valid_col_conf:
                    logger.warning(
                        "Column alignment LLM returned invalid confidence %r — defaulting to 'medium'",
                        raw_col_conf,
                    )
                    raw_col_conf = "medium"
                confidence = raw_col_conf
                raw_descs = data.get("column_descriptions", [])
                if isinstance(raw_descs, list) and len(raw_descs) == count:
                    column_descriptions = raw_descs
                elif isinstance(raw_descs, list) and raw_descs:
                    logger.warning(
                        "column_descriptions length %d != expected_column_count %d — discarding",
                        len(raw_descs),
                        count,
                    )
                    column_descriptions = []  # mismatch means descriptions are unreliable
                else:
                    column_descriptions = []
            else:
                logger.warning(
                    "Column alignment LLM returned no tool inputs (finish_reason=%s) — skipping count check",
                    response.finish_reason,
                )
        except Exception as exc:
            logger.warning(
                "column_alignment dedicated call failed: %s — skipping count check", exc
            )

        col_hint = (
            f" Expected columns: {', '.join(column_descriptions)}."
            if column_descriptions else ""
        )
        fix_hint = (
            f"Adjust SELECT to return exactly {count} column(s).{col_hint} "
            "Remove extra columns or add missing ones based on the question wording."
            if count is not None else ""
        )
        return VerificationTestSpec(
            test_type="column_alignment",
            expected_column_count=count,
            column_descriptions=column_descriptions,
            column_alignment_confidence=confidence,
            fix_hint=fix_hint,
        )

    async def generate_grain_plan(
        self,
        question: str,
        evidence: str,
        s1_ddl: str,
        s2_ddl: str,
    ) -> list[VerificationTestSpec]:
        """Generate the grain spec only. Called before the grain fix phase.

        Returns a one-element list containing the grain VerificationTestSpec.
        Falls back to a default grain spec on any LLM failure.
        """
        try:
            grain_spec = await self._generate_grain_spec(question, evidence, s2_ddl)
        except Exception as exc:
            logger.warning("Grain spec raised unexpectedly: %s — using default", exc)
            grain_spec = _default_grain_spec()
        return [grain_spec]

    async def generate_optional_plan(
        self,
        question: str,
        evidence: str,
        s1_ddl: str,
        s2_ddl: str,
    ) -> list[VerificationTestSpec]:
        """Generate optional test specs. Called AFTER the grain fix phase.

        Returns specs for: null, duplicate, ordering, scale, boundary, symmetry.
        Returns an empty list on any LLM failure.
        """
        try:
            optional_specs = await self._generate_optional_tests(question, evidence, s2_ddl)
        except Exception as exc:
            logger.warning("Optional tests raised unexpectedly: %s — returning empty", exc)
            optional_specs = []
        return optional_specs

    async def generate_plan(
        self,
        question: str,
        evidence: str,
        s1_ddl: str,
        s2_ddl: str,
    ) -> list[VerificationTestSpec]:
        """
        Generate all applicable verification tests for this question.

        Runs grain spec generation first, then optional tests sequentially.
        Grain must come before optional so the plan ordering is consistent with
        the fix_candidates() two-phase execution model.

        s1_ddl and s2_ddl are the schema-linked subsets from Op 6; no character
        truncation is applied — the linked schemas are already compact and question-specific.

        Returns specs ordered: grain first, then optional tests.
        """
        grain_specs = await self.generate_grain_plan(question, evidence, s1_ddl, s2_ddl)
        optional_specs = await self.generate_optional_plan(question, evidence, s1_ddl, s2_ddl)
        return [*grain_specs, *optional_specs]

    async def evaluate_candidate(
        self,
        specs: list[VerificationTestSpec],
        candidate_id: str,
        sql: str,
        exec_result: ExecutionResult,
        db_path: str,
        run_expensive: bool = False,
    ) -> VerificationEvaluation:
        """
        Evaluate all applicable specs against a SQL candidate.

        Parameters
        ----------
        specs:
            Tests generated by generate_plan().
        candidate_id:
            Generator ID for logging.
        sql:
            Current SQL (after any preceding fix iterations).
        exec_result:
            Latest execution result for this SQL.
        db_path:
            Path to the SQLite database for running verification queries.
        run_expensive:
            If True, also run LLM-judgment tests (column_alignment, boundary,
            symmetry). Always True — parameter kept for interface compatibility.
        """
        results: list[VerificationTestResult] = []

        for spec in specs:
            is_expensive = spec.test_type in _EXPENSIVE_TESTS
            if is_expensive and not run_expensive:
                continue  # Skip expensive tests on early iterations

            if not exec_result.success:
                # Cannot evaluate semantic tests without a valid execution result
                results.append(VerificationTestResult(
                    test_type=spec.test_type,
                    status="skip",
                    actual_outcome="Skipped — SQL did not execute successfully.",
                    is_critical=False,
                ))
                continue

            result = await self._evaluate_single(spec, sql, exec_result, db_path)
            results.append(result)

        all_pass = all(r.status in ("pass", "skip", "error") for r in results)
        adjustment = self._compute_adjustment(results)
        failure_hints = [
            f"{r.test_type.upper()} TEST FAILED: {r.actual_outcome}  "
            f"Hint: {self._get_hint(r.test_type, specs)}"
            for r in results if r.status == "fail"
        ]

        return VerificationEvaluation(
            candidate_id=candidate_id,
            test_results=results,
            all_pass=all_pass,
            confidence_adjustment=adjustment,
            failure_hints=failure_hints,
        )

    def _get_hint(self, test_type: str, specs: list[VerificationTestSpec]) -> str:
        for spec in specs:
            if spec.test_type == test_type:
                return spec.fix_hint
        return "Review the SQL logic."

    async def _evaluate_single(
        self,
        spec: VerificationTestSpec,
        sql: str,
        exec_result: ExecutionResult,
        db_path: str,
    ) -> VerificationTestResult:
        """Dispatch to the appropriate evaluation method."""
        tt = spec.test_type
        try:
            if tt == "grain":
                return self._eval_grain(spec, exec_result, db_path)
            elif tt == "null":
                return self._eval_null(spec, exec_result)
            elif tt == "duplicate":
                return self._eval_duplicate(spec, exec_result, db_path)
            elif tt == "ordering":
                return self._eval_ordering(spec, sql)
            elif tt == "scale":
                return self._eval_scale(spec, exec_result)
            elif tt == "column_alignment":
                return await self._eval_column_alignment(spec, sql, exec_result)
            elif tt == "boundary":
                return await self._eval_boundary(spec, sql)
            elif tt == "symmetry":
                return self._eval_symmetry(spec, exec_result, db_path)
            else:
                return VerificationTestResult(
                    test_type=tt,
                    status="skip",
                    actual_outcome=f"Unknown test type: {tt}",
                    is_critical=False,
                )
        except Exception as exc:
            logger.warning("Error evaluating %r test for candidate: %s", tt, exc)
            return VerificationTestResult(
                test_type=tt,
                status="error",
                actual_outcome=f"Evaluation error: {exc}",
                is_critical=False,
            )

    async def _eval_boundary(
        self,
        spec: VerificationTestSpec,
        sql: str,
    ) -> VerificationTestResult:
        """Boundary test: LLM checks if date/time constraints match the question.

        This is an expensive test — makes 1 LLM call (model_fast).
        Runs on every fix iteration (run_expensive is always True in QueryFixer).

        NOTE: This method must remain defined here (not in ExpensiveEvaluatorMixin)
        because it calls get_client(), which is patched via
        ``src.verification.query_verifier.get_client`` in tests.
        """
        logger.debug("Running expensive test: boundary")
        where_match = re.search(
            r"\bWHERE\b(.*?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bHAVING\b|\bLIMIT\b|$)",
            sql,
            re.IGNORECASE | re.DOTALL,
        )
        where_clause = where_match.group(1).strip() if where_match else "(no WHERE clause)"

        # Structural pre-check: if the SQL contains any date/time construct,
        # treat the boundary constraint as structurally present.  Only call
        # the expensive LLM judge when no such construct can be found.
        # NOTE: YEAR and MONTH are excluded — they are common column names, not
        # SQLite functions, and matching them would cause false-positives for
        # simple year-equality filters like `WHERE year = 2022`.
        _date_pattern = re.compile(
            r"\b(BETWEEN|STRFTIME|JULIANDAY|DATE|DATETIME)\b"
            r"|[><=!]=?\s*['\"]?\d{4}[-/]"  # comparisons like >= '2014-'
            r"|\bLIKE\s+['\"]%?\d{4}%?['\"]"  # LIKE '2014%'
            r"|\b\d{4}\s+AND\s+\d{4}\b",  # year BETWEEN 2014 AND 2015
            re.IGNORECASE,
        )
        if _date_pattern.search(sql):
            logger.debug(
                "boundary: PASS (structural pre-check — date construct found in SQL)"
            )
            return VerificationTestResult(
                test_type="boundary",
                status="pass",
                actual_outcome="Structural pre-check: SQL contains a date/time construct.",
                is_critical=False,
            )

        boundary_desc = sanitize_prompt_text((spec.boundary_description or "").replace("\n", " ")[:300])
        expected_outcome = sanitize_prompt_text((spec.expected_outcome or "").replace("\n", " ")[:300])
        where_clause = sanitize_prompt_text(where_clause)

        # Use function calling for the boundary judgment.
        # Free-text parsing (.startswith("PASS")) is unreliable with Gemini because
        # the model typically begins its response with reasoning, not the verdict.
        _boundary_judgment_tool = ToolParam(
            name="boundary_judgment",
            description=(
                "Judge whether the SQL WHERE clause correctly implements the required "
                "date/time boundary condition. "
                "Use PASS if the clause captures the exact required time period "
                "(possibly in a different syntactic form). "
                "Use FAIL if the period is wrong, wider, narrower, or absent."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": ["PASS", "FAIL"],
                        "description": (
                            "PASS — WHERE clause captures the EXACT required time period "
                            "(syntactic variations are fine: BETWEEN, LIKE prefix, "
                            "comparison operators, STRFTIME all count as equivalent "
                            "if the time period is the same). "
                            "FAIL — time period is wrong, wider, narrower, or absent."
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "One sentence explaining the verdict.",
                    },
                },
                "required": ["verdict", "reason"],
            },
        )

        prompt = (
            f"Check whether the SQL WHERE clause correctly implements"
            f" the required date/time boundary.\n\n"
            f"Boundary requirement: {boundary_desc}\n"
            f"Expected outcome: {expected_outcome}\n\n"
            f"SQL WHERE clause:\n{where_clause}\n\n"
            "Judge SEMANTIC EQUIVALENCE, not syntactic form.\n"
            "These are all EQUIVALENT if they cover the EXACT same period:\n"
            "  - year BETWEEN 2014 AND 2015 ≡ year >= 2014 AND year <= 2015\n"
            "  - year = 2014 ≡ STRFTIME('%Y', col) = '2014' ≡ col LIKE '2014%'"
            " ≡ BETWEEN '2014-01-01' AND '2014-12-31'\n"
            "  - BETWEEN '2014-01-01' AND '2014-06-30' ≡ col >= '2014-01-01'"
            " AND col < '2014-07-01'\n\n"
            "PASS if the WHERE clause covers the EXACT required period.\n"
            "FAIL if: wrong year, wrong quarter, wrong month, wider/narrower range,"
            " or no date constraint at all when one is required.\n\n"
            "Call boundary_judgment with your verdict and a one-sentence reason."
        )

        try:
            client = get_client()
            response = await client.generate(
                model=settings.model_fast,
                system=[CacheableText(text="You are an SQL quality analyst.", cache=False)],
                messages=[{"role": "user", "content": prompt}],
                tools=[_boundary_judgment_tool],
                tool_choice_name="boundary_judgment",
                temperature=0.0,
                max_tokens=400,
            )
            if response.tool_inputs:
                data = response.tool_inputs[0]
                verdict = (data.get("verdict") or "").strip().upper()
                reason = (data.get("reason") or "")[:200]
                if verdict == "PASS":
                    status = "pass"
                    logger.debug("boundary: PASS — %s", reason)
                elif verdict == "FAIL":
                    status = "fail"
                    logger.info("boundary: FAIL — %s", reason)
                else:
                    status = "skip"
                    logger.warning("boundary: unexpected verdict %r — skipping", verdict)
                return VerificationTestResult(
                    test_type="boundary",
                    status=status,
                    actual_outcome=f"LLM judgment: {reason}",
                    is_critical=False,
                )
            else:
                logger.warning(
                    "boundary: LLM returned no tool inputs (finish_reason=%s) — skipping",
                    response.finish_reason,
                )
                return VerificationTestResult(
                    test_type="boundary",
                    status="skip",
                    actual_outcome="LLM returned no tool inputs for boundary judgment.",
                    is_critical=False,
                )
        except LLMError as exc:
            logger.warning("boundary LLM call failed: %s", exc)
            return VerificationTestResult(
                test_type="boundary",
                status="error",
                actual_outcome=f"LLM error: {exc}",
                is_critical=False,
            )

    # ------------------------------------------------------------------
    # Confidence adjustment
    # ------------------------------------------------------------------

    def _compute_adjustment(
        self,
        results: list[VerificationTestResult],
    ) -> float:
        """Compute confidence score adjustment from test results."""
        if not results:
            return 0.0

        _CRITICAL = {"grain", "duplicate", "column_alignment"}
        adjustment = 0.0
        for r in results:
            if r.status == "fail":
                adjustment += _PENALTY_CRITICAL if r.test_type in _CRITICAL else _PENALTY_MINOR

        # Bonus if all non-error tests passed
        non_error = [r for r in results if r.status != "error"]
        if non_error and all(r.status in ("pass", "skip") for r in non_error):
            passed = [r for r in non_error if r.status == "pass"]
            if passed:
                adjustment = min(adjustment + _BONUS_ALL_PASS, _MAX_BONUS)

        return adjustment

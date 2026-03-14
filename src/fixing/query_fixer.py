"""
Op 8: Query Fixer + Semantic Verifier (integrated)

For each SQL candidate, runs a two-stage fix loop:

  Stage A — Executability: execute the SQL; categorize errors (syntax,
    schema, type, empty result).

  Stage B — Verification: if execution succeeded, evaluate the candidate
    against the question-level VerificationPlan (all tests — cheap and
    expensive — run on every iteration).

The fix LLM (model_fast) receives combined feedback from both stages,
enabling it to correct both execution errors AND semantic quality issues
in a single prompt.

Steps:
  8.1 — Generate verification plan (1 LLM call per question, shared).
  8.2 — Execute all candidates (initial pass).
  8.3 — Fix loop: up to β=3 iterations per candidate.
        Each iteration: Stage A (exec check) → Stage B (full verif check,
        including expensive LLM-judgment tests) → if both pass, done;
        else fix with combined feedback.
  8.4 — Produce FixedCandidate with verification results attached.
  8.5 — Confidence scoring + normalization across the pool.

Fix calls for independent candidates run concurrently via asyncio.gather().
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from src.config.settings import settings
from src.data.database import ExecutionResult, execute_sql
from src.generation.base_generator import SQLCandidate, clean_sql
from src.llm import CacheableText, LLMError, get_client
from src.monitoring.fallback_tracker import FallbackEvent, get_tracker
from src.verification.query_verifier import (
    QueryVerifier,
    VerificationEvaluation,
    VerificationTestResult,
    VerificationTestSpec,
    _derive_direction_from_question,
    _extract_limit_from_question,
)

if TYPE_CHECKING:
    from src.schema_linking.schema_linker import LinkedSchemas

logger = logging.getLogger(__name__)

# Maximum number of fix iterations (fix attempts) per candidate.
# The loop runs _BETA + 1 times: _BETA fix attempts + 1 final assessment.
_BETA = 3

# ---------------------------------------------------------------------------
# Error categories
# ---------------------------------------------------------------------------

_ErrorCategory = str

_ERR_SYNTAX = "syntax_error"
_ERR_SCHEMA = "schema_error"
_ERR_TYPE = "type_error"
_ERR_EMPTY = "empty_result"
_ERR_OTHER = "other_error"


def _categorize_error(
    error_message: Optional[str],
    is_empty: bool,
) -> _ErrorCategory:
    """Classify an execution error into a targeted fix category."""
    if is_empty:
        return _ERR_EMPTY
    if not error_message:
        return _ERR_OTHER
    msg_lower = error_message.lower()
    if "syntax" in msg_lower:
        return _ERR_SYNTAX
    if (
        "no such column" in msg_lower
        or "no such table" in msg_lower
        or "ambiguous column" in msg_lower
    ):
        return _ERR_SCHEMA
    if (
        "datatype mismatch" in msg_lower
        or "type mismatch" in msg_lower
        or "cannot compare" in msg_lower
    ):
        return _ERR_TYPE
    return _ERR_OTHER


def _error_instruction(
    category: _ErrorCategory,
    error_message: Optional[str],
) -> str:
    """Return a targeted fix instruction for the given error category."""
    if category == _ERR_SYNTAX:
        return f"Fix the SQL syntax error: {error_message}"
    if category == _ERR_SCHEMA:
        if error_message:
            m = re.search(r"no such column:\s*(\S+)", error_message, re.IGNORECASE)
            if m:
                return (
                    f"The column '{m.group(1)}' doesn't exist. "
                    "Check the schema and use the correct column name."
                )
            m2 = re.search(r"no such table:\s*(\S+)", error_message, re.IGNORECASE)
            if m2:
                return (
                    f"The table '{m2.group(1)}' doesn't exist. "
                    "Check the schema and use the correct table name."
                )
        return (
            f"Schema error: {error_message}. "
            "Check the schema and use the correct table/column names."
        )
    if category == _ERR_TYPE:
        return f"Fix the type mismatch error: {error_message}"
    if category == _ERR_EMPTY:
        return (
            "The query returned no rows. "
            "Review the WHERE conditions — they may be too restrictive. "
            "Or maybe you should try a different join approach."
        )
    return f"Fix the following error: {error_message}"


# ---------------------------------------------------------------------------
# FixedCandidate output dataclass
# ---------------------------------------------------------------------------

@dataclass
class FixedCandidate:
    """A SQL candidate after the two-stage fix loop has been applied."""
    original_sql: str
    final_sql: str
    generator_id: str
    fix_iterations: int                              # 0 if no fix was needed
    execution_result: ExecutionResult
    confidence_score: float                          # normalized [0, 1]
    verification_results: Optional[VerificationEvaluation] = field(
        default=None
    )
    """Semantic verification evaluation from the final fix iteration.
    None if verification was skipped (e.g. SQL never executed successfully)."""
    iteration_trace: list[dict] = field(default_factory=list)
    """Per-iteration debug data (exec + verif state, feedback sent to fixer).
    Populated only when QueryFixer is constructed with trace=True.
    Each entry corresponds to one pass through the fix loop (iteration 0…β)."""
    grain_fix_applied: bool = field(default=False)
    """LLM was called during grain pre-fix phase and produced different SQL."""
    grain_fix_resolved: bool = field(default=False)
    """Grain test moved from fail → pass after the grain fix attempt."""


# ---------------------------------------------------------------------------
# Grain phase result (internal transport between the two fix phases)
# ---------------------------------------------------------------------------

@dataclass
class _GrainPhaseResult:
    """Per-candidate result from the grain pre-fix phase."""
    sql: str
    exec_result: ExecutionResult
    grain_test_result: Optional[VerificationTestResult]
    grain_fix_applied: bool
    grain_fix_resolved: bool
    fix_iterations: int   # 0 or 1 (1 when a different SQL was produced by the grain fixer)
    iter_trace: list[dict]   # grain trace entry (populated only when trace=True)
    grain_spec: Optional[VerificationTestSpec] = None
    """The grain spec used during Phase G; forwarded to _combine_verif_evals()."""


# ---------------------------------------------------------------------------
# Exec phase result (internal transport from Phase E to Phase G)
# ---------------------------------------------------------------------------

@dataclass
class _ExecPhaseResult:
    """Per-candidate result from the executability pre-fix phase (Phase E).

    discarded: True when the candidate could not be made executable after
               all fix attempts.  fix_candidates() excludes discarded candidates
               from Phase G/O and from the final returned list.
    sql:            Final SQL after Phase E (may differ from candidate.sql).
    exec_result:    Final execution result after Phase E.
    fix_iterations: Number of exec-fix attempts consumed; carries forward into
                    Phase G/O for the confidence penalty.
    iter_trace:     Phase E trace entries (populated only when trace=True).
    """
    discarded: bool
    sql: str
    exec_result: ExecutionResult
    fix_iterations: int
    iter_trace: list[dict]


# ---------------------------------------------------------------------------
# Confidence scoring helpers
# ---------------------------------------------------------------------------

_AGG_PATTERN = re.compile(
    r"\b(COUNT|SUM|AVG|MIN|MAX|GROUP\s+BY)\b",
    re.IGNORECASE,
)


def _is_aggregation_query(sql: str) -> bool:
    return bool(_AGG_PATTERN.search(sql))


def _raw_confidence(
    execution_result: ExecutionResult,
    fix_iterations: int,
    sql: str,
    verif_eval: Optional[VerificationEvaluation] = None,
) -> float:
    """Compute the un-normalized confidence score for a single candidate.

    Rules:
      +1.0  if execution succeeded and result is non-empty
      +0.5  plausibility bonus:
              aggregation query → exactly 1 row is plausible
              non-aggregation query → 1–100 rows is plausible
      -0.5  per fix iteration needed
      +/−   verification adjustment (from VerificationEvaluation.confidence_adjustment)
       0.0  if still failing after all fix attempts
    """
    if not execution_result.success or execution_result.is_empty:
        return 0.0

    score = 1.0

    # Plausibility bonus
    n_rows = len(execution_result.rows)
    if _is_aggregation_query(sql):
        if n_rows == 1:
            score += 0.5
    else:
        if 1 <= n_rows <= 100:
            score += 0.5

    # Fix iteration penalty
    score -= 0.5 * fix_iterations

    # Verification adjustment
    if verif_eval is not None:
        score += verif_eval.confidence_adjustment

    return score


# ---------------------------------------------------------------------------
# Iteration trace helper (used only when QueryFixer(trace=True))
# ---------------------------------------------------------------------------

def _build_iter_entry(
    *,
    iteration: int,
    is_final_assessment: bool,
    sql: str,
    prev_sql: Optional[str],
    exec_result: ExecutionResult,
    verif_eval: Optional[VerificationEvaluation],
    exec_issues_sent: Optional[list[str]],
    verif_issues_sent: Optional[list[str]],
    fix_triggered: bool,
    fix_produced_different_sql: Optional[bool],
) -> dict:
    """Build one entry for FixedCandidate.iteration_trace."""
    verif_results_list: Optional[list[dict]] = None
    if verif_eval is not None:
        verif_results_list = [
            {
                "test_type": r.test_type,
                "status": r.status,
                "actual_outcome": r.actual_outcome,
                "is_critical": r.is_critical,
            }
            for r in verif_eval.test_results
        ]

    return {
        "iteration": iteration,
        "is_final_assessment": is_final_assessment,
        "sql": sql[:500] if sql else "",
        "sql_full": sql or "",          # full SQL for post-hoc oracle evaluation
        "sql_changed_from_previous": (
            (sql != prev_sql) if prev_sql is not None else False
        ),
        # Stage A
        "exec_success": exec_result.success,
        "exec_is_empty": exec_result.is_empty,
        "exec_error": exec_result.error,
        "exec_row_count": (
            len(exec_result.rows) if exec_result.success else None
        ),
        # Stage B — expensive tests (column_alignment, boundary, symmetry) run
        # on every iteration (run_expensive=True is always passed to evaluate_candidate).
        "verif_ran": verif_eval is not None,
        "verif_run_expensive": True,
        "verif_results": verif_results_list,
        "verif_all_pass": (verif_eval.all_pass if verif_eval is not None else None),
        # Fix feedback
        "exec_issues_sent": exec_issues_sent,
        "verif_issues_sent": verif_issues_sent,
        "fix_triggered": fix_triggered,
        "fix_produced_different_sql": fix_produced_different_sql,
    }


# ---------------------------------------------------------------------------
# QueryFixer class
# ---------------------------------------------------------------------------

class QueryFixer:
    """
    Operation 8: execute all candidates, verify + fix errors, score confidence.

    Usage::

        fixer = QueryFixer()
        fixed = await fixer.fix_candidates(
            candidates=candidates,
            question=question,
            evidence=evidence,
            schemas=schemas,
            db_path=db_path,
            cell_matches=cell_matches,
        )

    The verifier can be injected for testing::

        fixer = QueryFixer(verifier=mock_verifier)

    For smoke-test analysis, enable per-iteration tracing::

        fixer = QueryFixer(trace=True)
        # After fix_candidates(), inspect fc.iteration_trace and fixer.last_verif_specs
    """

    def __init__(
        self,
        verifier: Optional[QueryVerifier] = None,
        trace: bool = False,
    ) -> None:
        self._verifier = verifier if verifier is not None else QueryVerifier()
        self._trace = trace
        self.last_verif_specs: list[VerificationTestSpec] = []
        """Verification plan specs from the most recent fix_candidates() call.
        Empty list if plan generation failed or trace=False was used.
        Populated regardless of the trace flag for smoke-test access."""

    async def fix_candidates(
        self,
        candidates: list[SQLCandidate],
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
        cell_matches: list,
    ) -> list[FixedCandidate]:
        """Execute + verify + fix all candidates; return scored results.

        Three-phase architecture:

        Phase E (executability pre-fix, per-candidate):
          8.2E — Fix candidates that initially fail or return empty results.
                 Discard those that remain broken; only survivors continue.

        Phase G (grain, per-question then per-candidate):
          8.1 — Generate grain spec (one LLM call).
          8.2 — Execute all candidates (initial pass).
          8.3 — Run grain pre-fix for all surviving candidates concurrently.

        Phase O (optional tests, per-question then per-candidate):
          8.4 — Generate optional verification specs (one LLM call, AFTER grain fix).
          8.5 — Run optional fix loop for all surviving candidates concurrently.
          8.6 — Normalize confidence scores.

        The optional spec generation (8.4) intentionally runs AFTER all candidates'
        grain phases (8.3) so that the question-level plan reflects post-grain state.

        Parameters
        ----------
        candidates:
            SQL candidates from the generation step (Op 7).
        question:
            Natural-language question.
        evidence:
            Auxiliary evidence string (may be empty or None).
        schemas:
            LinkedSchemas from Op 6; S₂ DDL is used as schema context.
        db_path:
            Filesystem path to the SQLite database.
        cell_matches:
            CellMatch objects from context grounding (for fix prompt context).

        Returns
        -------
        list[FixedCandidate] — one per *surviving* candidate (candidates that
        could not be made executable by Phase E are discarded and absent from
        this list), with confidence scores normalized across the pool.
        """
        self.last_verif_specs = []

        # ------------------------------------------------------------------
        # Phase G — Grain plan + initial execution + grain pre-fix
        # ------------------------------------------------------------------

        # Step 8.1: Generate grain spec (dedicated LLM call, model_fast).
        grain_spec: Optional[VerificationTestSpec] = None
        try:
            grain_specs = await self._verifier.generate_grain_plan(
                question=question,
                evidence=evidence or "",
                s1_ddl=schemas.s1_ddl,
                s2_ddl=schemas.s2_ddl,
            )
            grain_spec = next((s for s in grain_specs if s.test_type == "grain"), None)
            if grain_spec:
                logger.debug(
                    "Grain spec generated for question %.60r (confidence=%s)",
                    question,
                    grain_spec.upper_bound_confidence,
                )
        except Exception as exc:
            logger.warning("Grain plan generation failed: %s", exc)

        # Step 8.2: Execute all candidates (initial pass).
        initial_results: list[tuple[SQLCandidate, ExecutionResult]] = []
        for cand in candidates:
            result = execute_sql(db_path, cand.sql)
            initial_results.append((cand, result))

        # ------------------------------------------------------------------
        # Phase E — Executability pre-fix
        # ------------------------------------------------------------------

        # Step 8.2E: Attempt to fix candidates that initially failed or returned
        # empty results.  Candidates that remain broken are discarded entirely.
        exec_phase_tasks = [
            self._run_exec_fix_phase(
                candidate=cand,
                initial_result=result,
                question=question,
                evidence=evidence,
                schemas=schemas,
                db_path=db_path,
                cell_matches=cell_matches,
            )
            for cand, result in initial_results
        ]
        exec_phase_outputs: list[_ExecPhaseResult] = list(
            await asyncio.gather(*exec_phase_tasks)
        )

        # Build the surviving list (pairs of original candidate + Phase E output).
        surviving: list[tuple[SQLCandidate, _ExecPhaseResult]] = [
            (cand, exec_out)
            for (cand, _), exec_out in zip(initial_results, exec_phase_outputs)
            if not exec_out.discarded
        ]

        discarded_count = len(initial_results) - len(surviving)
        if discarded_count:
            logger.info(
                "Phase E discarded %d/%d candidate(s) that could not be made executable.",
                discarded_count,
                len(initial_results),
            )

        if not surviving:
            self.last_verif_specs = [grain_spec] if grain_spec else []
            return []

        # Step 8.3: Grain pre-fix for all surviving candidates concurrently.
        grain_phase_tasks = [
            self._run_grain_phase(
                candidate=cand,
                initial_result=exec_out.exec_result,
                grain_spec=grain_spec,
                question=question,
                evidence=evidence,
                schemas=schemas,
                db_path=db_path,
                initial_sql=exec_out.sql,
                phase_e_fix_iterations=exec_out.fix_iterations,
                phase_e_iter_trace=exec_out.iter_trace,
            )
            for cand, exec_out in surviving
        ]
        grain_phase_outputs: list[_GrainPhaseResult] = list(
            await asyncio.gather(*grain_phase_tasks)
        )

        # ------------------------------------------------------------------
        # Phase O — Optional plan + optional fix loop
        # ------------------------------------------------------------------

        # Step 8.4: Generate optional specs AFTER grain fix phase completes.
        optional_specs: list[VerificationTestSpec] = []
        try:
            optional_specs = await self._verifier.generate_optional_plan(
                question=question,
                evidence=evidence or "",
                s1_ddl=schemas.s1_ddl,
                s2_ddl=schemas.s2_ddl,
            )
            if optional_specs:
                logger.debug(
                    "Optional plan: %d tests for question %.60r",
                    len(optional_specs),
                    question,
                )
        except Exception as exc:
            logger.warning("Optional plan generation failed: %s", exc)

        # Store combined spec list for smoke-test introspection.
        self.last_verif_specs = (
            ([grain_spec] if grain_spec else []) + optional_specs
        )

        # Step 8.5: Optional fix loop for all surviving candidates concurrently.
        optional_phase_tasks = [
            self._run_optional_phase(
                candidate=cand,
                grain_out=grain_out,
                optional_specs=optional_specs,
                question=question,
                evidence=evidence,
                schemas=schemas,
                db_path=db_path,
                cell_matches=cell_matches,
            )
            for (cand, _), grain_out in zip(surviving, grain_phase_outputs)
        ]
        fixed_candidates: list[FixedCandidate] = list(
            await asyncio.gather(*optional_phase_tasks)
        )

        # Step 8.6: Normalize confidence scores.
        return _normalize_confidence(fixed_candidates)

    async def _run_exec_fix_phase(
        self,
        candidate: SQLCandidate,
        initial_result: ExecutionResult,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
        cell_matches: list,
    ) -> "_ExecPhaseResult":
        """Phase E: attempt to fix a candidate that failed to execute or returned empty.

        Called for every candidate concurrently (step 8.2E of fix_candidates).

        For candidates that are already executable and non-empty this is a no-op
        (returns immediately, no LLM call).  For broken/empty candidates it runs up
        to _BETA exec-focused fix attempts.  If the candidate is still broken after
        all attempts it is marked discarded=True; the caller will exclude it from
        Phase G and Phase O and will not include it in the final returned list.

        Fix iterations consumed here carry forward through Phase G and Phase O so
        that the confidence penalty in _raw_confidence() reflects total fixing effort.
        """
        # Fast path: candidate already executes with non-empty results — nothing to do.
        if initial_result.success and not initial_result.is_empty:
            return _ExecPhaseResult(
                discarded=False,
                sql=candidate.sql,
                exec_result=initial_result,
                fix_iterations=0,
                iter_trace=[],
            )

        current_sql = candidate.sql
        current_result = initial_result
        fix_iterations = 0
        iter_trace: list[dict] = []

        for iteration in range(_BETA):
            if current_result.success and not current_result.is_empty:
                break

            category = _categorize_error(current_result.error, current_result.is_empty)
            instruction = _error_instruction(category, current_result.error)

            fix_prompt = self._build_fix_prompt(
                sql=current_sql,
                question=question,
                evidence=evidence,
                schemas=schemas,
                cell_matches=cell_matches,
                exec_issues=[instruction],
                verif_eval=None,
                verif_specs=[],
                exec_result=current_result,
            )

            try:
                client = get_client()
                response = await client.generate(
                    model=settings.model_fast,
                    system=[
                        CacheableText(
                            text="You are an expert SQL debugger.", cache=False
                        )
                    ],
                    messages=[{"role": "user", "content": fix_prompt}],
                    tools=[],
                    temperature=0.0,
                    max_tokens=1000,
                )
                fixed_sql_raw = response.text or ""
                fixed_sql = clean_sql(fixed_sql_raw)
            except LLMError as exc:
                logger.warning(
                    "Phase E fix iteration %d failed for candidate %r: %s",
                    iteration + 1,
                    candidate.generator_id,
                    exc,
                )
                break

            if not fixed_sql:
                break

            new_result = execute_sql(db_path, fixed_sql)
            prev_sql = current_sql
            fix_iterations += 1
            current_sql = fixed_sql
            current_result = new_result

            if self._trace:
                entry = _build_iter_entry(
                    iteration=iteration,
                    is_final_assessment=False,
                    sql=current_sql,
                    prev_sql=prev_sql,
                    exec_result=current_result,
                    verif_eval=None,
                    exec_issues_sent=[instruction],
                    verif_issues_sent=None,
                    fix_triggered=True,
                    fix_produced_different_sql=(current_sql != prev_sql),
                )
                entry["phase"] = "exec_fix"
                iter_trace.append(entry)

        discarded = not (current_result.success and not current_result.is_empty)
        if discarded:
            logger.debug(
                "Phase E: candidate %r discarded after %d fix attempt(s) — still broken.",
                candidate.generator_id,
                fix_iterations,
            )

        return _ExecPhaseResult(
            discarded=discarded,
            sql=current_sql,
            exec_result=current_result,
            fix_iterations=fix_iterations,
            iter_trace=iter_trace,
        )

    async def _run_grain_phase(
        self,
        candidate: SQLCandidate,
        initial_result: ExecutionResult,
        grain_spec: Optional[VerificationTestSpec],
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
        *,
        initial_sql: Optional[str] = None,
        phase_e_fix_iterations: int = 0,
        phase_e_iter_trace: Optional[list[dict]] = None,
    ) -> "_GrainPhaseResult":
        """Run the grain pre-fix phase for a single candidate.

        Called for all candidates concurrently (step 8.3 of fix_candidates).
        Returns a _GrainPhaseResult with the (possibly updated) SQL, execution
        result, and grain evaluation details — ready for _run_optional_phase().

        Parameters
        ----------
        initial_sql:
            Override starting SQL (used when Phase E fixed the candidate's SQL).
            Defaults to candidate.sql when not provided.
        phase_e_fix_iterations:
            Fix iterations consumed by Phase E; carried into the iteration count
            for confidence scoring.
        phase_e_iter_trace:
            Trace entries from Phase E; prepended to this phase's trace list.
        """
        current_sql = initial_sql if initial_sql is not None else candidate.sql
        current_result = initial_result
        grain_test_result: Optional[VerificationTestResult] = None
        grain_fix_applied = False
        grain_fix_resolved = False
        fix_iterations = phase_e_fix_iterations
        iter_trace: list[dict] = list(phase_e_iter_trace) if phase_e_iter_trace else []

        if grain_spec is not None and current_result.success and not current_result.is_empty:
            try:
                (
                    current_sql,
                    current_result,
                    grain_test_result,
                    grain_fix_applied,
                    grain_fix_resolved,
                ) = await self._fix_grain(
                    candidate_id=candidate.generator_id,
                    sql=current_sql,
                    exec_result=current_result,
                    grain_spec=grain_spec,
                    question=question,
                    evidence=evidence,
                    schemas=schemas,
                    db_path=db_path,
                )
                if grain_fix_applied:
                    fix_iterations += 1
            except Exception as exc:
                logger.warning(
                    "Grain pre-fix phase raised unexpectedly for %r: %s — skipping grain fix",
                    candidate.generator_id,
                    exc,
                )

        if self._trace:
            iter_trace.append({
                "phase": "grain",
                # Execution state — matches Phase O exec_* fields
                "exec_success": current_result.success,
                "exec_is_empty": current_result.is_empty,
                "exec_row_count": (
                    len(current_result.rows) if current_result.rows is not None else None
                ),
                "exec_error": current_result.error,
                # Verification results — same structure as Phase O verif_results
                "verif_results": (
                    [
                        {
                            "test_type": grain_test_result.test_type,
                            "status": grain_test_result.status,
                            "actual_outcome": grain_test_result.actual_outcome,
                            "is_critical": grain_test_result.is_critical,
                            "computed_upper_bound": grain_test_result.computed_upper_bound,
                            "actual_row_count": grain_test_result.actual_row_count,
                        }
                    ]
                    if grain_test_result is not None
                    else []
                ),
                "verif_all_pass": (
                    grain_test_result.status == "pass"
                    if grain_test_result is not None
                    else None  # None = grain was skipped (empty/failed exec)
                ),
                # Fix outcome
                "grain_fix_applied": grain_fix_applied,
                "grain_fix_resolved": grain_fix_resolved,
                # SQL — truncated preview + full, matches Phase O
                "sql": current_sql[:300] if current_sql else None,
                "sql_full": current_sql,
            })

        return _GrainPhaseResult(
            sql=current_sql,
            exec_result=current_result,
            grain_test_result=grain_test_result,
            grain_fix_applied=grain_fix_applied,
            grain_fix_resolved=grain_fix_resolved,
            fix_iterations=fix_iterations,
            iter_trace=iter_trace,
            grain_spec=grain_spec,
        )

    async def _run_optional_phase(
        self,
        candidate: SQLCandidate,
        grain_out: "_GrainPhaseResult",
        optional_specs: list[VerificationTestSpec],
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
        cell_matches: list,
    ) -> FixedCandidate:
        """Run the optional-test β-loop for a single candidate.

        Called for all candidates concurrently (step 8.5 of fix_candidates), after
        generate_optional_plan() has been called at the question level.

        Takes the _GrainPhaseResult from _run_grain_phase() as its starting point.
        Grain spec is intentionally NOT included in optional_specs.
        """
        current_sql = grain_out.sql
        current_result = grain_out.exec_result
        fix_iterations = grain_out.fix_iterations
        last_verif_eval: Optional[VerificationEvaluation] = None
        iter_trace: list[dict] = list(grain_out.iter_trace)  # carry over grain trace

        # ------------------------------------------------------------------
        # Optional-test fix loop (β iterations, no grain spec)
        # ------------------------------------------------------------------
        for iteration in range(_BETA + 1):
            is_final_assessment = (iteration == _BETA)
            sql_at_iter_start = current_sql

            # Stage A: Executability check
            exec_ok = current_result.success and not current_result.is_empty

            # Stage B: Optional verification check (only when execution succeeded)
            verif_eval: Optional[VerificationEvaluation] = None
            if exec_ok and optional_specs:
                try:
                    verif_eval = await self._verifier.evaluate_candidate(
                        specs=optional_specs,
                        candidate_id=candidate.generator_id,
                        sql=current_sql,
                        exec_result=current_result,
                        db_path=db_path,
                        run_expensive=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "Verification evaluation failed for %r (iter %d): %s",
                        candidate.generator_id,
                        iteration,
                        exc,
                    )
                    verif_eval = None

            verif_ok = verif_eval is None or verif_eval.all_pass
            last_verif_eval = verif_eval

            # Both stages pass → done
            if exec_ok and verif_ok:
                if self._trace:
                    iter_trace.append(_build_iter_entry(
                        iteration=iteration,
                        is_final_assessment=is_final_assessment,
                        sql=sql_at_iter_start,
                        prev_sql=iter_trace[-1].get("sql") if iter_trace else None,
                        exec_result=current_result,
                        verif_eval=verif_eval,
                        exec_issues_sent=None,
                        verif_issues_sent=None,
                        fix_triggered=False,
                        fix_produced_different_sql=None,
                    ))
                break

            # Budget exhausted → accept best result
            if is_final_assessment:
                if self._trace:
                    iter_trace.append(_build_iter_entry(
                        iteration=iteration,
                        is_final_assessment=True,
                        sql=sql_at_iter_start,
                        prev_sql=iter_trace[-1].get("sql") if iter_trace else None,
                        exec_result=current_result,
                        verif_eval=verif_eval,
                        exec_issues_sent=None,
                        verif_issues_sent=None,
                        fix_triggered=False,
                        fix_produced_different_sql=None,
                    ))
                break

            # Build combined feedback for the fix prompt
            exec_issue_lines: list[str] = []
            if not exec_ok:
                category = _categorize_error(
                    current_result.error, current_result.is_empty
                )
                instruction = _error_instruction(category, current_result.error)
                exec_issue_lines.append(instruction)

            verif_issue_lines: list[str] = []
            if verif_eval is not None and not verif_eval.all_pass:
                verif_issue_lines = verif_eval.failure_hints

            # Build and send fix prompt (optional-test context only, no grain)
            fix_prompt = self._build_fix_prompt(
                sql=current_sql,
                question=question,
                evidence=evidence,
                schemas=schemas,
                cell_matches=cell_matches,
                exec_issues=exec_issue_lines,
                verif_eval=verif_eval,
                verif_specs=optional_specs,
                exec_result=current_result,
            )

            try:
                client = get_client()
                response = await client.generate(
                    model=settings.model_fast,
                    system=[
                        CacheableText(
                            text="You are an expert SQL debugger.", cache=False
                        )
                    ],
                    messages=[{"role": "user", "content": fix_prompt}],
                    tools=[],
                    temperature=0.0,
                    max_tokens=1000,
                )
                fixed_sql_raw = response.text or ""
                fixed_sql = clean_sql(fixed_sql_raw)
            except LLMError as exc:
                logger.warning(
                    "Fix iteration %d failed for candidate %r: %s",
                    iteration + 1,
                    candidate.generator_id,
                    exc,
                )
                get_tracker().record(FallbackEvent(
                    component="query_fixer",
                    trigger="llm_error",
                    action="fix_loop_break",
                    details={
                        "candidate_id": candidate.generator_id,
                        "iteration": iteration + 1,
                        "error": str(exc),
                    },
                ))
                if self._trace:
                    iter_trace.append(_build_iter_entry(
                        iteration=iteration,
                        is_final_assessment=False,
                        sql=sql_at_iter_start,
                        prev_sql=iter_trace[-1].get("sql") if iter_trace else None,
                        exec_result=current_result,
                        verif_eval=verif_eval,
                        exec_issues_sent=exec_issue_lines,
                        verif_issues_sent=verif_issue_lines,
                        fix_triggered=True,
                        fix_produced_different_sql=None,
                    ))
                break

            if not fixed_sql:
                logger.warning(
                    "Fix iteration %d produced empty SQL for candidate %r",
                    iteration + 1,
                    candidate.generator_id,
                )
                get_tracker().record(FallbackEvent(
                    component="query_fixer",
                    trigger="empty_output",
                    action="fix_loop_break",
                    details={
                        "candidate_id": candidate.generator_id,
                        "iteration": iteration + 1,
                    },
                ))
                if self._trace:
                    iter_trace.append(_build_iter_entry(
                        iteration=iteration,
                        is_final_assessment=False,
                        sql=sql_at_iter_start,
                        prev_sql=iter_trace[-1].get("sql") if iter_trace else None,
                        exec_result=current_result,
                        verif_eval=verif_eval,
                        exec_issues_sent=exec_issue_lines,
                        verif_issues_sent=verif_issue_lines,
                        fix_triggered=True,
                        fix_produced_different_sql=None,
                    ))
                break

            if self._trace:
                iter_trace.append(_build_iter_entry(
                    iteration=iteration,
                    is_final_assessment=False,
                    sql=sql_at_iter_start,
                    prev_sql=iter_trace[-1].get("sql") if iter_trace else None,
                    exec_result=current_result,
                    verif_eval=verif_eval,
                    exec_issues_sent=exec_issue_lines,
                    verif_issues_sent=verif_issue_lines,
                    fix_triggered=True,
                    fix_produced_different_sql=(fixed_sql != sql_at_iter_start),
                ))

            new_result = execute_sql(db_path, fixed_sql)
            fix_iterations += 1
            current_sql = fixed_sql
            current_result = new_result

        # ------------------------------------------------------------------
        # Combine grain result + optional results for accurate confidence scoring
        # ------------------------------------------------------------------
        combined_eval = _combine_verif_evals(
            candidate_id=candidate.generator_id,
            grain_test_result=grain_out.grain_test_result,
            grain_spec=grain_out.grain_spec,
            optional_eval=last_verif_eval,
            verifier=self._verifier,
        )

        raw_score = _raw_confidence(
            current_result, fix_iterations, current_sql, combined_eval
        )

        return FixedCandidate(
            original_sql=candidate.sql,
            final_sql=current_sql,
            generator_id=candidate.generator_id,
            fix_iterations=fix_iterations,
            execution_result=current_result,
            confidence_score=raw_score,
            verification_results=combined_eval,
            iteration_trace=iter_trace,
            grain_fix_applied=grain_out.grain_fix_applied,
            grain_fix_resolved=grain_out.grain_fix_resolved,
        )

    @staticmethod
    def _build_grain_fix_prompt(
        sql: str,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        grain_spec: VerificationTestSpec,
        grain_result: VerificationTestResult,
        exec_result: ExecutionResult,
    ) -> str:
        """Build a focused fix prompt for a grain (row-count) test failure.

        Provides the LLM with the upper-bound SQL, upper-bound count, actual count,
        direction of the violation, a sample of result rows, and the schema — all
        the information needed to fix a specific row-count grain problem without
        distraction from optional test issues.
        """
        # Result sample (first 10 rows — more than usual to surface duplicate rows)
        row_lines: list[str] = []
        if exec_result.rows:
            sample_rows = exec_result.rows[:10]
            for i, row in enumerate(sample_rows, 1):
                row_str = f"  Row {i}: {tuple(row)}"
                if len(row_str) > 120:
                    row_str = row_str[:117] + "..."
                row_lines.append(row_str)
            if len(exec_result.rows) > 10:
                row_lines.append(f"  ... ({len(exec_result.rows)} rows total)")
        result_sample = "\n".join(row_lines) if row_lines else "  (no rows)"

        # Direction and diff text
        direction_text = ""
        if grain_result.computed_upper_bound is not None and grain_result.actual_row_count is not None:
            diff = grain_result.actual_row_count - grain_result.computed_upper_bound
            if diff > 0:
                direction_text = (
                    f"+{diff} extra rows — add DISTINCT, fix JOIN grain, or add GROUP BY"
                )
            elif diff < 0:
                direction_text = (
                    f"{diff} missing rows — check WHERE clause, JOINs, or HAVING"
                )
            else:
                direction_text = "row count matches upper bound (check lower-bound condition)"

        # Upper bound block
        upper_bound_lines: list[str] = []
        if grain_spec.verification_sql_upper:
            upper_bound_lines.append(
                f"Upper bound SQL (unconditional entity count):\n"
                f"  {grain_spec.verification_sql_upper}"
            )
        if grain_result.computed_upper_bound is not None:
            upper_bound_lines.append(
                f"Upper bound row count: {grain_result.computed_upper_bound}"
            )
        if grain_result.actual_row_count is not None:
            upper_bound_lines.append(
                f"Your query returned: {grain_result.actual_row_count} rows"
            )
        if direction_text:
            upper_bound_lines.append(f"Direction: {direction_text}")

        upper_bound_block = "\n".join(upper_bound_lines) if upper_bound_lines else ""

        fix_hint_line = f"\nFix hint: {grain_spec.fix_hint}" if grain_spec.fix_hint else ""

        return (
            "You are an expert SQL debugger. Fix the row-count grain issue in the SQL query below.\n\n"
            "Database Schema (S2):\n"
            f"{schemas.s2_ddl}\n\n"
            f"Question: {question}\n"
            f"Evidence: {evidence or 'None'}\n\n"
            "GRAIN TEST FAILED — Row count violation:\n\n"
            "Current SQL:\n"
            f"{sql}\n\n"
            "Current result sample:\n"
            f"{result_sample}\n\n"
            f"{upper_bound_block}"
            f"{fix_hint_line}\n\n"
            "Write only the corrected SQL query. No explanation."
        )

    async def _fix_grain(
        self,
        *,
        candidate_id: str,
        sql: str,
        exec_result: ExecutionResult,
        grain_spec: VerificationTestSpec,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
    ) -> tuple[str, ExecutionResult, VerificationTestResult, bool, bool]:
        """Attempt a one-shot grain fix for a candidate whose execution succeeded.

        Evaluates the grain test, and if it fails, makes a single targeted LLM call
        to fix the row-count violation. If the fix resolves the grain test, returns
        the fixed SQL; otherwise reverts to the original SQL.

        Returns
        -------
        (final_sql, final_exec_result, grain_test_result, grain_fix_applied, grain_fix_resolved)

        grain_fix_applied:  True if the LLM call was made AND produced different SQL
                            (regardless of whether it resolved the grain test).
        grain_fix_resolved: True if the grain test now passes after the fix.
        """
        # Evaluate grain via the standard evaluate_candidate interface (single spec).
        # This keeps mocking simple in tests and avoids bypassing the evaluator mixin.
        try:
            grain_eval = await self._verifier.evaluate_candidate(
                specs=[grain_spec],
                candidate_id=candidate_id,
                sql=sql,
                exec_result=exec_result,
                db_path=db_path,
                run_expensive=True,
            )
            grain_test_result = (
                grain_eval.test_results[0] if grain_eval.test_results else None
            )
        except Exception as exc:
            logger.warning(
                "Grain evaluation failed for candidate %r: %s — skipping grain fix",
                candidate_id,
                exc,
            )
            return sql, exec_result, None, False, False

        if grain_test_result is None or grain_test_result.status != "fail":
            # Grain passed, skipped, or errored — nothing to fix
            return sql, exec_result, grain_test_result, False, False

        # Build grain-specific fix prompt
        grain_fix_prompt = self._build_grain_fix_prompt(
            sql=sql,
            question=question,
            evidence=evidence,
            schemas=schemas,
            grain_spec=grain_spec,
            grain_result=grain_test_result,
            exec_result=exec_result,
        )

        # Call the fix LLM
        try:
            client = get_client()
            response = await client.generate(
                model=settings.model_fast,
                system=[CacheableText(text="You are an expert SQL debugger.", cache=False)],
                messages=[{"role": "user", "content": grain_fix_prompt}],
                tools=[],
                temperature=0.0,
                max_tokens=1000,
            )
            grain_fixed_sql = clean_sql(response.text or "")
        except LLMError as exc:
            logger.warning(
                "Grain fix LLM call failed for candidate %r: %s — keeping original SQL",
                candidate_id,
                exc,
            )
            get_tracker().record(FallbackEvent(
                component="query_fixer",
                trigger="llm_error",
                action="grain_fix_skipped",
                details={"candidate_id": candidate_id, "error": str(exc)},
            ))
            return sql, exec_result, grain_test_result, False, False

        if not grain_fixed_sql or grain_fixed_sql == sql:
            # LLM returned empty or identical SQL — treat as no-op
            logger.debug(
                "Grain fix for candidate %r produced no change — keeping original SQL",
                candidate_id,
            )
            return sql, exec_result, grain_test_result, False, False

        # Execute the grain-fixed SQL
        new_exec_result = execute_sql(db_path, grain_fixed_sql)
        if not new_exec_result.success or new_exec_result.is_empty:
            # Grain fix broke the SQL — revert (grain_fix_applied=True: different SQL was produced)
            logger.debug(
                "Grain fix for candidate %r produced broken/empty SQL — reverting",
                candidate_id,
            )
            return sql, exec_result, grain_test_result, True, False

        # Re-evaluate grain on the fixed SQL
        try:
            new_grain_eval = await self._verifier.evaluate_candidate(
                specs=[grain_spec],
                candidate_id=candidate_id,
                sql=grain_fixed_sql,
                exec_result=new_exec_result,
                db_path=db_path,
                run_expensive=True,
            )
            new_grain_result = (
                new_grain_eval.test_results[0] if new_grain_eval.test_results else None
            )
        except Exception:
            new_grain_result = None
        grain_resolved = (
            new_grain_result is not None and new_grain_result.status in ("pass", "skip")
        )

        if grain_resolved:
            logger.debug(
                "Grain fix resolved for candidate %r (%s → %s)",
                candidate_id,
                grain_test_result.status,
                new_grain_result.status,
            )
            return grain_fixed_sql, new_exec_result, new_grain_result, True, True
        else:
            # Fix didn't resolve grain — revert
            logger.debug(
                "Grain fix for candidate %r did not resolve grain test — reverting",
                candidate_id,
            )
            return sql, exec_result, grain_test_result, True, False

    @staticmethod
    def _build_fix_prompt(
        sql: str,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        cell_matches: list,
        exec_issues: list[str],
        verif_eval: Optional[VerificationEvaluation] = None,
        verif_specs: Optional[list[VerificationTestSpec]] = None,
        exec_result: Optional["ExecutionResult"] = None,
    ) -> str:
        """Build the combined fix prompt with execution and verification feedback.

        For each failing verification test, includes test-type-specific context:
          - grain: the verification_sql_upper that computed the row-count bound
          - column_alignment: expected_column_count (structural column count check)
          - ordering: required SQL keywords that are missing
          - scale: numeric_min / numeric_max bounds
          - null: which columns must not be NULL
          - all tests: the spec's fix_hint

        When exec_result is provided and the SQL executed successfully, a sample
        of the first 5 result rows is appended so the fixer can see the structural
        problem (e.g. duplicate join rows for grain failures).
        """
        cell_match_lines: list[str] = []
        for cm in cell_matches:
            cell_match_lines.append(
                f"  {cm.table}.{cm.column} = {cm.matched_value!r}"
            )
        formatted_cells = (
            "\n".join(cell_match_lines) if cell_match_lines else "  (none)"
        )

        issues_block_parts: list[str] = []
        if exec_issues:
            issues_block_parts.append(
                "[Execution Error]\n" + "\n".join(f"  {line}" for line in exec_issues)
            )

        # Build rich per-test verification context
        if verif_eval is not None and not verif_eval.all_pass:
            spec_by_type: dict[str, VerificationTestSpec] = {}
            if verif_specs:
                for spec in verif_specs:
                    spec_by_type[spec.test_type] = spec

            verif_blocks: list[str] = []
            for result in verif_eval.test_results:
                if result.status != "fail":
                    continue
                severity = "critical" if result.is_critical else "minor"
                lines: list[str] = [
                    f"  ── {result.test_type.upper()} TEST FAILED ({severity}) ──",
                    f"  Observed: {result.actual_outcome}",
                ]
                spec = spec_by_type.get(result.test_type)
                if spec is not None:
                    if result.test_type == "column_alignment":
                        if spec.expected_column_count is not None:
                            lines.append(
                                f"  Expected column count: {spec.expected_column_count}"
                            )
                    elif result.test_type == "ordering":
                        if spec.required_sql_keywords:
                            lines.append(
                                f"  Required keywords: {', '.join(spec.required_sql_keywords)}"
                            )
                        # Derive direction: spec field → question keywords → None (let fixer decide)
                        direction = (
                            spec.order_by_direction
                            or _derive_direction_from_question(question)
                        )
                        # Derive LIMIT N: spec field → question regex
                        n_val = spec.order_limit or _extract_limit_from_question(question)
                        col = spec.order_by_column

                        col_str = col if col else "<ranking_column>"
                        dir_str = direction if direction else "<ASC/DESC>"
                        n_str = str(n_val) if n_val is not None else "N"
                        lines.append(
                            f"  Required clause: ORDER BY {col_str} {dir_str} LIMIT {n_str}"
                        )
                        if col and direction:
                            dir_label = "highest first" if direction == "DESC" else "lowest first"
                            lines.append(f"  Sort column: '{col}' ({dir_label})")
                        if n_val is not None:
                            lines.append(f"  Limit value: {n_val}")
                    elif result.test_type == "scale":
                        parts: list[str] = []
                        if spec.numeric_min is not None:
                            parts.append(f"min={spec.numeric_min}")
                        if spec.numeric_max is not None:
                            parts.append(f"max={spec.numeric_max}")
                        if parts:
                            lines.append(f"  Expected range: {', '.join(parts)}")
                    elif result.test_type == "null":
                        if spec.check_columns:
                            lines.append(
                                f"  Columns that must not be NULL: {', '.join(spec.check_columns)}"
                            )
                    if spec.fix_hint:
                        lines.append(f"  Fix hint: {spec.fix_hint}")
                verif_blocks.append("\n".join(lines))

            if verif_blocks:
                issues_block_parts.append(
                    "[Verification Issues]\n\n" + "\n\n".join(verif_blocks)
                )

        issues_block = (
            "\n\n".join(issues_block_parts)
            if issues_block_parts
            else "  (none recorded)"
        )

        # Build result sample section (first 5 rows) when SQL executed successfully
        result_sample = ""
        if exec_result is not None and exec_result.success and exec_result.rows:
            sample_rows = exec_result.rows[:5]
            row_lines: list[str] = []
            for i, row in enumerate(sample_rows, 1):
                row_str = f"  Row {i}: {tuple(row)}"
                if len(row_str) > 120:
                    row_str = row_str[:117] + "..."
                row_lines.append(row_str)
            if len(exec_result.rows) > 5:
                row_lines.append(f"  ... ({len(exec_result.rows)} rows total)")
            has_duplicates = len(sample_rows) != len({tuple(r) for r in sample_rows})
            if has_duplicates:
                row_lines.append(
                    "  ⚠ Note: identical rows appear in this sample — rows may be duplicated "
                    "due to an incorrect JOIN. Consider adding DISTINCT or fixing the JOIN condition."
                )
            result_sample = (
                "\nCurrent result sample (first 5 rows):\n"
                + "\n".join(row_lines)
                + "\n"
            )

        return (
            "You are an expert SQL debugger. Fix the SQL query below.\n\n"
            "Database Schema:\n"
            f"{schemas.s2_ddl}\n\n"
            f"Question: {question}\n"
            f"Evidence: {evidence or 'None'}\n"
            f"Matched values in database:\n{formatted_cells}\n\n"
            "Current SQL:\n"
            f"{sql}\n"
            f"{result_sample}\n"
            "Issues found:\n"
            f"{issues_block}\n\n"
            "Write only the corrected SQL query. No explanation."
        )


# ---------------------------------------------------------------------------
# Confidence normalization
# ---------------------------------------------------------------------------

def _combine_verif_evals(
    candidate_id: str,
    grain_test_result: Optional["VerificationTestResult"],
    grain_spec: Optional[VerificationTestSpec],
    optional_eval: Optional[VerificationEvaluation],
    verifier: "QueryVerifier",
) -> Optional[VerificationEvaluation]:
    """Merge a grain-phase VerificationTestResult with an optional-phase VerificationEvaluation.

    Used at the end of _run_optional_phase() to produce a single combined VerificationEvaluation
    for confidence scoring that reflects both the grain pre-fix result and the optional
    test results from the β-loop.
    """
    if grain_test_result is None and optional_eval is None:
        return None

    all_results: list[VerificationTestResult] = []
    if grain_test_result is not None:
        all_results.append(grain_test_result)
    if optional_eval is not None:
        all_results.extend(optional_eval.test_results)

    all_pass = all(r.status in ("pass", "skip", "error") for r in all_results)
    adjustment = verifier._compute_adjustment(all_results)

    failure_hints: list[str] = []
    # Grain hint: build from grain_spec.fix_hint (optional_eval does not cover grain)
    if grain_test_result is not None and grain_test_result.status == "fail":
        grain_hint = (grain_spec.fix_hint if grain_spec else None) or "Review the SQL logic."
        failure_hints.append(
            f"GRAIN TEST FAILED: {grain_test_result.actual_outcome}  Hint: {grain_hint}"
        )
    # Optional hints: use pre-built hints from optional_eval (rich context already embedded)
    if optional_eval is not None:
        failure_hints.extend(optional_eval.failure_hints)

    return VerificationEvaluation(
        candidate_id=candidate_id,
        test_results=all_results,
        all_pass=all_pass,
        confidence_adjustment=adjustment,
        failure_hints=failure_hints,
    )


def _normalize_confidence(candidates: list[FixedCandidate]) -> list[FixedCandidate]:
    """Normalize confidence scores to [0, 1] across the candidate pool.

    Rules:
    - Candidates with raw_score == 0.0 (failed) keep 0.0 and are excluded
      from the normalization pool.
    - Among non-zero candidates:
        * If all share the same score → all get 1.0
        * Otherwise → (raw - min) / (max - min)
    """
    nonzero = [c for c in candidates if c.confidence_score > 0.0]
    if not nonzero:
        return candidates

    min_score = min(c.confidence_score for c in nonzero)
    max_score = max(c.confidence_score for c in nonzero)

    for c in candidates:
        if c.confidence_score <= 0.0:
            c.confidence_score = 0.0
            continue
        if max_score == min_score:
            c.confidence_score = 1.0
        else:
            c.confidence_score = (c.confidence_score - min_score) / (max_score - min_score)

    return candidates

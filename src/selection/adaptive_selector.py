"""
Op 9: Adaptive SQL Selection

Selects the best SQL from the fixed candidate pool using:
  - Fast path: if all candidates agree (1 cluster), return shortest SQL immediately.
  - Tournament path: if 2+ clusters, run pairwise comparisons with model_fast.

Steps:
  9.1 — Execute and cluster candidates by result equivalence.
  9.2 — Fast path (unanimous): return shortest SQL, 0 API calls.
  9.3 — Representative selection: 1 per cluster, sorted by size then generator rank.
  9.4 — Pairwise tournament: C(m,2) comparisons via asyncio.gather().
  9.5 — Final selection: majority voting (cluster size + tournament bonus); tiebreaker: tournament wins, generator rank.
  9.6 — Fallback: if <2 executable candidates, return best-ranked candidate by generator rank.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from src.config.settings import settings
from src.data.database import ExecutionResult, execute_sql
from src.llm import CacheableText, LLMError, get_client, sanitize_prompt_text
from src.monitoring.fallback_tracker import FallbackEvent, get_tracker

if TYPE_CHECKING:
    from src.fixing.query_fixer import FixedCandidate
    from src.schema_linking.schema_linker import LinkedSchemas

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class SelectionResult:
    """Result of Op 9 adaptive selection."""
    final_sql: str
    selection_method: str        # "fast_path" | "tournament" | "fallback"
    tournament_wins: dict        # generator_id → win count
    cluster_count: int
    candidates_evaluated: int
    cluster_votes: dict = field(default_factory=dict)  # generator_id → total votes (size + bonus)


# ---------------------------------------------------------------------------
# Generator performance ranking
# ---------------------------------------------------------------------------

def _generator_rank(generator_id: str) -> int:
    """
    Lower number = higher priority (better generator).

    Ranking:
      0 — semantic generators
      1 — review generators
      2 — icl_C*            (starts with "icl")
      3 — reasoning_A*      (starts with "reasoning")
      4 — cot_review_D*     (starts with "cot_review")
      5 — decomposition_G*  (starts with "decomposition")
      6 — standard_B1*      (starts with "standard") — lowest
    """
    gid = generator_id.lower()
    if gid.startswith("semantic"):
        return 0
    if gid.startswith("review"):
        return 1
    if gid.startswith("icl"):
        return 2
    if gid.startswith("reasoning"):
        return 3
    if gid.startswith("cot_review"):
        return 4
    if gid.startswith("decomposition"):
        return 5
    return 6  # standard B1 or unknown


# ---------------------------------------------------------------------------
# Result clustering helpers
# ---------------------------------------------------------------------------

def _normalize_value(v) -> str:
    """Normalize a single cell value to a consistent string representation."""
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _cluster_key(rows: list) -> str:
    """
    Compute a stable cluster key from an execution result's rows.

    Rows are sorted before hashing so that different orderings of the same
    result set map to the same cluster.
    """
    normalized_rows = [
        tuple(_normalize_value(cell) for cell in row) for row in rows
    ]
    sorted_rows = sorted(normalized_rows)
    return str(sorted_rows)


# ---------------------------------------------------------------------------
# Execution result formatting helpers
# ---------------------------------------------------------------------------

def _extract_column_names(sql: str) -> list[str]:
    """
    Extract column names / aliases from the SELECT clause of a SQL query.

    Handles common patterns:
    - Simple columns: ``SELECT a, b FROM t`` → ``["a", "b"]``
    - Table-prefixed: ``SELECT T1.col FROM t`` → ``["col"]``
    - AS aliases: ``SELECT T1.x AS alias FROM t`` → ``["alias"]``
    - Expressions with AS: ``SELECT COUNT(id) AS cnt FROM t`` → ``["cnt"]``

    Returns an empty list if ``SELECT *`` is detected or parsing fails.
    The list is used only for display purposes in the tournament prompt.
    """
    import re

    sql_clean = sql.strip().rstrip(";")

    # Locate SELECT keyword
    m = re.match(r"SELECT\s+", sql_clean, re.IGNORECASE)
    if not m:
        return []

    start = m.end()

    # Walk to the first top-level FROM (respecting parenthesis depth)
    depth = 0
    end = len(sql_clean)
    for i in range(start, len(sql_clean)):
        c = sql_clean[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif depth == 0 and re.match(r"\bFROM\b", sql_clean[i:], re.IGNORECASE):
            end = i
            break

    sel = sql_clean[start:end].strip()

    # Handle SELECT * / SELECT DISTINCT *
    if re.fullmatch(r"DISTINCT\s+\*|\*", sel, re.IGNORECASE):
        return []
    sel = re.sub(r"^DISTINCT\s+", "", sel, flags=re.IGNORECASE)

    # Split SELECT clause on top-level commas
    exprs: list[str] = []
    buf: list[str] = []
    depth = 0
    for c in sel:
        if c == "(":
            depth += 1
            buf.append(c)
        elif c == ")":
            depth -= 1
            buf.append(c)
        elif c == "," and depth == 0:
            exprs.append("".join(buf).strip())
            buf = []
        else:
            buf.append(c)
    if buf:
        exprs.append("".join(buf).strip())

    # SQL keyword set to skip when falling back to last-identifier heuristic
    _SKIP = {
        "AS", "FROM", "WHERE", "AND", "OR", "NOT", "NULL", "IS", "IN", "LIKE",
        "BETWEEN", "CASE", "WHEN", "THEN", "ELSE", "END", "CAST", "INTEGER",
        "REAL", "TEXT", "BLOB", "NUMERIC", "DISTINCT", "TOP", "LIMIT", "OFFSET",
    }

    names: list[str] = []
    for expr in exprs:
        expr = expr.strip()
        if not expr:
            continue

        # Find AS <alias> at parenthesis depth 0 by walking character by character
        alias: Optional[str] = None
        depth = 0
        for i, c in enumerate(expr):
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif depth == 0:
                # Only check at a word boundary (prev char is not alphanumeric / underscore)
                prev = expr[i - 1] if i > 0 else " "
                if not (prev.isalnum() or prev == "_"):
                    am = re.match(r"AS\s+(\w+)\s*$", expr[i:], re.IGNORECASE)
                    if am:
                        alias = am.group(1)
                        break

        if alias:
            names.append(alias)
        else:
            # Fall back: table.column pattern at end of expression
            dm = re.search(r"\.(\w+)\s*$", expr)
            if dm:
                names.append(dm.group(1))
            else:
                idents = [
                    x
                    for x in re.findall(r"\b([A-Za-z_]\w*)\b", expr)
                    if x.upper() not in _SKIP
                ]
                names.append(idents[-1] if idents else f"col_{len(names) + 1}")

    return names


def _format_execution_result(
    result: "ExecutionResult",
    sql: str,
    max_rows: int = 5,
) -> str:
    """
    Format an execution result as a human-readable block for the tournament prompt.

    Includes:
    - Total row count with a truncation notice when rows are clipped
    - Column names extracted from the SQL SELECT clause
    - First ``max_rows`` rows rendered as a simple text table
    """
    if not result.success:
        return f"Execution error: {result.error}"

    if result.is_empty:
        return "Query returned 0 rows."

    total_rows = len(result.rows)
    sample = result.rows[:max_rows]

    # Determine column count from the first row
    ncols = len(sample[0]) if sample and isinstance(sample[0], (tuple, list)) else 1

    col_names = _extract_column_names(sql)
    # Pad or trim to match actual column count
    while len(col_names) < ncols:
        col_names.append(f"col_{len(col_names) + 1}")
    col_names = col_names[:ncols]

    _MAX_VAL = 20

    def _fmt(v) -> str:
        s = "NULL" if v is None else str(v)
        return s if len(s) <= _MAX_VAL else s[: _MAX_VAL - 3] + "..."

    # Compute column display widths (header vs. content, capped at _MAX_VAL)
    widths = [len(cn) for cn in col_names]
    for row in sample:
        vals = row if isinstance(row, (tuple, list)) else (row,)
        for i, v in enumerate(vals[:ncols]):
            widths[i] = min(max(widths[i], len(_fmt(v))), _MAX_VAL)

    header = " | ".join(cn.ljust(widths[i]) for i, cn in enumerate(col_names))
    sep = "-+-".join("-" * w for w in widths)

    lines: list[str] = []
    if total_rows > max_rows:
        lines.append(f"Total rows: {total_rows} (showing first {max_rows})")
    else:
        lines.append(f"Total rows: {total_rows}")
    lines.append(f"Columns: {', '.join(col_names)}")
    lines.append(header)
    lines.append(sep)

    for row in sample:
        vals = row if isinstance(row, (tuple, list)) else (row,)
        cells = [
            _fmt(vals[i] if i < len(vals) else "").ljust(widths[i])
            for i in range(ncols)
        ]
        lines.append(" | ".join(cells))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# AdaptiveSelector
# ---------------------------------------------------------------------------

class AdaptiveSelector:
    """
    Operation 9: Adaptive SQL Selection.

    Usage::

        selector = AdaptiveSelector()
        result = await selector.select(
            candidates=fixed_candidates,
            question=question,
            evidence=evidence,
            schemas=schemas,
            db_path=db_path,
        )
    """

    async def select(
        self,
        candidates: list["FixedCandidate"],
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
    ) -> SelectionResult:
        """
        Select the best SQL from a pool of fixed candidates.

        Parameters
        ----------
        candidates:
            FixedCandidate pool from Op 8 (query fixer).
        question:
            Natural-language question.
        evidence:
            Auxiliary evidence (may be empty or None).
        schemas:
            LinkedSchemas from Op 6 (for tournament prompt context).
        db_path:
            Filesystem path to the SQLite database.

        Returns
        -------
        SelectionResult with final_sql and metadata.
        """
        if not candidates:
            logger.warning("AdaptiveSelector received empty candidate list — returning fallback.")
            get_tracker().record(FallbackEvent(
                component="adaptive_selector",
                trigger="empty_candidates",
                action="empty_result",
                severity="warning",
                details={},
            ))
            return SelectionResult(
                final_sql="",
                selection_method="fallback",
                tournament_wins={},
                cluster_count=0,
                candidates_evaluated=0,
            )

        # Step 9.6: Check if any executable candidates exist
        executable = [
            c for c in candidates
            if c.execution_result.success and not c.execution_result.is_empty
        ]

        if len(executable) < 2:
            # Fallback: return best-ranked candidate by generator tier
            best = min(candidates, key=lambda c: _generator_rank(c.generator_id))
            logger.warning(
                "Fewer than 2 executable candidates (found %d); using fallback.",
                len(executable),
            )
            get_tracker().record(FallbackEvent(
                component="adaptive_selector",
                trigger="empty_candidates",
                action="best_rank_fallback",
                severity="warning",
                details={
                    "executable_count": len(executable),
                    "total_candidates": len(candidates),
                    "best_generator": best.generator_id,
                },
            ))
            return SelectionResult(
                final_sql=best.final_sql,
                selection_method="fallback",
                tournament_wins={},
                cluster_count=len(executable),
                candidates_evaluated=len(candidates),
            )

        # Step 9.1: Execute and cluster by result equivalence
        # Re-execute each surviving candidate to get fresh results for clustering
        loop = asyncio.get_event_loop()
        exec_results: list[tuple["FixedCandidate", ExecutionResult]] = []
        for cand in executable:
            result = await loop.run_in_executor(None, execute_sql, db_path, cand.final_sql)
            exec_results.append((cand, result))

        # Build clusters: key → list of (FixedCandidate, ExecutionResult)
        clusters: dict[str, list[tuple["FixedCandidate", ExecutionResult]]] = {}
        for cand, result in exec_results:
            if result.success:
                key = _cluster_key(result.rows)
            else:
                # Failed candidates each get their own unique cluster (don't group failures)
                key = f"__failed__{cand.generator_id}"
            clusters.setdefault(key, []).append((cand, result))

        cluster_count = len(clusters)

        # Step 9.2: Fast path — unanimous agreement
        if cluster_count == 1:
            cluster_members = next(iter(clusters.values()))
            # Select shortest SQL among cluster members
            best_cand = min(cluster_members, key=lambda cr: len(cr[0].final_sql))[0]
            return SelectionResult(
                final_sql=best_cand.final_sql,
                selection_method="fast_path",
                tournament_wins={},
                cluster_count=1,
                candidates_evaluated=len(executable),
            )

        # Step 9.3: Representative selection — 1 per cluster
        # For each cluster, pick the shortest SQL as rep (ties: generator rank)
        representatives: list[tuple[str, "FixedCandidate", ExecutionResult, int]] = []
        # (cluster_key, rep_candidate, rep_result, cluster_size)
        for cluster_key_str, members in clusters.items():
            rep_cand, rep_result = min(
                members,
                key=lambda cr: (len(cr[0].final_sql), _generator_rank(cr[0].generator_id)),
            )
            cluster_size = len(members)
            representatives.append((cluster_key_str, rep_cand, rep_result, cluster_size))

        # Sort representatives:
        #   Primary: cluster size descending (non-empty clusters before empty ones)
        #   Secondary: generator performance ranking (lower rank = better)
        #
        # "Empty" cluster = ALL members have is_empty=True in their execution result
        def _all_empty(cluster_key_str: str) -> bool:
            members = clusters[cluster_key_str]
            return all(r.is_empty for _, r in members)

        def _rep_sort_key(rep_tuple):
            ck, cand, result, size = rep_tuple
            is_all_empty = _all_empty(ck)
            # (all_empty bucket, -cluster_size, generator_rank)
            # is_all_empty=True → deprioritized (1 > 0)
            return (int(is_all_empty), -size, _generator_rank(cand.generator_id))

        representatives.sort(key=_rep_sort_key)

        # Step 9.4: Pairwise tournament
        # Higher-ranked rep presented as "A" (positional bias exploitation)
        m = len(representatives)
        wins: dict[str, int] = {rep[1].generator_id: 0 for rep in representatives}

        async def _compare_pair(
            idx_a: int,
            idx_b: int,
        ) -> Optional[str]:
            """Run a single pairwise comparison; return generator_id of winner.

            Uses a single free-text call (no tool-use) so Gemini MALFORMED_FUNCTION_CALL
            cannot occur.  The model reasons freely then commits with a 'FINAL: A' or
            'FINAL: B' line that is parsed unambiguously.
            """
            import re as _re_local

            _, cand_a, result_a, _ = representatives[idx_a]
            _, cand_b, result_b, _ = representatives[idx_b]

            safe_question = sanitize_prompt_text(question)
            safe_evidence = sanitize_prompt_text(evidence or "None")
            safe_sql_a    = sanitize_prompt_text(cand_a.final_sql)
            safe_sql_b    = sanitize_prompt_text(cand_b.final_sql)
            safe_schema   = sanitize_prompt_text(schemas.s2_markdown)
            safe_result_a = sanitize_prompt_text(_format_execution_result(result_a, cand_a.final_sql))
            safe_result_b = sanitize_prompt_text(_format_execution_result(result_b, cand_b.final_sql))

            prompt = (
                "You are evaluating two SQL queries for a natural language question.\n"
                "Analyze which query better answers the question based on the schema and results.\n\n"
                f"Question: {safe_question}\n"
                f"Evidence: {safe_evidence}\n"
                f"Database Schema (filtered):\n{safe_schema}\n\n"
                f"Candidate A (generated by {cand_a.generator_id}):\n"
                f"{safe_sql_a}\n\n"
                f"=== Candidate A Execution Result ===\n"
                f"{safe_result_a}\n\n"
                f"Candidate B (generated by {cand_b.generator_id}):\n"
                f"{safe_sql_b}\n\n"
                f"=== Candidate B Execution Result ===\n"
                f"{safe_result_b}\n\n"
                "Evaluate based on the ACTUAL EXECUTION RESULTS shown above, not on SQL structure.\n"
                "A simpler query that returns the correct rows is BETTER than a complex query that returns wrong or extra rows.\n"
                "Do NOT assume that more JOINs, explicit CAST, subqueries, or aggregations make a query more correct.\n"
                "Focus on: Which result better matches what the question asks for?\n"
                "When both results look equivalent, prefer the SIMPLER SQL (fewer joins, fewer casts, shorter).\n"
                "After your analysis, write your final answer on the last line as exactly:\n"
                "FINAL: A\nor\nFINAL: B"
            )

            _system = [CacheableText(text="You are an expert SQL evaluator.", cache=False)]

            def _parse_winner(text: str) -> str:
                """Extract winner from 'FINAL: A' or 'FINAL: B' at end of response."""
                m = _re_local.search(r'FINAL:\s*([AB])', text.upper())
                return m.group(1) if m else "A"

            winner_letter = "A"
            try:
                client = get_client()
                response = await client.generate(
                    model=settings.model_fast_list,
                    system=_system,
                    messages=[{"role": "user", "content": prompt}],
                    tools=[],
                    max_tokens=512,
                    temperature=0.0,
                )
                winner_letter = _parse_winner(response.text or "")
            except LLMError as exc:
                logger.warning("Pairwise comparison failed: %s; defaulting to A.", exc)
                get_tracker().record(FallbackEvent(
                    component="adaptive_selector",
                    trigger="llm_error",
                    action="default_winner_a",
                    severity="warning",
                    details={
                        "candidate_a": cand_a.generator_id,
                        "candidate_b": cand_b.generator_id,
                        "error": str(exc),
                    },
                ))

            return cand_a.generator_id if winner_letter == "A" else cand_b.generator_id

        # Run all C(m,2) comparisons concurrently
        pair_tasks = [
            _compare_pair(i, j)
            for i in range(m)
            for j in range(i + 1, m)
        ]
        pair_results = await asyncio.gather(*pair_tasks)

        for winner_id in pair_results:
            if winner_id and winner_id in wins:
                wins[winner_id] += 1

        # Step 9.5: Final selection — majority voting with tournament bonus
        #
        # 1. Find tournament winner (rep with max pairwise wins)
        # 2. Each cluster gets votes = cluster_size
        # 3. Tournament winner's cluster gets +1 bonus vote
        # 4. Cluster with most total votes wins (majority voting)
        # 5. Return best candidate from winning cluster

        # 9.5.1 — Determine tournament winner
        def _tournament_sort_key(rep_tuple):
            ck, cand, result, size = rep_tuple
            gen_wins = wins.get(cand.generator_id, 0)
            return (-gen_wins, -size, _generator_rank(cand.generator_id))

        tournament_sorted = sorted(representatives, key=_tournament_sort_key)
        tournament_winner_ck = tournament_sorted[0][0]

        # 9.5.2 — Build cluster votes: cluster_key → total votes (= cluster size)
        cluster_votes_by_key: dict[str, int] = {}
        for ck, cand, result, size in representatives:
            cluster_votes_by_key[ck] = size

        # 9.5.3 — Add +1 bonus to tournament winner's cluster
        cluster_votes_by_key[tournament_winner_ck] += 1

        # 9.5.4 — Find majority winner (cluster with most votes)
        def _majority_sort_key(rep_tuple):
            ck, cand, result, size = rep_tuple
            total_votes = cluster_votes_by_key[ck]
            gen_wins = wins.get(cand.generator_id, 0)
            return (-total_votes, -gen_wins, _generator_rank(cand.generator_id))

        majority_sorted = sorted(representatives, key=_majority_sort_key)
        majority_winner_ck = majority_sorted[0][0]

        # 9.5.5 — Pick best candidate from winning cluster
        winning_members = clusters[majority_winner_ck]
        best_cand = min(
            winning_members,
            key=lambda cr: (len(cr[0].final_sql), _generator_rank(cr[0].generator_id)),
        )[0]

        # Build cluster_votes dict keyed by representative generator_id
        cluster_votes_debug: dict[str, int] = {}
        for ck, cand, result, size in representatives:
            cluster_votes_debug[cand.generator_id] = cluster_votes_by_key[ck]

        return SelectionResult(
            final_sql=best_cand.final_sql,
            selection_method="tournament",
            tournament_wins=wins,
            cluster_count=cluster_count,
            candidates_evaluated=len(executable),
            cluster_votes=cluster_votes_debug,
        )

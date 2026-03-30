"""
LLM tool schemas and system prompts for verification plan generation and
column-alignment inference.

Three definitions and their paired system prompts are defined here:

  _GRAIN_TOOL / _GRAIN_SYSTEM
      Used by _generate_grain_spec() to ask the LLM to produce the mandatory
      grain verification test (row-count upper bound) for a given NL question.
      verification_sql_upper is schema-level required.
      Mode: tool calling (simple schema, model_fast — zero MALFORMED failures).

  _OPTIONAL_TESTS_SCHEMA / _OPTIONAL_TESTS_SYSTEM
      Used by _generate_optional_tests() to ask the LLM for the applicable
      optional tests (null, duplicate, ordering, scale, boundary).
      Grain is excluded from this call entirely.
      Mode: response_schema (Gemini JSON mode / constrained decoding) to
      eliminate MALFORMED_FUNCTION_CALL on the complex nested schema.

  _COLUMN_ALIGNMENT_TOOL / _COLUMN_ALIGNMENT_SYSTEM
      Used by _generate_column_alignment_spec() to ask a fast model to
      reason about how many SELECT columns a correct answer must produce.
      Mode: tool calling (simple schema, model_fast — zero MALFORMED failures).

All system prompts are marked cacheable to reduce API costs when the same
database schema is used across many questions.

Backward-compat aliases at the bottom of this file map the old names
(_PLAN_SCHEMA, _PLAN_SYSTEM) to the new optional-tests equivalents so that
existing test patches continue to work without modification.
"""
from __future__ import annotations

from typing import Any

from src.llm import CacheableText
from src.llm.base import ToolParam

# ---------------------------------------------------------------------------
# Grain tool — dedicated single-test schema
# ---------------------------------------------------------------------------

_GRAIN_TOOL = ToolParam(
    name="grain_verification",
    description=(
        "Generate the grain verification test for the given SQL question. "
        "The grain test checks that the result row count does not exceed the number "
        "of real entities the question is asking about."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "verification_sql_upper": {
                "type": "string",
                "description": (
                    "A valid SQLite SELECT COUNT(...) query against the raw database tables "
                    "returning an integer upper bound on the number of correct result rows. "
                    "Must be UNCONDITIONAL — do NOT add WHERE, HAVING, or JOIN conditions from the question. "
                    "EXAMPLE: SELECT COUNT(DISTINCT student_id) FROM students\n"
                    "For scalar aggregate questions use: SELECT 1\n"
                    "Omit or leave empty ONLY when upper_bound_confidence is 'none'."
                ),
            },
            "upper_bound_confidence": {
                "type": "string",
                "enum": ["high", "medium", "low", "none"],
                "description": (
                    "Your confidence that verification_sql_upper correctly bounds the result rows. "
                    "'high'   — you know exactly which entity to count. "
                    "'medium' — you have a reasonable COUNT query over the main entity. "
                    "'low'    — you are guessing; still provide a conservative COUNT query. "
                    "'none'   — use ONLY when you truly cannot identify ANY table to count; "
                    "grain test will be SKIPPED and verification_sql_upper may be omitted. "
                    "Decision rule: ask 'Can I name ANY table to count rows from, even loosely?' "
                    "If YES → use 'low', never 'none'. 'none' should be extremely rare."
                ),
            },
            "row_count_min": {
                "type": "integer",
                "description": (
                    "Minimum expected result rows. Default is 1. "
                    "Set to 0 when the question may legitimately return empty results "
                    "(e.g. 'List students with GPA above 4.5' — there may be none). "
                    "Set > 1 when the question explicitly demands at least N rows "
                    "(e.g. 'List the top 3 students by GPA' → row_count_min = 3)."
                ),
            },
        },
        "required": ["verification_sql_upper", "upper_bound_confidence"],
    },
)

# NOTE: cache=True is set on all three system prompts below.
# For the Anthropic client this enables prompt caching via cache_control:ephemeral.
# For the Gemini client, Gemini's API rejects requests that combine cached_content
# with tools/tool_config in the same call, so GeminiClient sets can_use_cache=False
# whenever tool_defs is non-empty.  All three verification calls use tools, so
# caching is currently a no-op for Gemini.  The markers are kept so that caching
# works automatically if Gemini ever lifts this restriction.

_GRAIN_SYSTEM = CacheableText(
    text=(
        "You are an SQL quality analyst. Given a question and database schema, "
        "generate the grain verification test.\n\n"
        "━━━ CORE RULE — NEVER VIOLATE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "verification_sql_upper must be UNCONDITIONAL.\n"
        "NEVER add WHERE, HAVING, JOIN conditions, or any filter from the question.\n"
        "It is a row-count UPPER BOUND, not a filtered answer.\n\n"
        "━━━ HOW TO WRITE verification_sql_upper ━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "Step 1 — identify the main entity the question asks about (patients, students, products …).\n"
        "Step 2 — write: SELECT COUNT(DISTINCT <primary_key>) FROM <main_table>\n"
        "         No conditions. No JOINs. No filters. Just a plain table count.\n\n"
        "Special cases:\n"
        "  • Scalar aggregate (one number, no 'per/by/for each' grouping):\n"
        "    → verification_sql_upper = 'SELECT 1',  row_count_min = 1\n"
        "  • Cannot identify any table at all (extremely rare):\n"
        "    → upper_bound_confidence = 'none',  omit verification_sql_upper\n\n"
        "━━━ EXAMPLES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "Q: 'List patients with blood type A admitted after 2020.'\n"
        "→ SELECT COUNT(DISTINCT patient_id) FROM patients   (no blood-type filter)\n"
        "→ upper_bound_confidence: high\n\n"
        "Q: 'What is the average salary of all employees?'   (scalar — one row)\n"
        "→ SELECT 1\n"
        "→ upper_bound_confidence: high,  row_count_min: 1\n\n"
        "Q: 'List the top 3 schools by SAT score.'\n"
        "→ SELECT COUNT(DISTINCT school_id) FROM schools     (no SAT filter)\n"
        "→ upper_bound_confidence: high,  row_count_min: 3\n\n"
        "Q: 'What is the average salary per department?'     (grouped — one row per dept)\n"
        "→ SELECT COUNT(DISTINCT department_id) FROM departments\n"
        "→ upper_bound_confidence: high\n\n"
        "━━━ CONFIDENCE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "  'high'   — you know exactly which entity/table to count.\n"
        "  'medium' — reasonable guess at the main entity table.\n"
        "  'low'    — uncertain; still write a simple SELECT COUNT(*) FROM <any_table>.\n"
        "  'none'   — cannot identify any table at all; grain test will be skipped.\n\n"
        "━━━ ROW COUNT MIN ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "  Default: 1 (omit the field).\n"
        "  Set 0: question may legitimately return no rows (strict filter, possible empty set).\n"
        "  Set N: question explicitly demands at least N rows ('top 3', 'bottom 5').\n\n"
        "━━━ RULES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "- Use ONLY table names from the Database Schema provided.\n"
        "- verification_sql_upper must return a single integer (SELECT COUNT(...)).\n"
        "- NEVER add WHERE, HAVING, or JOIN conditions — not even 'obvious' ones.\n"
    ),
    cache=True,
)

# ---------------------------------------------------------------------------
# Optional tests schema — null / duplicate / ordering / scale / boundary
#
# This is a plain JSON Schema dict, NOT a ToolParam.  It is passed to
# generate() as response_schema= so the provider uses native structured-output
# mode (Gemini constrained decoding / Anthropic tool wrapping).
#
# Schema structure: depth-2 nested objects — one per test type.
# Each object has "applicable" as its only required field; all data fields
# are optional and populated only when applicable=true.
# ---------------------------------------------------------------------------

_OPTIONAL_TESTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "null": {
            "type": "object",
            "description": (
                "Null-check test: verify that key output columns are non-NULL. "
                "Set applicable=true when the question retrieves nullable attributes "
                "(contact info, descriptions, bios, URLs) or the query likely uses a LEFT JOIN."
            ),
            "properties": {
                "applicable": {
                    "type": "boolean",
                    "description": "true if non-NULL columns must be verified.",
                },
                "check_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Output column names that must be non-NULL. Required when applicable=true.",
                },
                "fix_hint": {
                    "type": "string",
                    "description": "Concrete hint: which columns to check and why they may be NULL.",
                },
            },
            "required": ["applicable"],
        },
        "duplicate": {
            "type": "object",
            "description": (
                "Duplicate-row test: verify the result has no duplicate rows caused by a JOIN. "
                "Set applicable=true when the question lists entities (not aggregates) AND "
                "the query joins a one-to-many related table."
            ),
            "properties": {
                "applicable": {
                    "type": "boolean",
                    "description": "true if duplicate rows from a JOIN must be verified.",
                },
                "verification_sql": {
                    "type": "string",
                    "description": (
                        "A valid SQLite SELECT COUNT(DISTINCT ...) query returning the "
                        "expected number of unique entities. Required when applicable=true."
                    ),
                },
                "fix_hint": {
                    "type": "string",
                    "description": "Concrete hint: e.g. 'Add DISTINCT or use EXISTS subquery'.",
                },
            },
            "required": ["applicable"],
        },
        "ordering": {
            "type": "object",
            "description": (
                "Ordering test: verify the result is correctly sorted. "
                "Set applicable=true when the question uses ranking or superlative language "
                "('top N', 'highest', 'lowest', 'best', 'worst', 'most', 'fewest', etc.)."
            ),
            "properties": {
                "applicable": {
                    "type": "boolean",
                    "description": "true if ORDER BY (and possibly LIMIT) must be verified.",
                },
                "order_by_column": {
                    "type": "string",
                    "description": "Column or expression to sort by. Required when applicable=true.",
                },
                "order_by_direction": {
                    "type": "string",
                    "enum": ["ASC", "DESC"],
                    "description": "'DESC' for highest/best/most/top; 'ASC' for lowest/worst/fewest/bottom.",
                },
                "order_limit": {
                    "type": "integer",
                    "description": (
                        "Expected LIMIT value. Set to N for 'top N'. "
                        "Set to 1 for superlatives ('which X has the highest Y'). "
                        "Omit when listing all matching entities."
                    ),
                },
                "required_sql_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Always at minimum [\"ORDER BY\"]. "
                        "Add \"LIMIT\" for explicit counts or superlatives."
                    ),
                },
                "fix_hint": {
                    "type": "string",
                    "description": "Concrete hint: e.g. 'Add ORDER BY total_sales DESC LIMIT 3'.",
                },
            },
            "required": ["applicable"],
        },
        "scale": {
            "type": "object",
            "description": (
                "Scale test: verify numeric results fall within a tight, well-known range. "
                "Set applicable=true ONLY for percentages (0–100), probabilities (0–1), "
                "ratings on fixed scales (1–5, 0–10), or ages (0–120). "
                "false for open-ended counts, sums, or averages."
            ),
            "properties": {
                "applicable": {
                    "type": "boolean",
                    "description": "true if numeric results must be within a tight domain range.",
                },
                "numeric_min": {
                    "type": "number",
                    "description": "Tight lower bound (e.g. 0 for percentages, 1 for 1–5 ratings).",
                },
                "numeric_max": {
                    "type": "number",
                    "description": "Tight upper bound (e.g. 100 for percentages, 5 for 1–5 ratings).",
                },
                "fix_hint": {
                    "type": "string",
                    "description": "Concrete hint: e.g. 'Verify AVG(rating) is between 1 and 5'.",
                },
            },
            "required": ["applicable"],
        },
        "boundary": {
            "type": "object",
            "description": (
                "Boundary test: verify date/time filters use the correct boundary. "
                "Set applicable=true ONLY when the question defines a specific bounded time window "
                "where an off-by-one boundary would change the answer "
                "(e.g. 'in Q1 2022', 'between March and June 2021'). "
                "false for simple year-equality ('in 2015') or open-ended ranges ('after 2015')."
            ),
            "properties": {
                "applicable": {
                    "type": "boolean",
                    "description": "true if a specific time-window boundary must be verified.",
                },
                "boundary_description": {
                    "type": "string",
                    "description": "The time window from the question (e.g. 'Q1 2022 (Jan 1 – Mar 31)').",
                },
                "expected_outcome": {
                    "type": "string",
                    "description": (
                        "What a correct SQL date filter should look like "
                        "(e.g. 'WHERE clause filters date BETWEEN 2022-01-01 AND 2022-03-31')."
                    ),
                },
                "fix_hint": {
                    "type": "string",
                    "description": "Concrete hint: e.g. \"Add WHERE issue_date BETWEEN '2022-01-01' AND '2022-03-31'\".",
                },
            },
            "required": ["applicable"],
        },
    },
    "required": ["null", "duplicate", "ordering", "scale", "boundary"],
}

_OPTIONAL_TESTS_SYSTEM = CacheableText(
    text=(
        "You are an expert SQL quality analyst. Given a natural-language question "
        "and a database schema, decide which optional semantic verification tests apply.\n\n"
        "Return a JSON object with five keys: null, duplicate, ordering, scale, boundary. "
        "Each key maps to an object with an 'applicable' boolean. "
        "Populate data fields only for tests you mark applicable=true. "
        "Do NOT include a grain test — that is handled separately.\n\n"
        "━━━ RESPONSE FORMAT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "ALWAYS include all five top-level keys. Set applicable=true only when "
        "the listed signals are present. Populate data fields only when applicable=true.\n\n"
        "Single-test example (only null applies):\n"
        "{\n"
        "  \"null\": {\"applicable\": true, \"check_columns\": [\"name\", \"email\"], \"fix_hint\": \"Ensure non-NULL name and email.\"},\n"
        "  \"duplicate\": {\"applicable\": false},\n"
        "  \"ordering\": {\"applicable\": false},\n"
        "  \"scale\": {\"applicable\": false},\n"
        "  \"boundary\": {\"applicable\": false}\n"
        "}\n\n"
        "Multi-test example (null and ordering both apply):\n"
        "{\n"
        "  \"null\": {\"applicable\": true, \"check_columns\": [\"name\", \"email\"], \"fix_hint\": \"Ensure non-NULL name and email.\"},\n"
        "  \"duplicate\": {\"applicable\": false},\n"
        "  \"ordering\": {\"applicable\": true, \"order_by_column\": \"total_sales\", \"order_by_direction\": \"DESC\", \"order_limit\": 3, \"required_sql_keywords\": [\"ORDER BY\", \"LIMIT\"], \"fix_hint\": \"Add ORDER BY total_sales DESC LIMIT 3.\"},\n"
        "  \"scale\": {\"applicable\": false},\n"
        "  \"boundary\": {\"applicable\": false}\n"
        "}\n\n"
        "No-test example:\n"
        "{\n"
        "  \"null\": {\"applicable\": false},\n"
        "  \"duplicate\": {\"applicable\": false},\n"
        "  \"ordering\": {\"applicable\": false},\n"
        "  \"scale\": {\"applicable\": false},\n"
        "  \"boundary\": {\"applicable\": false}\n"
        "}\n\n"
        "━━━ WHEN TO SET EACH FLAG TRUE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "null.applicable=true: question asks for attributes that may be sparsely populated\n"
        "  (contact info, descriptions, bios, website URLs, secondary fields) OR schema has\n"
        "  nullable output columns OR query likely uses a LEFT JOIN.\n"
        "  Example:\n"
        "    Question: 'List the full name and email address of every librarian.'\n"
        "    Schema: librarians(id, name, email) — email is nullable\n"
        "    → {\"null\": {\"applicable\": true, \"check_columns\": [\"name\", \"email\"],\n"
        "                \"fix_hint\": \"Ensure SELECT returns non-NULL name and email.\"}}\n\n"
        "duplicate.applicable=true: question lists entities (not aggregates) AND the query\n"
        "  joins to a one-to-many related table.\n"
        "  Example:\n"
        "    Question: 'List the names of all customers who have placed at least one order.'\n"
        "    Schema: customers(id, name), orders(id, customer_id, amount)\n"
        "    → {\"duplicate\": {\"applicable\": true,\n"
        "                     \"verification_sql\": \"SELECT COUNT(DISTINCT id) FROM customers\",\n"
        "                     \"fix_hint\": \"Add DISTINCT or use EXISTS/IN subquery.\"}}\n\n"
        "ordering.applicable=true: question uses ranking/superlative language.\n"
        "  Signals: 'top N', 'bottom N', 'highest', 'lowest', 'best', 'worst', 'most', 'fewest',\n"
        "           'ranked', 'who has the most/least', 'which X has the highest/lowest Y'\n"
        "  Example (explicit count):\n"
        "    Question: 'What are the top 3 best-selling products this year?'\n"
        "    → {\"ordering\": {\"applicable\": true, \"order_by_column\": \"total_sales\",\n"
        "                    \"order_by_direction\": \"DESC\", \"order_limit\": 3,\n"
        "                    \"required_sql_keywords\": [\"ORDER BY\", \"LIMIT\"],\n"
        "                    \"fix_hint\": \"Add ORDER BY total_sales DESC LIMIT 3.\"}}\n\n"
        "  Example (superlative — single entity):\n"
        "    Question: 'Which hospital has the lowest average wait time?'\n"
        "    → {\"ordering\": {\"applicable\": true, \"order_by_column\": \"avg_wait_time\",\n"
        "                    \"order_by_direction\": \"ASC\", \"order_limit\": 1,\n"
        "                    \"required_sql_keywords\": [\"ORDER BY\", \"LIMIT\"],\n"
        "                    \"fix_hint\": \"Add ORDER BY avg_wait_time ASC LIMIT 1.\"}}\n\n"
        "scale.applicable=true: result has a tight, well-known numeric range.\n"
        "  ONLY for: percentages (0–100), probabilities (0–1), ratings on fixed scales (1–5, 0–10),\n"
        "            ages (0–120). NOT for open-ended counts, sums, or averages.\n"
        "  Example:\n"
        "    Question: 'What is the average review rating for each restaurant?'\n"
        "    → {\"scale\": {\"applicable\": true, \"numeric_min\": 1, \"numeric_max\": 5,\n"
        "                 \"fix_hint\": \"Verify AVG(rating) is between 1 and 5.\"}}\n\n"
        "boundary.applicable=true: question defines a specific bounded time window where an\n"
        "  off-by-one boundary (wrong quarter, wrong year span) would change the answer.\n"
        "  NOT for simple year-equality ('in 2015') or open-ended conditions ('after 2015').\n"
        "  Example:\n"
        "    Question: 'How many prescriptions were issued in the first quarter of 2022?'\n"
        "    → {\"boundary\": {\"applicable\": true,\n"
        "                    \"boundary_description\": \"Q1 2022 (January 1 - March 31, 2022)\",\n"
        "                    \"expected_outcome\": \"WHERE issue_date BETWEEN 2022-01-01 AND 2022-03-31\",\n"
        "                    \"fix_hint\": \"Add WHERE issue_date BETWEEN '2022-01-01' AND '2022-03-31'\"}}\n\n"
        "━━━ RULES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "- ALWAYS include all 5 top-level keys (null, duplicate, ordering, scale, boundary).\n"
        "- Populate data fields ONLY for tests where applicable=true.\n"
        "- Do NOT include a grain test — that is generated by a separate call.\n"
        "- For boundary and scale, all signal conditions must hold.\n"
        "- For null, duplicate, and ordering, a single clear signal is sufficient.\n"
        "- When a test is applicable but required data cannot be determined, set applicable=false.\n"
        "- All verification_sql fields must be valid SQLite SELECT queries against raw database tables.\n"
        "- fix_hint must be concrete: name specific SQL clauses or expressions to add or change.\n"
    ),
    cache=True,
)

# ---------------------------------------------------------------------------
# Column alignment tool — unchanged
# ---------------------------------------------------------------------------

_COLUMN_ALIGNMENT_TOOL = ToolParam(
    name="column_alignment_spec",
    description=(
        "Specify the exact number of SELECT columns a correct SQL answer must produce "
        "for the given natural-language question."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "reasoning": {
                "type": "string",
                "description": (
                    "First, restate in one paragraph what the question is asking to output — "
                    "identify every distinct output item explicitly (not filters, joins, or ordering "
                    "unless they become SELECT columns). "
                    "Then, based on your elaboration, explain how many SELECT columns are needed."
                ),
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": (
                    "'high' — question explicitly lists every output column. "
                    "'medium' — confident in count but wording is implicit. "
                    "'low' — genuinely ambiguous (e.g. 'show all details'); test will be skipped."
                ),
            },
            "column_descriptions": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional short semantic labels for each SELECT column. "
                    "Examples: ['student name', 'average GPA']."
                ),
            },
            "expected_column_count": {
                "type": "integer",
                "description": "Exact count of SELECT columns the correct answer must produce (>= 1).",
            },
        },
        "required": ["reasoning", "confidence", "expected_column_count"],
    },
)

_COLUMN_ALIGNMENT_SYSTEM = CacheableText(
    text=(
        "Count exactly how many SELECT columns a correct SQL answer must produce for the question.\n\n"
        "In the reasoning field:\n"
        "  1. Restate in one paragraph what the question is asking to output. "
        "Identify every distinct output item explicitly.\n"
        "  2. Based on that elaboration, state how many SELECT columns are needed.\n\n"
        "RULES:\n"
        "- Only count SELECT output columns. "
        "Ignore columns used only in WHERE / ORDER BY / JOIN.\n"
        "- 'Show all details / everything about X' → confidence: low (column count undefined).\n\n"
        "Call column_alignment_spec with your reasoning, confidence, and expected_column_count."
    ),
    cache=True,
)

# ---------------------------------------------------------------------------
# Backward-compat aliases (for existing test patches and imports)
# ---------------------------------------------------------------------------

_PLAN_SCHEMA = _OPTIONAL_TESTS_SCHEMA  # new name
_PLAN_SYSTEM = _OPTIONAL_TESTS_SYSTEM

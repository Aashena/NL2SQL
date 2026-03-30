"""
Test-type sets for the semantic verification system.

The test-type frozensets define which checks are cheap (no LLM) versus expensive
(LLM-judged), and are referenced both by the evaluation loop and by the LLM
plan-generation tool schema.
"""

_CHEAP_TESTS = frozenset({
    "grain", "null", "duplicate", "ordering", "scale", "column_alignment"
})
_EXPENSIVE_TESTS = frozenset({
    "boundary", "symmetry"
})
_ALL_TEST_TYPES = _CHEAP_TESTS | _EXPENSIVE_TESTS

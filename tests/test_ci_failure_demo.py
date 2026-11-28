"""DELIBERATELY FAILING test - only to show that CI blocks a merge (evidence for the report).
This file lives on the branch demo/ci-failure only; that pull request is closed, never merged."""


def test_failing_quality_gate_blocks_merge():
    assert 1 + 1 == 3

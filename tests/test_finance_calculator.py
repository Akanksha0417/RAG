import pytest

from app.agentic_tools import _safe_eval_arithmetic


def test_basic_arithmetic():
    assert _safe_eval_arithmetic("1500 * 4") == 6000.0


def test_operator_precedence():
    assert _safe_eval_arithmetic("10 + 5 * 2") == 20.0


def test_division():
    assert _safe_eval_arithmetic("100 / 4") == 25.0


def test_rejects_unsafe_expression():
    with pytest.raises(ValueError):
        _safe_eval_arithmetic("__import__('os').system('whoami')")


def test_rejects_unsupported_operator():
    with pytest.raises(ValueError):
        _safe_eval_arithmetic("7 // 2")


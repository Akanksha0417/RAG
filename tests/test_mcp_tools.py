from mcp_server.server import finance_calculator
import json


def test_finance_calculator_roi():
    result = json.loads(
        finance_calculator(
            operation="roi",
            initial_value=1000,
            final_value=1250,
        )
    )
    assert result["roi_percent"] == 25.0


def test_finance_calculator_arithmetic():
    result = json.loads(
        finance_calculator(
            operation="arithmetic",
            expression="(10 + 5) * 2",
        )
    )
    assert result["result"] == 30.0


def test_finance_calculator_cagr():
    result = json.loads(
        finance_calculator(
            operation="cagr",
            initial_value=100,
            final_value=121,
            periods=2,
        )
    )
    assert result["cagr_percent"] == 10.0

from src.tools import calculate_refund_estimate, get_customer, get_order
import pytest

def test_valid_refund_estimate():
    test_valid_result = calculate_refund_estimate(100.0, 25.0)
    assert test_valid_result["refund_estimate"] == 25.0

def test_negative_amount():
    with pytest.raises(ValueError):
        calculate_refund_estimate(-100.0, 25.0)

def test_negative_refund():
    with pytest.raises(ValueError):
        calculate_refund_estimate(100.0, -25.0)

def test_refund_exceeds_amount():
    with pytest.raises(ValueError):
        calculate_refund_estimate(100.0, 125.0)

def test_get_existing_customer():
    customer_profile = get_customer("C001")
    assert customer_profile["name"]

def test_get_missing_customer():
    customer_profile = get_customer("C003")
    assert customer_profile["error"]

def test_get_existing_order():
    order = get_order("0101")
    assert order["customer_id"]

def test_get_missing_order():
    order = get_order("0102")
    assert order["error"]
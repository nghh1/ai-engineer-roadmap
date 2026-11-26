CUSTOMERS = {
    "C001": {
        "name": "May",
        "plan": "pro",
        "status": "suspended"
    },
    "C002": {
        "name": "John",
        "plan": "plus",
        "status": "active"
    }
}
ORDERS = {
    "0100": {
        "customer_id": "C001",
        "amount": 100.00,
        "status": "delivered"
    },
    "0101": {
        "customer_id": "C002",
        "amount": 20.00,
        "status": "processing"
    }
}

def get_customer(customer_id: str) -> dict:
    customer_profile = CUSTOMERS.get(customer_id)
    if customer_profile is None:
        return {"customer_id": customer_id, "error": "customer profile not found."}
    return {"customer_id": customer_id, **customer_profile}

def get_order(order_id: str) -> dict:
    order = ORDERS.get(order_id)
    if order is None:
        return {"order_id": order_id, "error": "order not found."}
    return {"order_id": order_id, **order}

def calculate_refund_estimate(amount: float, percent: float) -> dict:
    if amount <= 0:
        raise ValueError("refund amount must be positive.")
    if not 0 <= percent <= 100:
        raise ValueError("refund percentage must be between 0 and 100.")
    refund = amount * percent / 100
    return {"amount": amount, "percent": percent, "refund_estimate": round(refund, 2)}

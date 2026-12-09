import requests

def test_structuring():
    print("Testing Structuring Rule (Repeated 20k transactions)")
    for i in range(5):
        res = requests.post("http://127.0.0.1:5000/api/transaction", json={
            "sender_id": "ACC_TEST_SENDER",
            "receiver_id": "ACC_TEST_RECEIVER",
            "amount": 100000 + i * 10000   # Needs to exceed 5L total but < 5L individually
        })
        data = res.json()
        tx = data['transaction']
        print(f"Tx {i+1}: Amount: {tx['amount']} -> Suspicious: {tx['is_suspicious']}, Hybrid Score: {tx['hybrid_score']}")
        if "structuring" in tx.get('triggered_rules', []):
            print("  --> STRUCTURING TRIGGERED!")

test_structuring()

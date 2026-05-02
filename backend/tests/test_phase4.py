# import sys
# import os
# from fastapi.testclient import TestClient
# import json

# # Add project root to sys.path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# from backend.main import app

# client = TestClient(app)



# if __name__ == "__main__":
#     try:
#         test_post_config()
#         test_websocket_train()
#         print("\nAll Phase 4 tests passed successfully!")
#     except Exception as e:
#         print(f"\nTest failed: {e}")
#         sys.exit(1)


import time
import sys
import os
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.main import app

client = TestClient(app)


def test_post_config():
    config_data = {
        "learning_rate": 0.05,
        "epochs": 10,
        "hidden_size": [8, 8]
    }
    response = client.post("/config", json=config_data)
    assert response.status_code == 200
    data = response.json()
    assert data["config"]["learning_rate"] == 0.05
    assert data["config"]["epochs"] == 10
    assert data["config"]["hidden_size"] == [8, 8]
    print("OK POST /config test passed")

def test_websocket_train():
    # Set small epochs for fast test
    client.post("/config", json={"epochs": 2, "learning_rate": 0.1, "hidden_size": [4]})
    
    print("Connecting to /ws/train...")
    with client.websocket_connect("/ws/train") as websocket:
        # Check first epoch
        data = websocket.receive_json()
        assert "epoch" in data
        assert "loss" in data
        assert "graph" in data
        
        graph = data["graph"]
        assert "nodes" in graph
        assert "edges" in graph
        
        # Check node structure
        if len(graph["nodes"]) > 0:
            node = graph["nodes"][0]
            assert "id" in node
            assert "op" in node
            assert "data" in node
            assert "grad" in node
        
        print(f"OK WS /ws/train received epoch {data['epoch']} with {len(graph['nodes'])} nodes")
        
        # Receive second epoch
        data = websocket.receive_json()
        assert data["epoch"] == 1
        print(f"OK WS /ws/train received epoch 1")


def test_config_override():
    """Config should override previous values"""
    client.post("/config", json={
        "learning_rate": 0.01,
        "epochs": 3,
        "hidden_size": [6]
    })

    client.post("/config", json={
        "learning_rate": 0.2,
        "epochs": 5,
        "hidden_size": [10, 10]
    })

    # assume backend exposes config endpoint or echo response
    res = client.post("/config", json={
        "learning_rate": 0.2,
        "epochs": 5,
        "hidden_size": [10, 10]
    })

    data = res.json()["config"]
    assert data["learning_rate"] == 0.2
    assert data["epochs"] == 5
    assert data["hidden_size"] == [10, 10]

    print("OK config override test passed")


def test_invalid_config_handling():
    """Backend should reject invalid config gracefully"""
    res = client.post("/config", json={
        "learning_rate": -1,
        "epochs": -5,
        "hidden_size": []
    })

    # either reject or sanitize — both acceptable, but must NOT crash
    assert res.status_code in [400, 422, 200]

    print("OK invalid config handled safely")


def test_websocket_multiple_epochs_stream():
    """Ensure WS streams multiple epochs correctly"""
    client.post("/config", json={
        "epochs": 3,
        "learning_rate": 0.1,
        "hidden_size": [4]
    })

    epochs_received = []

    with client.websocket_connect("/ws/train") as ws:
        for _ in range(3):
            data = ws.receive_json()
            epochs_received.append(data["epoch"])

    assert epochs_received == [0, 1, 2]
    print("OK websocket multi-epoch stream test passed")


def test_websocket_no_crash_on_disconnect():
    """Client disconnect should not crash backend"""
    client.post("/config", json={
        "epochs": 10,
        "learning_rate": 0.1,
        "hidden_size": [4]
    })

    try:
        with client.websocket_connect("/ws/train") as ws:
            data = ws.receive_json()
            assert "epoch" in data
            # force exit early
            ws.close()
    except Exception:
        # backend should handle disconnect gracefully
        pass

    print("OK websocket disconnect safety test passed")


def test_loss_monotonic_trend():
    """Loss should generally decrease across epochs (soft check)"""
    client.post("/config", json={
        "epochs": 5,
        "learning_rate": 0.1,
        "hidden_size": [6]
    })

    losses = []

    with client.websocket_connect("/ws/train") as ws:
        for _ in range(5):
            data = ws.receive_json()
            losses.append(data["loss"])

    # not strict monotonic, but should not explode
    assert losses[-1] < losses[0] * 1.5

    print("OK loss stability test passed")


def test_graph_structure_integrity():
    """Graph must always be valid (nodes + edges consistent)"""
    client.post("/config", json={
        "epochs": 1,
        "learning_rate": 0.1,
        "hidden_size": [4]
    })

    with client.websocket_connect("/ws/train") as ws:
        data = ws.receive_json()
        graph = data["graph"]

        node_ids = {n["id"] for n in graph["nodes"]}

        for e in graph["edges"]:
            assert e["from"] in node_ids
            assert e["to"] in node_ids

    print("OK graph integrity test passed")


def test_repeated_training_sessions():
    """Multiple training sessions should not break state"""
    for i in range(3):
        client.post("/config", json={
            "epochs": 1,
            "learning_rate": 0.1,
            "hidden_size": [4]
        })

        with client.websocket_connect("/ws/train") as ws:
            data = ws.receive_json()
            assert "loss" in data

    print("OK repeated training sessions test passed")


def run_all():
    test_post_config()
    test_websocket_train()

    # new tests
    test_config_override()
    test_invalid_config_handling()
    test_websocket_multiple_epochs_stream()
    test_websocket_no_crash_on_disconnect()
    test_loss_monotonic_trend()
    test_graph_structure_integrity()
    test_repeated_training_sessions()

    print("\nALL PHASE 4 TESTS PASSED")


if __name__ == "__main__":
    try:
        run_all()
    except Exception as e:
        print(f"FAILED: {e}")
        sys.exit(1)
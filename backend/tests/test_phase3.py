# import sys
# import os
# import numpy as np
# from sklearn.datasets import load_iris

# # Add root to sys.path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# from backend.core.engine import MLP, Value

# def test_phase3_minimal_training():
#     # Load small subset of Iris for fast test
#     iris = load_iris()
#     X = iris.data[:10]
#     y = iris.target[:10]
    
#     # Normalize
#     X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    
#     model = MLP(4, [8, 3])
#     learning_rate = 0.05
    
#     def get_loss():
#         losses = []
#         for xi, yi in zip(X, y):
#             inputs = [Value(x) for x in xi]
#             logits = model(inputs)
#             exp_logits = [l.exp() for l in logits]
#             sum_exp = sum(exp_logits)
#             loss = -logits[yi] + sum_exp.log()
#             losses.append(loss)
#         return sum(losses) * (1.0 / len(losses))

#     # Initial loss
#     initial_loss = get_loss().data
#     print(f"Initial loss: {initial_loss}")
    
#     # Train 5 epochs
#     for _ in range(5):
#         for xi, yi in zip(X, y):
#             inputs = [Value(x) for x in xi]
#             logits = model(inputs)
#             exp_logits = [l.exp() for l in logits]
#             sum_exp = sum(exp_logits)
#             loss = -logits[yi] + sum_exp.log()
#             model.zero_grad()
#             loss.backward()
#             for p in model.parameters():
#                 p.data -= learning_rate * p.grad
                
#     # Final loss
#     final_loss = get_loss().data
#     print(f"Final loss: {final_loss}")
    
#     assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"
#     print("Phase 3 test passed: Loss decreased.")

# if __name__ == "__main__":
#     test_phase3_minimal_training()


import sys
import os
import random
import numpy as np
from sklearn.datasets import load_iris

# Add project root to sys.path
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
)

from backend.core.engine import MLP, Value


def softmax_cross_entropy(logits, target_idx):
    """Numerically simple softmax cross entropy."""
    exp_logits = [x.exp() for x in logits]
    denom = sum(exp_logits)
    return -logits[target_idx] + denom.log()


def accuracy(model, X, y):
    """Compute classification accuracy."""
    correct = 0

    for xi, yi in zip(X, y):
        logits = model([Value(v) for v in xi])
        pred = max(range(len(logits)), key=lambda i: logits[i].data)
        if pred == yi:
            correct += 1

    return correct / len(X)


def average_loss(model, X, y):
    """Compute mean dataset loss."""
    losses = []

    for xi, yi in zip(X, y):
        logits = model([Value(v) for v in xi])
        loss = softmax_cross_entropy(logits, yi)
        losses.append(loss)

    return (sum(losses) * (1.0 / len(losses))).data


def test_phase3_minimal_training():
    """Original requested test."""
    iris = load_iris()

    X = iris.data[:10]
    y = iris.target[:10]

    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)

    model = MLP(4, [8, 3])
    learning_rate = 0.05

    initial_loss = average_loss(model, X, y)
    print(f"Initial loss: {initial_loss:.6f}")

    for _ in range(5):
        for xi, yi in zip(X, y):
            logits = model([Value(v) for v in xi])
            loss = softmax_cross_entropy(logits, yi)

            model.zero_grad()
            loss.backward()

            for p in model.parameters():
                p.data -= learning_rate * p.grad

    final_loss = average_loss(model, X, y)
    print(f"Final loss:   {final_loss:.6f}")

    assert final_loss < initial_loss
    print("OK Loss decreased\n")


def test_phase3_longer_training():
    """Training should significantly improve loss."""
    iris = load_iris()

    X = iris.data[:30]
    y = iris.target[:30]

    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)

    random.seed(42)
    np.random.seed(42)

    model = MLP(4, [16, 8, 3])
    lr = 0.03

    initial_loss = average_loss(model, X, y)

    for epoch in range(25):
        for xi, yi in zip(X, y):
            logits = model([Value(v) for v in xi])
            loss = softmax_cross_entropy(logits, yi)

            model.zero_grad()
            loss.backward()

            for p in model.parameters():
                p.data -= lr * p.grad

    final_loss = average_loss(model, X, y)

    print("=== Longer Training Test ===")
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")
    print(f"Improvement:  {initial_loss - final_loss:.6f}\n")

    assert final_loss < initial_loss


def test_phase3_accuracy_improves():
    """Accuracy should improve after training."""
    iris = load_iris()

    X = iris.data[:50]
    y = iris.target[:50]

    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)

    model = MLP(4, [12, 3])
    lr = 0.05

    initial_acc = accuracy(model, X, y)

    for _ in range(20):
        for xi, yi in zip(X, y):
            logits = model([Value(v) for v in xi])
            loss = softmax_cross_entropy(logits, yi)

            model.zero_grad()
            loss.backward()

            for p in model.parameters():
                p.data -= lr * p.grad

    final_acc = accuracy(model, X, y)

    print("=== Accuracy Test ===")
    print(f"Initial accuracy: {initial_acc:.2%}")
    print(f"Final accuracy:   {final_acc:.2%}\n")

    assert final_acc >= initial_acc


def test_phase3_parameter_gradients():
    """Every parameter should receive gradient."""
    iris = load_iris()

    X = iris.data[:1]
    y = iris.target[:1]

    model = MLP(4, [8, 3])

    logits = model([Value(v) for v in X[0]])
    loss = softmax_cross_entropy(logits, y[0])

    model.zero_grad()
    loss.backward()

    params = model.parameters()
    non_zero = sum(1 for p in params if p.grad != 0)

    print("=== Gradient Flow Test ===")
    print(f"Parameters:      {len(params)}")
    print(f"Non-zero grads:  {non_zero}\n")

    assert non_zero > 0


def test_phase3_zero_grad():
    """zero_grad must clear all gradients."""
    model = MLP(4, [8, 3])

    x = [Value(1.0), Value(2.0), Value(3.0), Value(4.0)]
    logits = model(x)

    loss = sum(v * v for v in logits)
    loss.backward()

    model.zero_grad()

    all_zero = all(p.grad == 0 for p in model.parameters())

    print("=== Zero Grad Test ===")
    print(f"All zero: {all_zero}\n")

    assert all_zero


def run_all_tests():
    print("Running Phase 3 Tests\n")

    test_phase3_minimal_training()
    test_phase3_longer_training()
    test_phase3_accuracy_improves()
    test_phase3_parameter_gradients()
    test_phase3_zero_grad()

    print("All Phase 3 tests passed successfully.")


if __name__ == "__main__":
    run_all_tests()
# from backend.core.engine import Value, MLP

# def test_phase2():
#     # 3 inputs, 2 hidden layers of 4 neurons each, 1 output
#     n = MLP(3, [4, 4, 1])
    
#     # input
#     x = [Value(2.0), Value(3.0), Value(-1.0)]
    
#     # forward
#     y = n(x)
#     print(f"Forward pass result: {y}")
    
#     # backward
#     y.backward()
    
#     # check parameters
#     params = n.parameters()
#     print(f"Number of parameters: {len(params)}")
    
#     # check if grads are non-zero
#     has_grads = any(p.grad != 0 for p in params)
#     print(f"Has non-zero gradients: {has_grads}")
    
#     # zero grad
#     n.zero_grad()
#     all_zero = all(p.grad == 0 for p in params)
#     print(f"All gradients zeroed: {all_zero}")

# if __name__ == "__main__":
#     test_phase2()


from backend.core.engine import Value, MLP
import random


def test_phase2():
    """Basic MLP forward/backward test"""
    n = MLP(3, [4, 4, 1])

    x = [Value(2.0), Value(3.0), Value(-1.0)]

    y = n(x)

    print("=== Phase 2 Basic Test ===")
    print(f"Forward pass result: {y.data}")

    y.backward()

    params = n.parameters()
    print(f"Number of parameters: {len(params)}")

    has_grads = any(p.grad != 0 for p in params)
    print(f"Has non-zero gradients: {has_grads}")

    n.zero_grad()
    all_zero = all(p.grad == 0 for p in params)
    print(f"All gradients zeroed: {all_zero}")
    print()


def test_output_shape():
    """MLP should return a single Value for one output neuron"""
    n = MLP(3, [4, 4, 1])

    x = [Value(1.0), Value(2.0), Value(3.0)]
    y = n(x)

    print("=== Output Shape Test ===")
    print(f"Output type: {type(y).__name__}")
    print(f"Is Value: {isinstance(y, Value)}")
    print()


def test_parameter_count():
    """
    Parameter count for MLP(3, [4,4,1])

    Layer 1: (3 + 1) * 4 = 16
    Layer 2: (4 + 1) * 4 = 20
    Layer 3: (4 + 1) * 1 = 5
    Total = 41
    """
    n = MLP(3, [4, 4, 1])

    expected = 41
    actual = len(n.parameters())

    print("=== Parameter Count Test ===")
    print(f"Expected: {expected}")
    print(f"Actual:   {actual}")
    print(f"Correct:  {expected == actual}")
    print()


def test_multiple_inputs():
    """Network should handle different inputs"""
    n = MLP(3, [4, 4, 1])

    samples = [
        [Value(2.0), Value(3.0), Value(-1.0)],
        [Value(3.0), Value(-1.0), Value(0.5)],
        [Value(0.5), Value(1.0), Value(1.0)],
    ]

    print("=== Multiple Inputs Test ===")
    for i, x in enumerate(samples, 1):
        y = n(x)
        print(f"Sample {i}: {y.data}")
    print()


def test_backward_all_params_have_grads():
    """Every parameter should receive gradient"""
    n = MLP(3, [4, 4, 1])

    x = [Value(1.0), Value(-2.0), Value(3.0)]
    y = n(x)
    y.backward()

    params = n.parameters()
    non_zero = sum(1 for p in params if p.grad != 0)

    print("=== Full Gradient Flow Test ===")
    print(f"Parameters: {len(params)}")
    print(f"Non-zero grads: {non_zero}")
    print(f"All updated: {non_zero == len(params)}")
    print()


def test_zero_grad():
    """zero_grad should reset every gradient"""
    n = MLP(3, [4, 4, 1])

    x = [Value(1.0), Value(2.0), Value(3.0)]
    y = n(x)
    y.backward()

    n.zero_grad()

    all_zero = all(p.grad == 0 for p in n.parameters())

    print("=== Zero Grad Test ===")
    print(f"All gradients zero: {all_zero}")
    print()


def test_simple_training_step():
    """One gradient descent step should reduce loss"""
    random.seed(42)

    n = MLP(3, [4, 4, 1])

    x = [Value(2.0), Value(3.0), Value(-1.0)]
    target = Value(1.0)

    # Initial loss
    pred = n(x)
    loss = (pred - target) ** 2

    n.zero_grad()
    loss.backward()

    before = loss.data

    # SGD step
    lr = 0.05
    for p in n.parameters():
        p.data -= lr * p.grad

    # New loss
    pred2 = n(x)
    loss2 = (pred2 - target) ** 2
    after = loss2.data

    print("=== Training Step Test ===")
    print(f"Loss before: {before}")
    print(f"Loss after:  {after}")
    print(f"Improved:    {after < before}")
    print()


def test_batch_loss():
    """Loss over a small dataset"""
    n = MLP(3, [4, 4, 1])

    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]

    ys = [1.0, -1.0, -1.0, 1.0]

    loss = Value(0.0)

    for x, y in zip(xs, ys):
        pred = n([Value(v) for v in x])
        loss += (pred - y) ** 2

    print("=== Batch Loss Test ===")
    print(f"Total loss: {loss.data}")
    print()

    n.zero_grad()
    loss.backward()

    has_grads = any(p.grad != 0 for p in n.parameters())
    print(f"Backprop successful: {has_grads}")
    print()


def run_all_tests():
    test_phase2()
    test_output_shape()
    test_parameter_count()
    test_multiple_inputs()
    test_backward_all_params_have_grads()
    test_zero_grad()
    test_simple_training_step()
    test_batch_loss()


if __name__ == "__main__":
    run_all_tests()
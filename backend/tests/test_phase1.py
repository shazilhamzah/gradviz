# from backend.core.engine import Value

# def test_phase1():
#     # inputs a, b
#     a = Value(-2.0)
#     b = Value(3.0)
    
#     # expression
#     c = a + b              # -2 + 3 = 1
#     d = a * b + b**3       # -2*3 + 3**3 = -6 + 27 = 21
#     c += c + 1             # 1 + 1 + 1 = 3
#     e = c - d              # 3 - 21 = -18
#     f = e.tanh()           # tanh(-18) ~ -1
#     g = f.relu()           # relu(~-1) = 0
    
#     print(f"Forward pass result: {g.data}")
    
#     # backward
#     g.backward()
    
#     print("Gradients:")
#     print(f"a.grad: {a.grad}")
#     print(f"b.grad: {b.grad}")

# if __name__ == "__main__":
#     test_phase1()


from backend.core.engine import Value
import math


def test_phase1():
    """Basic arithmetic + tanh + relu"""
    a = Value(-2.0)
    b = Value(3.0)

    c = a + b
    d = a * b + b**3
    c += c + 1
    e = c - d
    f = e.tanh()
    g = f.relu()

    print("=== Test Phase 1 ===")
    print(f"Forward pass result: {g.data}")

    g.backward()

    print("Gradients:")
    print(f"a.grad: {a.grad}")
    print(f"b.grad: {b.grad}")
    print()


def test_addition():
    """Simple addition gradient"""
    a = Value(2.0)
    b = Value(3.0)

    c = a + b
    c.backward()

    print("=== Addition Test ===")
    print(f"Output: {c.data}")
    print(f"a.grad: {a.grad} (expected: 1.0)")
    print(f"b.grad: {b.grad} (expected: 1.0)")
    print()


def test_multiplication():
    """Simple multiplication gradient"""
    a = Value(4.0)
    b = Value(-2.0)

    c = a * b
    c.backward()

    print("=== Multiplication Test ===")
    print(f"Output: {c.data}")
    print(f"a.grad: {a.grad} (expected: -2.0)")
    print(f"b.grad: {b.grad} (expected: 4.0)")
    print()


def test_power():
    """Power rule"""
    x = Value(3.0)

    y = x**4
    y.backward()

    print("=== Power Test ===")
    print(f"Output: {y.data} (expected: 81)")
    print(f"x.grad: {x.grad} (expected: 108)")
    print()


def test_tanh():
    """Tanh derivative"""
    x = Value(0.5)

    y = x.tanh()
    y.backward()

    expected_grad = 1 - math.tanh(0.5) ** 2

    print("=== Tanh Test ===")
    print(f"Output: {y.data}")
    print(f"x.grad: {x.grad}")
    print(f"Expected: {expected_grad}")
    print()


def test_relu_positive():
    """ReLU on positive input"""
    x = Value(5.0)

    y = x.relu()
    y.backward()

    print("=== ReLU Positive Test ===")
    print(f"Output: {y.data} (expected: 5)")
    print(f"x.grad: {x.grad} (expected: 1)")
    print()


def test_relu_negative():
    """ReLU on negative input"""
    x = Value(-5.0)

    y = x.relu()
    y.backward()

    print("=== ReLU Negative Test ===")
    print(f"Output: {y.data} (expected: 0)")
    print(f"x.grad: {x.grad} (expected: 0)")
    print()


def test_complex_graph():
    """More realistic neural-network style graph"""
    x1 = Value(2.0)
    x2 = Value(0.0)

    w1 = Value(-3.0)
    w2 = Value(1.0)

    b = Value(6.8813735870195432)

    x1w1 = x1 * w1
    x2w2 = x2 * w2
    n = x1w1 + x2w2 + b
    o = n.tanh()

    o.backward()

    print("=== Complex Graph Test ===")
    print(f"Output: {o.data} (expected: ~0.7071)")
    print(f"x1.grad: {x1.grad}")
    print(f"x2.grad: {x2.grad}")
    print(f"w1.grad: {w1.grad}")
    print(f"w2.grad: {w2.grad}")
    print(f"b.grad: {b.grad}")
    print()


def test_gradient_accumulation():
    """Ensure shared nodes accumulate gradients correctly"""
    a = Value(3.0)

    b = a + a
    c = b + a

    c.backward()

    print("=== Gradient Accumulation Test ===")
    print(f"Output: {c.data} (expected: 9)")
    print(f"a.grad: {a.grad} (expected: 3)")
    print()


def run_all_tests():
    test_phase1()
    test_addition()
    test_multiplication()
    test_power()
    test_tanh()
    test_relu_positive()
    test_relu_negative()
    test_complex_graph()
    test_gradient_accumulation()


if __name__ == "__main__":
    run_all_tests()
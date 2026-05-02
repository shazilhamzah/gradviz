import numpy as np
from sklearn.datasets import load_iris
import sys
import os

# Add root to sys.path to support 'backend.core.engine' import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.core.engine import MLP, Value

def train():
    # Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Normalize inputs
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    # Define MLP: 4 inputs, 2 hidden layers of 16, 3 outputs
    model = MLP(4, [16, 16, 3])

    print("Starting training (SGD)...", flush=True)
    learning_rate = 0.01 # Lower LR for SGD

    for epoch in range(201):
        epoch_loss = 0
        
        # Shuffle for SGD
        indices = np.random.permutation(len(X))
        
        for i in indices:
            xi, yi = X[i], y[i]
            
            # Convert input to Value objects
            inputs = [Value(x) for x in xi]
            
            # Forward pass
            logits = model(inputs)
            
            # Cross Entropy Loss
            exp_logits = [l.exp() for l in logits]
            sum_exp = sum(exp_logits)
            loss = -logits[yi] + sum_exp.log()
            
            epoch_loss += loss.data
            
            # Backward pass (per sample for speed)
            model.zero_grad()
            loss.backward()
            
            # Update parameters
            for p in model.parameters():
                p.data -= learning_rate * p.grad
        
        if epoch % 10 == 0:
            avg_loss = epoch_loss / len(X)
            print(f"Epoch {epoch:3d} | Avg Loss: {avg_loss:.4f}", flush=True)

if __name__ == "__main__":
    train()

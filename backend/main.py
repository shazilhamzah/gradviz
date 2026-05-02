from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.core.engine import MLP, Value
from sklearn.datasets import load_iris, load_diabetes
import numpy as np
import asyncio
import uvicorn
import os
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TrainConfig(BaseModel):
    learning_rate: float = 0.01
    epochs: int = 100
    hidden_size: list[int] = [4, 4]
    graph_depth: int = 2
    max_samples: int = 60
    dataset: str = 'iris'   # 'iris' | 'diabetes' | 'xor'

class SurgeryRequest(BaseModel):
    node_id: str
    action: str     # 'zero' | 'scale'
    factor: float = 1.0

state = {
    "config": TrainConfig(),
    "active_bug": None,
    "paused": False,
    "resume_event": None,
    "params": {},
}

def evt() -> asyncio.Event:
    if state["resume_event"] is None:
        e = asyncio.Event()
        e.set()
        state["resume_event"] = e
    return state["resume_event"]

def load_dataset(name):
    if name == 'iris':
        d = load_iris()
        X = d.data; y = d.target
        X = (X - X.mean(0)) / X.std(0)
        return X, y, 4, 3, 'multiclass'
    elif name == 'diabetes':
        d = load_diabetes()
        X = d.data; y = d.target
        X = (X - X.mean(0)) / (X.std(0) + 1e-8)
        y = (y - y.mean()) / (y.std() + 1e-8)
        return X, y, 10, 1, 'regression'
    elif name == 'xor':
        X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
        y = np.array([0,1,1,0])
        return X, y, 2, 1, 'binary'
    elif name == 'tiny':
        X = np.array([[0.5]], dtype=float)
        y = np.array([1.0])
        return X, y, 1, 1, 'regression'
    raise ValueError(name)

def serialize_param_graph(model, depth_limit=2):
    nodes_out, edges_out, seen = [], [], set()

    def add(v, depth=0, layer_idx=0):
        vid = str(id(v))
        if vid in seen or depth > depth_limit: return
        seen.add(vid)
        nodes_out.append({"id": vid, "op": v._op, "label": v.label,
                          "data": round(float(v.data), 4), "grad": round(float(v.grad), 4),
                          "layer": layer_idx})
        for c in v._prev:
            edges_out.append({"from": str(id(c)), "to": vid})
            add(c, depth+1, layer_idx)

    for li, layer in enumerate(model.layers):
        for neuron in layer.neurons:
            for p in neuron.parameters():
                add(p, depth=0, layer_idx=li)

    return {"nodes": nodes_out, "edges": edges_out, "num_layers": len(model.layers)}

def compute_loss(out, yi, task, bug):
    if task == 'multiclass':
        logits = out if isinstance(out, list) else [out]
        if bug == 'wrong_activation':
            logits = [l * 0 for l in logits]
        # Numerical stability: subtract max logit
        max_val = max(l.data for l in logits)
        exps = [(l - max_val).exp() for l in logits]
        s = sum(exps)
        # Cross-entropy: -logit_y + log(sum(exp(logits)))
        # Add epsilon to prevent log(0)
        return -logits[int(yi)] + (s + 1e-10).log() + max_val
    elif task == 'binary':
        logit = out[0] if isinstance(out, list) else out
        yi_v = float(yi)
        # Log-loss for binary
        if yi_v == 1:
            return (Value(1.0) + (logit * -1).exp() + 1e-10).log()
        return (Value(1.0) + logit.exp() + 1e-10).log()
    else:  # regression
        pred = out[0] if isinstance(out, list) else out
        diff = pred - Value(float(yi))
        return diff * diff

# ── endpoints ──────────────────────────────────────────────────────────────


@app.post("/config")
async def update_config(config: TrainConfig):
    state["config"] = config
    return {"status": "ok"}

@app.post("/inject/bug")
async def inject_bug(bug_type: str):
    state["active_bug"] = None if bug_type == 'none' else bug_type
    return {"status": bug_type}

@app.post("/control/pause")
async def pause():
    state["paused"] = True
    evt().clear()
    return {"status": "paused"}

@app.post("/control/resume")
async def resume():
    state["paused"] = False
    evt().set()
    return {"status": "resumed"}

@app.post("/control/step")
async def step():
    # Let one epoch through; paused stays True → loop re-pauses after
    evt().set()
    return {"status": "step"}

@app.post("/surgery")
async def surgery(req: SurgeryRequest):
    p = state["params"].get(req.node_id)
    if p is None: return {"status": "not_found"}
    if req.action == 'zero':  p.grad = 0.0
    elif req.action == 'scale': p.grad *= req.factor
    return {"status": "ok", "new_grad": float(p.grad)}

@app.websocket("/ws/train")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    cfg = state["config"]
    X, y, n_in, n_out, task = load_dataset(cfg.dataset)
    model = MLP(n_in, cfg.hidden_size + [n_out])

    # start paused for step-by-step control
    e = asyncio.Event(); e.clear()
    state["resume_event"] = e
    state["paused"] = True

    X_tr = X[:cfg.max_samples]
    y_tr = y[:cfg.max_samples]

    try:
        for epoch in range(cfg.epochs):
            epoch_loss = 0.0
            for i in np.random.permutation(len(X_tr)):
                xi, yi = X_tr[i], y_tr[i]
                inputs = [Value(float(x), label=f'x{j}') for j, x in enumerate(xi)]
                out = model(inputs)
                loss = compute_loss(out, yi, task, state["active_bug"])
                epoch_loss += loss.data
                if state["active_bug"] != "missing_zero_grad":
                    model.zero_grad()
                loss.backward()
                lr = 10.0 if state["active_bug"] == "high_lr" else cfg.learning_rate
                for p in model.parameters():
                    p.data -= lr * p.grad

            state["params"] = {str(id(p)): p for p in model.parameters()}
            graph = serialize_param_graph(model, cfg.graph_depth)

            await ws.send_json({
                "epoch": epoch,
                "loss": float(epoch_loss / len(X_tr)),
                "output": [float(o.data) for o in (out if isinstance(out, list) else [out])],
                "graph": graph,
                "paused": state["paused"],
                "dataset": cfg.dataset,
                "task": task,
            })

            # pause/step gate
            if state["paused"]:
                await evt().wait()
                if state["paused"]:   # step mode: re-pause
                    evt().clear()

            await asyncio.sleep(0.01)

    except Exception as ex:
        import traceback; traceback.print_exc()
    finally:
        await ws.close()

# ── static files (frontend) ────────────────────────────────────────────────
# Mount the dist/assets folder
dist_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
assets_path = os.path.join(dist_path, "assets")

if os.path.exists(assets_path):
    app.mount("/assets", StaticFiles(directory=assets_path), name="assets")

@app.get("/{full_path:path}")
async def serve_frontend(full_path: str):
    # If file exists in dist, serve it (e.g. favicon)
    file_path = os.path.join(dist_path, full_path)
    if full_path and os.path.exists(file_path) and os.path.isfile(file_path):
        return FileResponse(file_path)
    
    # Otherwise serve index.html (SPA routing)
    index_path = os.path.join(dist_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    
    return {"message": "Frontend not built. Run 'npm run build' in /frontend"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

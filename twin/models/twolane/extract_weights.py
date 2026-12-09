"""Reads the TwoLaneSim ONNX models (13 -> 96 -> 96 -> 8 modes + 2 controls) and writes their weights as JSON for
the C++ `twolane` driver (src/control/twolane_controller.*). No onnx package: the file is read as protobuf by hand.

    .venv\\Scripts\\python.exe twin\\models\\twolane\\extract_weights.py          # every *.onnx here -> *.json

The graph is checked to be the expected one (Gemm / MatMul+Add, Relu, Tanh, Concat) and evaluated on a test input
by a NumPy forward pass that follows the graph node by node; the JSON stores the layers in that order:
    {"source", "inputs": 13, "trunk": [{"W": [out][in], "b": [out]}, ...] (ReLU after each),
     "modes": {"W", "b"} (8 logits), "control": {"W", "b"} (2, tanh), "check": {"input", "output"}}
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ minimal protobuf reader

def _varint(buf, i):
    out = shift = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if not b & 0x80:
            return out, i
        shift += 7


def fields(buf):
    """(field number, wire type, value) of a protobuf message; length-delimited values are bytes."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            n, i = _varint(buf, i)
            v, i = buf[i:i + n], i + n
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield num, wt, v


def _packed_varints(v):
    out, i = [], 0
    while i < len(v):
        x, i = _varint(v, i)
        out.append(x)
    return out


def tensor(buf):
    dims, name, raw, floats, dtype = [], "", None, [], 1
    for num, wt, v in fields(buf):
        if num == 1:
            dims += _packed_varints(v) if wt == 2 else [v]
        elif num == 2:
            dtype = v
        elif num == 4:
            floats += list(struct.unpack(f"<{len(v) // 4}f", v)) if wt == 2 else [struct.unpack("<f", v)[0]]
        elif num == 8:
            name = v.decode()
        elif num == 9:
            raw = v
    if dtype != 1:
        raise ValueError(f"{name}: only float tensors are supported (type {dtype})")
    data = np.frombuffer(raw, "<f4").copy() if raw is not None else np.array(floats, np.float32)
    return name, data.reshape(dims) if dims else data


def node(buf):
    n = {"inputs": [], "outputs": [], "op": "", "attrs": {}}
    for num, _, v in fields(buf):
        if num == 1:
            n["inputs"].append(v.decode())
        elif num == 2:
            n["outputs"].append(v.decode())
        elif num == 4:
            n["op"] = v.decode()
        elif num == 5:
            a = {}
            for an, _, av in fields(v):
                if an == 1:
                    a["name"] = av.decode()
                elif an == 2:
                    a["f"] = struct.unpack("<f", av)[0]
                elif an == 3:
                    a["i"] = av - (1 << 64) if av >= 1 << 63 else av
            n["attrs"][a.get("name")] = a.get("i", a.get("f"))
    return n


def load(path):
    model = dict((num, v) for num, _, v in fields(path.read_bytes()) if num == 7)
    graph = model[7]
    nodes, inits, inputs, outputs = [], {}, [], []
    for num, _, v in fields(graph):
        if num == 1:
            nodes.append(node(v))
        elif num == 5:
            k, t = tensor(v)
            inits[k] = t
        elif num == 11:
            inputs.append(next(x for n, _, x in fields(v) if n == 1).decode())
        elif num == 12:
            outputs.append(next(x for n, _, x in fields(v) if n == 1).decode())
    for n in nodes:  # Constant nodes hold tensors too
        if n["op"] == "Constant":
            raise ValueError("Constant nodes are not supported")
    return nodes, inits, [i for i in inputs if i not in inits], outputs


# ------------------------------------------------------------------ graph -> layers

def run_graph(nodes, inits, inp, x):
    vals = {inp: x, **inits}
    for n in nodes:
        a = [vals[i] for i in n["inputs"] if i]
        op = n["op"]
        if op == "Gemm":
            A, B = a[0], a[1]
            if n["attrs"].get("transA"):
                A = A.T
            if n["attrs"].get("transB"):
                B = B.T
            y = n["attrs"].get("alpha", 1.0) * A @ B
            if len(a) > 2:
                y = y + n["attrs"].get("beta", 1.0) * a[2]
        elif op == "MatMul":
            y = a[0] @ a[1]
        elif op == "Add":
            y = a[0] + a[1]
        elif op == "Relu":
            y = np.maximum(a[0], 0)
        elif op == "Tanh":
            y = np.tanh(a[0])
        elif op == "Concat":
            y = np.concatenate(a, axis=n["attrs"].get("axis", 1))
        elif op in ("Identity", "Flatten"):
            y = a[0].reshape(a[0].shape[0], -1) if op == "Flatten" else a[0]
        else:
            raise ValueError(f"unsupported op {op}")
        vals[n["outputs"][0]] = y
    return vals


def linear_layers(nodes, inits):
    """Each Gemm / MatMul(+Add) as (output name, W [out][in], b [out]), in graph order."""
    out, by_out = [], {}
    for n in nodes:
        if n["op"] == "Gemm":
            W = inits[n["inputs"][1]]
            W = W if n["attrs"].get("transB") else W.T
            b = inits[n["inputs"][2]] if len(n["inputs"]) > 2 else np.zeros(W.shape[0], np.float32)
            out.append([n["outputs"][0], n["inputs"][0], W, b])
        elif n["op"] == "MatMul" and n["inputs"][1] in inits:
            out.append([n["outputs"][0], n["inputs"][0], inits[n["inputs"][1]].T, np.zeros(inits[n["inputs"][1]].shape[1], np.float32)])
            by_out[n["outputs"][0]] = out[-1]
        elif n["op"] == "Add" and n["inputs"][0] in by_out and n["inputs"][1] in inits:
            layer = by_out[n["inputs"][0]]
            layer[0], layer[3] = n["outputs"][0], layer[3] + inits[n["inputs"][1]]
    return out


def forward(layers_json, x):
    h = x
    for L in layers_json["trunk"]:
        h = np.maximum(np.asarray(L["W"]) @ h + np.asarray(L["b"]), 0)
    modes = np.asarray(layers_json["modes"]["W"]) @ h + np.asarray(layers_json["modes"]["b"])
    ctrl = np.tanh(np.asarray(layers_json["control"]["W"]) @ h + np.asarray(layers_json["control"]["b"]))
    return np.concatenate([modes, ctrl])


def convert(path):
    nodes, inits, inputs, outputs = load(path)
    ops = [n["op"] for n in nodes]
    layers = linear_layers(nodes, inits)
    sizes = [(L[2].shape[1], L[2].shape[0]) for L in layers]
    heads = [L for L in layers if L[2].shape[0] in (8, 2)]
    trunk = [L for L in layers if L not in heads]
    if len(inputs) != 1 or len(outputs) != 1 or len(heads) != 2 or not trunk:
        raise ValueError(f"{path.name}: unexpected graph {ops} with layers {sizes}")
    modes = next(L for L in heads if L[2].shape[0] == 8)
    control = next(L for L in heads if L[2].shape[0] == 2)
    pack = lambda L: {"W": L[2].astype(float).round(8).tolist(), "b": L[3].astype(float).round(8).tolist()}
    out = {"source": path.name, "inputs": int(trunk[0][2].shape[1]), "ops": ops,
           "trunk": [pack(L) for L in trunk], "modes": pack(modes), "control": pack(control)}
    # check: our layer order against the graph itself, on random inputs
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (16, out["inputs"])).astype(np.float32)
    ref = run_graph(nodes, inits, inputs[0], x)[outputs[0]]
    ours = np.stack([forward(out, xi) for xi in x])
    err = float(np.abs(ref - ours).max())
    if ref.shape[1] != 10 or err > 1e-4:
        raise ValueError(f"{path.name}: layer order does not reproduce the graph (max error {err}, output {ref.shape})")
    out["check"] = {"input": x[0].astype(float).tolist(), "output": ref[0].astype(float).tolist()}
    print(f"{path.name}: {' '.join(ops)}; layers {sizes}; reproduces the graph to {err:.1e}")
    return out


def main(argv=None):
    paths = [Path(p) for p in (argv or sys.argv[1:])] or sorted(HERE.glob("*.onnx"))
    for p in paths:
        p.with_suffix(".json").write_text(json.dumps(convert(p)), encoding="utf-8")


if __name__ == "__main__":
    main()

import os
from types import SimpleNamespace as NS

import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

from features import extract_features, frame_features, frame_vec, resample, window_to_arr
from model import SeqModel, WordModel, build_model

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
app = Flask(__name__)
CORS(app)   # when you deploy, use CORS(app, origins=["https://your-site"])

MOTION_MIN = 0.025      # same values as live.py


def load(name):
    return torch.load(os.path.join(MODELS, name), weights_only=True)


# words / phrases
ck = load("words.pt")
labels = ck["labels"]
word_net = WordModel(len(labels), in_dim=ck.get("in_dim", 138))
word_net.load_state_dict(ck["state"])
word_net.eval()

# static letters (A-Y without J, Z)
lck = load("letters.pt")
letter_labels = [str(l) for l in lck["labels"]]
letter_net = build_model(len(letter_labels))
letter_net.load_state_dict(lck["state"])
letter_net.eval()

# moving letters (J, Z)
sck = load("seq.pt")
seq_labels = [str(l) for l in sck["labels"]]
seq_net = SeqModel(len(seq_labels))
seq_net.load_state_dict(sck["state"])
seq_net.eval()


def lm(points):
    return [NS(x=p[0], y=p[1], z=p[2]) for p in points] if points else None


@app.get("/labels")
def get_labels():
    return jsonify(words=labels, letters=letter_labels, moving=seq_labels)


@app.post("/predict")          # words: a window of frames with both hands + pose
def predict():
    frames = [frame_vec(lm(f["left"]), lm(f["right"]), lm(f["pose"]))
              for f in request.json["frames"]]
    if len(frames) < 10:
        return jsonify(label=None, conf=0)
    x = torch.tensor(resample(frames)).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(word_net(x), dim=1)[0]
    conf, i = p.max(0)
    return jsonify(label=labels[i.item()], conf=float(conf),
                   probs={l: round(float(v), 2) for l, v in zip(labels, p)})


@app.post("/letter")           # one hand shape -> static letter
def letter():
    hand = lm(request.json["hand"])
    x = torch.tensor([extract_features(hand)], dtype=torch.float32)
    with torch.no_grad():
        p = torch.softmax(letter_net(x), dim=1)[0]
    conf, i = p.max(0)
    return jsonify(label=letter_labels[i.item()], conf=float(conf))


@app.post("/motion")           # last 30 frames of one hand -> J or Z
def motion():
    window = [frame_features(lm(h)) for h in request.json["hands"]]
    if len(window) != 30:
        return jsonify(label=None, conf=0, moving=False)
    arr = window_to_arr(window)
    moving = bool(np.abs(np.diff(arr[:, :63], axis=0)).mean() >= MOTION_MIN)
    with torch.no_grad():
        p = torch.softmax(seq_net(torch.tensor(arr).unsqueeze(0)), dim=1)[0]
    conf, i = p.max(0)
    return jsonify(label=seq_labels[i.item()], conf=float(conf), moving=moving)


if __name__ == "__main__":
    app.run(port=5000)

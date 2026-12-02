import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from features import body_vec
from model import WordModel

HERE = os.path.dirname(os.path.abspath(__file__))
T = 30
BODY = len(body_vec(None))        # number of body values at the end of each frame (12)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

df = pd.read_csv(os.path.join(HERE, "words.csv"), header=None)
df[1] = df[1].astype(str).str.lower()          # "Yaghya_1" and "yaghya_1" are the same session
print(df[0].value_counts().sort_index().rename("clips per sign"))
print(df.groupby(0)[1].nunique().rename("sessions per sign"))

labels = [str(l) for l in sorted(df[0].unique())]
to_id = {l: i for i, l in enumerate(labels)}
y = df[0].astype(str).map(to_id).values
D = (df.shape[1] - 2) // T                      # numbers per frame, read from the data
x = df.iloc[:, 2:].values.astype(np.float32).reshape(-1, T, D)
sessions = df[1].values

# Split by session, but only when every sign was recorded in at least 2 sessions.
# Otherwise a whole sign can end up in one session and the test means nothing.
if df[1].nunique() >= 3 and df.groupby(0)[1].nunique().min() >= 2:
    tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(x, y, groups=sessions))
    print("Split by session: the test clips come from sessions the model never trained on.")
else:
    print("WARNING: not every sign was recorded in 2+ sessions (or fewer than 3 sessions).")
    print("Using a random split, so the accuracy below is optimistic.")
    tr, va = train_test_split(np.arange(len(x)), test_size=0.2, stratify=y, random_state=42)

x_train, x_val = torch.tensor(x[tr]), torch.tensor(x[va])
y_train, y_val = torch.tensor(y[tr]), torch.tensor(y[va])


def shift(xb, k):
    """Move a clip k frames later (k>0) or earlier (k<0). The gap has no hands, body stays put."""
    out = xb.clone()
    if k > 0:
        out[:, k:] = xb[:, :T - k]
        out[:, :k, :D - BODY] = 0
        out[:, :k, D - BODY:] = xb[:, :1, D - BODY:]
    elif k < 0:
        k = -k
        out[:, :T - k] = xb[:, k:]
        out[:, T - k:, :D - BODY] = 0
        out[:, T - k:, D - BODY:] = xb[:, -1:, D - BODY:]
    return out


def augment(xb):
    """Live windows are a sliding 2 s, so the sign can start late or end early. Train for that."""
    xb = xb + 0.01 * torch.randn_like(xb)
    out = xb.clone()
    for i in range(len(xb)):
        if random.random() < 0.6:
            out[i:i + 1] = shift(xb[i:i + 1], random.randint(-12, 12))
    return out


counts = np.bincount(y_train.numpy(), minlength=len(labels)).astype(np.float32)
weights = torch.tensor(counts.sum() / (len(labels) * np.maximum(counts, 1)))

model = WordModel(len(labels), in_dim=D)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_function = nn.CrossEntropyLoss(weight=weights)

for epoch in range(150):
    model.train()
    perm = torch.randperm(len(x_train))
    for i in range(0, len(perm), 32):
        idx = perm[i:i + 32]
        optimizer.zero_grad()
        loss = loss_function(model(augment(x_train[idx])), y_train[idx])
        loss.backward()
        optimizer.step()
    if epoch % 10 == 0 or epoch == 149:
        model.eval()
        with torch.no_grad():
            acc = (model(x_val).argmax(1) == y_val).float().mean()
            late = (model(shift(x_val, 10)).argmax(1) == y_val).float().mean()
        print(f"epoch {epoch}  val acc: {acc:.3f}   sign starting late: {late:.3f}")

model.eval()
with torch.no_grad():
    preds = model(x_val).argmax(1)
for i, l in enumerate(labels):
    mask = y_val == i
    if mask.sum() > 0:
        print(l, f"{(preds[mask] == i).float().mean():.2f}")

os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
torch.save({"state": model.state_dict(), "labels": labels, "in_dim": D},
           os.path.join(HERE, "models", "words.pt"))
print("saved models/words.pt")

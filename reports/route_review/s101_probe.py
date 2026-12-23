"""Small exploration on S101 only. Run from the project root with adaptivehar Python.
This is a validation probe, not an implementation of EfficientHAR-Lite.
"""
from pathlib import Path
import argparse
import csv
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "processed" / "v1_official"
SEEDS = (42, 43, 44)
BATCH, STEPS = 128, 512
N_REAL = BATCH * STEPS // 4
N_AUG = BATCH * STEPS - N_REAL
# For joint vs staged, each arm sees the same multiset of examples and group masks.
ARMS = ("real", "real_drop", "joint", "staged", "joint_drop", "staged_drop",
        "physics_staged_drop", "diffusion_staged_drop")
EXTRA = ("physics_joint_drop", "diffusion_joint_drop", "joint_drop65")


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        dims = (18, 32, 64, 96)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(i, o, 5, padding=2, bias=False),
                          nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
            for i, o in zip(dims, dims[1:]))
        self.exits = nn.ModuleList(nn.Linear(o, 12) for o in dims[1:])

    def forward(self, x):
        results = []
        for block, head in zip(self.blocks, self.exits):
            x = block(x)
            results.append(head(x.mean(-1)))
        return results


def load(device):
    pools = []
    for name, lo, hi in (("baseline_6subj", 100, 200), ("physics_30subj", 200, 300),
                         ("diffusion_aug", 300, 400)):
        with np.load(DATA / f"train_{name}.npz") as a:
            sid = a["subject_id"]
            idx = (sid >= lo) & (sid < hi)
            assert set(sid[sid < 200]) == {103, 104, 105, 106, 107, 109}
            pools.append((a["X"][idx], a["y"][idx]))
    sizes = [len(y) for _, y in pools]
    assert sizes == [9027, 35739, 36108]
    inputs, targets = (torch.from_numpy(np.concatenate(arrays)).to(device)
                       for arrays in zip(*pools))
    valid = {}
    for file in sorted(DATA.glob("val_*.npz")):
        with np.load(file) as a:
            assert set(a["subject_id"]) == {101}
            valid[file.stem[4:]] = (torch.from_numpy(a["X"]).to(device), a["y"])
    assert len(valid) == 10
    x, y = valid["clean"]
    for k, site in enumerate(("wrist", "chest", "ankle")):
        z = x.clone()
        z[:, 6*k:6*k+6] = 0
        valid[f"fixed_{site}"] = (z, y)
    return inputs, targets, sizes, valid


def schedule(seed, arm, sizes, device):
    rng = np.random.default_rng(seed)
    nr, np_, nd = sizes
    real = rng.integers(0, nr, size=BATCH * STEPS)
    phys = rng.integers(nr, nr + np_, size=N_AUG)
    diff = rng.integers(nr + np_, nr + np_ + nd, size=N_AUG)
    mixed = np.where(np.arange(N_AUG) % 2 == 0, phys, diff)
    synth = phys if arm.startswith("physics") else diff if arm.startswith("diffusion") else mixed
    indices = real if arm.startswith("real") else np.r_[synth, real[:N_REAL]]
    # Assign masks before reordering, so matched staged/joint runs share them.
    probs = [0.65 / 3] * 3 + [0.35] if arm.endswith("65") else [0.1, 0.1, 0.1, 0.7]
    masked_group = rng.choice(4, size=len(indices), p=probs)
    order = rng.permutation(len(indices)) if "joint" in arm else np.arange(len(indices))
    idx = torch.as_tensor(indices[order].reshape(STEPS, BATCH), device=device)
    if "_drop" in arm:
        keep = np.arange(3)[None, :] != masked_group[order, None]
        mask = torch.as_tensor(keep.repeat(6, axis=1).reshape(STEPS, BATCH, 18, 1), device=device)
    else:
        mask = None
    return idx, mask


def fit(seed, arm, x, y, sizes):
    torch.manual_seed(seed)
    model = Probe().to(x.device).train()
    idx, mask = schedule(seed, arm, sizes, x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for t in range(STEPS):
        if t == STEPS * 3 // 4:
            opt.param_groups[0]["lr"] = 0.0006
        xb, yb = x[idx[t]], y[idx[t]]
        if mask is not None:
            xb = xb * mask[t]
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = sum(w * F.cross_entropy(a, yb) for w, a in zip((0.2, 0.3, 0.5), logits))
        loss.backward()
        opt.step()
    return model.eval()


def f1(y, p):
    cm = np.bincount(y * 12 + p, minlength=144).reshape(12, 12)
    return 2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)


@torch.inference_mode()
def evaluate(model, seed, arm, valid):
    for case, (x, y) in valid.items():
        logits = torch.cat([torch.stack(model(a), dim=1) for a in x.split(384)])
        assert torch.isfinite(logits).all()
        conf, pred = logits.softmax(2).max(2)
        p = pred.cpu().numpy()
        confident = conf[:, 0].cpu().numpy() >= 0.9
        per_class = f1(y, p[:, 2])
        yield dict(seed=seed, arm=arm, case=case,
                   f1_e1=f1(y, p[:, 0]).mean(), f1_e2=f1(y, p[:, 1]).mean(),
                   f1_e3=per_class.mean(), f1_rope_e3=per_class[11],
                   confident_e1_rate=confident.mean(),
                   confident_wrong_e1_rate=(confident & (p[:, 0] != y)).mean(),
                   e3_corrects_e1_rate=((p[:, 0] != y) & (p[:, 2] == y)).mean(),
                   e3_spoils_e1_rate=((p[:, 0] == y) & (p[:, 2] != y)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true", help="Run only source and p=0.65 follow-ups")
    extra = parser.parse_args().extra
    start = time.perf_counter()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("Torch", torch.__version__, "device", device, flush=True)
    x, y, sizes, valid = load(device)
    rows = []
    for seed in SEEDS:
        for arm in (EXTRA if extra else ARMS):
            model = fit(seed, arm, x, y, sizes)
            scores = list(evaluate(model, seed, arm, valid))
            rows.extend(scores)
            print(seed, arm, round(time.perf_counter() - start, 1),
                  {r["case"]: round(float(r["f1_e3"]), 4) for r in scores
                   if r["case"] == "clean" or r["case"].endswith("_severe")}, flush=True)
    filename = "s101_extra.csv" if extra else "s101_probe.csv"
    with (HERE / filename).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

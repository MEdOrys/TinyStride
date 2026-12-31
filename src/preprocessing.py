"""WISDM raw text -> participant-labelled windows, and the participant split."""
from pathlib import Path
import numpy as np
import pandas as pd
from .signal_processing import antialias, common_segments, reduced_windows

CHANNELS = {"ACC": slice(0, 3), "GYRO": slice(3, 6), "FUSION": slice(0, 6)}


def read_raw(path):
    """Parse 'subject,activity,timestamp,x,y,z;' lines; malformed lines are counted."""
    rows, bad = [], 0
    for line in Path(path).read_text().splitlines():
        p = line.strip().rstrip(";").split(",")
        if p == [""]:
            continue
        try:
            if len(p) != 6:
                raise ValueError
            rows.append((int(p[0]), p[1].strip(), int(p[2]), *map(float, p[3:])))
        except ValueError:
            bad += 1
    df = pd.DataFrame(rows, columns=["subject", "activity", "t", "x", "y", "z"])
    return df, bad


def _series(df, code):
    d = df[df.activity == code].drop_duplicates("t").sort_values("t")
    return d.t.to_numpy(np.int64), d[["x", "y", "z"]].to_numpy(float)


def load_wisdm(raw_dir, cfg):
    """Return (segments, qc). segments: list of (subject, label, array[T, 6])."""
    d = cfg["data"]
    codes = list(d["activities"])
    root = Path(raw_dir) / d["device"]
    segments, qc = [], []
    for fa in sorted((root / "accel").glob("data_*_accel_*.txt")):
        subject = int(fa.name.split("_")[1])
        fg = root / "gyro" / fa.name.replace("accel", "gyro")
        acc, bad_a = read_raw(fa)
        gyr, bad_g = read_raw(fg)
        for label, code in enumerate(codes):
            (ta, xa), (tg, xg) = _series(acc, code), _series(gyr, code)
            row = dict(subject=subject, activity=d["activities"][code], n_acc=len(ta),
                       n_gyro=len(tg), bad_lines_file=bad_a + bad_g, status="ok",
                       median_dt_ms=np.nan, segments=0, seconds=0.0)
            qc.append(row)
            if len(ta) < 2 or len(tg) < 2:
                row["status"] = "missing"
                continue
            t0 = min(ta[0], tg[0])
            ta, tg = (ta - t0) * 1e-9, (tg - t0) * 1e-9     # nanoseconds -> s
            dt = max(np.median(np.diff(ta)), np.median(np.diff(tg)))
            row["median_dt_ms"] = dt * 1e3
            if not 0.02 <= dt <= 0.1:       # nominal 0.05 s
                row["status"] = "implausible clock"
                continue
            segs = common_segments(ta, xa, tg, xg, d["base_rate_hz"], d["max_gap_s"])
            row["segments"], row["seconds"] = len(segs), sum(map(len, segs)) / d["base_rate_hz"]
            if not segs:
                row["status"] = "no sensor overlap"
            segments += [(subject, label, s) for s in segs]
    return segments, pd.DataFrame(qc)


def make_windows(segments, factor, cfg):
    d = cfg["data"]
    length = round(d["window_s"] * d["base_rate_hz"])
    step = round(length * (1 - d["overlap"]))
    X, y, g = [], [], []
    for subject, label, seg in segments:
        if len(seg) < length:
            continue
        w = reduced_windows(seg, factor, length, step)
        X.append(w); y += [label] * len(w); g += [subject] * len(w)
    return np.concatenate(X).astype("float32"), np.array(y), np.array(g)


def split_subjects(subjects, cfg):
    """Participant-level split, so no person appears in two partitions."""
    s = cfg["split"]
    ids = np.unique(subjects)
    if len(ids) != s["train"] + s["val"] + s["test"]:
        raise ValueError(f"split expects {s['train'] + s['val'] + s['test']} participants, found {len(ids)}")
    ids = np.random.default_rng(s["seed"]).permutation(ids)
    a, b = s["train"], s["train"] + s["val"]
    return {"train": np.sort(ids[:a]), "val": np.sort(ids[a:b]), "test": np.sort(ids[b:])}


def partition(X, y, g, split, sensor):
    """Select channels and z-score with TRAINING statistics only."""
    X = X[:, :, CHANNELS[sensor]]
    tr = np.isin(g, split["train"])
    mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1))
    X = ((X - mu) / sd).astype("float32")
    return {k: (X[m], y[m], g[m]) for k, m in ((k, np.isin(g, v)) for k, v in split.items())}


def load_uci_har(root, rate_hz, cfg):
    """UCI HAR total acceleration + gyroscope, 128-sample windows at 50 Hz."""
    root, parts = Path(root), {}
    factor = 50 // rate_hz
    for part in ("train", "test"):
        sig = [np.loadtxt(root / part / "Inertial Signals" / f"{s}_{ax}_{part}.txt")
               for s in ("total_acc", "body_gyro") for ax in "xyz"]
        X = np.stack(sig, -1)
        X = np.stack([antialias(w, factor)[::factor] for w in X]).astype("float32")
        parts[part] = (X, np.loadtxt(root / part / f"y_{part}.txt", dtype=int) - 1,
                       np.loadtxt(root / part / f"subject_{part}.txt", dtype=int))
    ids = np.random.default_rng(cfg["split"]["seed"]).permutation(np.unique(parts["train"][2]))
    n = cfg["uci_har"]["val_subjects"]
    split = {"train": ids[n:], "val": ids[:n], "test": np.unique(parts["test"][2])}
    return (*[np.concatenate([parts["train"][i], parts["test"][i]]) for i in range(3)], split)

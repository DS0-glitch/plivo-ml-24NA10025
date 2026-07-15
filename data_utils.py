"""Turn labels.csv + wavs into a feature matrix, respecting causality.

For each turn we walk its pauses in increasing pause_index order and keep a
running list of durations of EARLIER pauses (already resolved -> past info,
not a causality violation) to feed as `prior_pause_durs` into
features.extract_features.
"""
import csv
import os

import numpy as np

from features import load_wav, extract_features, N_FEATURES


def iter_turns(data_dir):
    """Yield (turn_id, [row_dict, ...]) in pause_index order per turn."""
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    by_turn = {}
    for r in rows:
        by_turn.setdefault(r["turn_id"], []).append(r)
    for tid, rs in by_turn.items():
        rs.sort(key=lambda r: int(r["pause_index"]))
        yield tid, rs


def build_dataset(data_dir, has_labels=True):
    """Returns X (N,F), y (N,) or None, groups (turn_id list), keys (list of (turn_id,pause_index)).

    Note on `prior_pause_durs`: by construction of this task, a turn has at
    most one 'eot' pause and it is always the LAST pause_index of that turn
    (if a turn continued after a pause, that pause cannot have been the true
    end). So for any pause we are predicting on, every EARLIER pause_index
    in the same turn is *guaranteed* to have been followed by resumed
    speech -- that's simply the definition of "not the last pause". We use
    that fact (their pause_start/pause_end, both already in the past) as
    history context. This does NOT require reading the 'label' column at
    all, so predict.py works identically whether or not labels.csv exposes
    ground-truth labels on unseen data.
    """
    X, y, groups, keys = [], [], [], []
    wav_cache = {}
    for turn_id, rows in iter_turns(data_dir):
        prior_durs = [float(r["pause_end"]) - float(r["pause_start"]) for r in rows[:-1]] if len(rows) > 1 else []
        for i, r in enumerate(rows):
            path = os.path.join(data_dir, r["audio_file"])
            if path not in wav_cache:
                wav_cache[path] = load_wav(path)
            x, sr = wav_cache[path]
            pause_start = float(r["pause_start"])
            pidx = int(r["pause_index"])
            feats = extract_features(x, sr, pause_start, pause_index=pidx,
                                      prior_pause_durs=prior_durs[:i])
            X.append(feats)
            groups.append(turn_id)
            keys.append((turn_id, pidx))
            if has_labels and "label" in r and r["label"]:
                y.append(1 if r["label"] == "eot" else 0)
        wav_cache.pop(path, None)
    X = np.array(X, dtype=np.float32) if X else np.empty((0, N_FEATURES), dtype=np.float32)
    y = np.array(y, dtype=np.int64) if y else None
    return X, y, groups, keys

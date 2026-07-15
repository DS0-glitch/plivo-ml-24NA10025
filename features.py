"""Causal feature extraction for end-of-turn (EOT) detection.

HARD CAUSALITY RULE: for a pause at `pause_start`, every number computed in
this file uses ONLY samples from x[0 : pause_start*sr]. Nothing after
pause_start (in particular never `pause_end`) is touched. The one exception
is metadata about EARLIER, already-resolved pauses in the SAME turn
(their pause_start/pause_end), which is legitimate: a live agent has already
observed the user pause and resume speaking by the time a later pause
starts, so that information is in the past, not the future.

Everything below builds on the utilities Plivo gave us in the starter kit
(frames / frame_energy_db / autocorr_f0 / f0_contour / speech_before) --
those are unmodified. This file turns them into actual prosodic features.
"""
import numpy as np
import soundfile as sf

FRAME_MS = 25
HOP_MS = 10
PITCH_FRAME_MS = 40


# ---------------------------------------------------------------------------
# Starter utilities (verbatim from starter/features.py)
# ---------------------------------------------------------------------------
def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def speech_before(x, sr, pause_start, window_s=1.5):
    """The last `window_s` seconds of audio strictly before the pause."""
    end = int(pause_start * sr)
    start = max(0, end - int(window_s * sr))
    return x[start:end]


def frames(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    fl = int(sr * frame_ms / 1000)
    hp = int(sr * hop_ms / 1000)
    if len(x) < fl:
        return np.empty((0, fl), dtype=np.float32)
    n = 1 + (len(x) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    return x[idx]


def frame_energy_db(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.empty(0, dtype=np.float32)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def autocorr_f0(frame, sr, fmin=60.0, fmax=400.0, voicing_thresh=0.30):
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lo = int(sr / fmax)
    hi = min(int(sr / fmin), len(ac) - 1)
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    if ac[lag] < voicing_thresh:
        return 0.0
    return float(sr / lag)


def f0_contour(x, sr, frame_ms=PITCH_FRAME_MS, hop_ms=HOP_MS):
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.empty(0, dtype=np.float32)
    return np.array([autocorr_f0(f, sr) for f in fr], dtype=np.float32)


# ---------------------------------------------------------------------------
# Helpers built on top of the starter utilities
# ---------------------------------------------------------------------------
def _slope(y):
    """Least-squares slope of y over a unit-spaced x axis. 0 if <2 points."""
    n = len(y)
    if n < 2:
        return 0.0
    xax = np.arange(n, dtype=np.float64)
    xm, ym = xax.mean(), np.mean(y)
    denom = np.sum((xax - xm) ** 2)
    if denom <= 0:
        return 0.0
    return float(np.sum((xax - xm) * (np.asarray(y, dtype=np.float64) - ym)) / denom)


def _voiced_runs(f0, hop_ms=HOP_MS):
    """Contiguous voiced (f0>0) run lengths, in seconds, in temporal order."""
    voiced = f0 > 0
    runs = []
    cur = 0
    for v in voiced:
        if v:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    hop_s = hop_ms / 1000.0
    return [r * hop_s for r in runs]


FEATURE_NAMES = [
    "energy_final",
    "energy_slope",
    "energy_rel_to_turn",
    "energy_range_local",
    "voiced_ratio_local",
    "f0_final",
    "f0_final_z",
    "f0_slope_last_voiced",
    "final_voiced_run_dur",
    "voiced_run_len_ratio",
    "elapsed_time",
    "pause_index",
    "mean_prior_pause_dur",
    "max_prior_pause_dur",
    "n_words_rate_proxy",
    "trailing_silence_so_far",
    "local_rate_deceleration",
]
N_FEATURES = len(FEATURE_NAMES)


def extract_features(x, sr, pause_start, pause_index=0, prior_pause_durs=None,
                      window_s=1.5):
    """Causal prosodic feature vector for the pause starting at `pause_start`.

    x, sr        : full audio array + sample rate (only x[:pause_start*sr] is read)
    pause_index  : 0-based index of this pause within its turn
    prior_pause_durs : durations (seconds) of EARLIER pauses in this same turn
                        that have already resolved (label known to be 'hold'
                        because the turn continued past them) -- past info.
    """
    prior_pause_durs = prior_pause_durs or []
    end_samp = int(pause_start * sr)
    x_hist = x[:end_samp]

    if len(x_hist) < sr // 20:  # almost no audio yet - return zeros
        return np.zeros(N_FEATURES, dtype=np.float32)

    # ---- whole-turn-so-far context (for speaker/turn-relative normalization)
    e_hist = frame_energy_db(x_hist, sr)
    f0_hist = f0_contour(x_hist, sr)
    voiced_hist = f0_hist[f0_hist > 0]

    energy_median = float(np.median(e_hist)) if len(e_hist) else -80.0
    pitch_median = float(np.median(voiced_hist)) if len(voiced_hist) else 0.0
    pitch_std = float(np.std(voiced_hist)) if len(voiced_hist) >= 2 else 1.0
    pitch_std = max(pitch_std, 1e-3)

    voiced_run_durs_hist = _voiced_runs(f0_hist)
    mean_voiced_run_hist = float(np.mean(voiced_run_durs_hist)) if voiced_run_durs_hist else 0.15

    # rough speaking-rate proxy: number of voiced runs (~syllable nuclei) per second
    n_words_rate_proxy = len(voiced_run_durs_hist) / max(pause_start, 0.3)

    # trailing silence directly before the pause: how much of the last 0.3s
    # was already below-median energy (a pause that's already "leaning in")
    tail = frame_energy_db(x_hist[-int(0.3 * sr):], sr) if len(x_hist) > int(0.3 * sr) else e_hist
    trailing_silence_so_far = float(np.mean(tail < (energy_median - 6))) if len(tail) else 0.0

    # ---- local pre-pause window
    seg = speech_before(x, sr, pause_start, window_s=window_s)
    e_local = frame_energy_db(seg, sr)
    f0_local = f0_contour(seg, sr)
    voiced_local = f0_local[f0_local > 0]

    if len(e_local) == 0:
        energy_final = energy_median
        energy_slope = 0.0
        energy_range_local = 0.0
    else:
        k = min(3, len(e_local))
        energy_final = float(np.mean(e_local[-k:]))
        tail_e = e_local[-min(15, len(e_local)):]
        energy_slope = _slope(tail_e)
        energy_range_local = float(np.max(e_local) - np.min(e_local))

    energy_rel_to_turn = energy_final - energy_median
    voiced_ratio_local = float(len(voiced_local) / len(f0_local)) if len(f0_local) else 0.0

    if len(voiced_local) == 0:
        f0_final = 0.0
        f0_final_z = 0.0
    else:
        k = min(3, len(voiced_local))
        f0_final = float(np.mean(voiced_local[-k:]))
        f0_final_z = (f0_final - pitch_median) / pitch_std

    # slope over just the LAST contiguous voiced run in the local window
    # (captures a falling vs. flat/rising terminal intonation contour)
    voiced_mask = f0_local > 0
    f0_slope_last_voiced = 0.0
    final_voiced_run_dur = 0.0
    if voiced_mask.any():
        idx = np.where(voiced_mask)[0]
        # find the last contiguous block
        end_i = idx[-1]
        start_i = end_i
        while start_i - 1 >= 0 and voiced_mask[start_i - 1]:
            start_i -= 1
        run = f0_local[start_i:end_i + 1]
        f0_slope_last_voiced = _slope(run)
        final_voiced_run_dur = len(run) * (HOP_MS / 1000.0)

    voiced_run_len_ratio = final_voiced_run_dur / max(mean_voiced_run_hist, 1e-3)

    mean_prior = float(np.mean(prior_pause_durs)) if prior_pause_durs else 0.0
    max_prior = float(np.max(prior_pause_durs)) if prior_pause_durs else 0.0

    # ---- local articulation-rate deceleration: speakers characteristically
    # slow down (fewer voiced-run "syllable" onsets per second) right before
    # a true completion, distinct from a mid-utterance hesitation pause where
    # the local rate around the pause tends to stay close to the turn's
    # running average. Ratio < 1 => slowing down (EOT-leaning), >= 1 =>
    # steady/speeding up (continuation-leaning).
    short_window_s = 0.7
    short_seg = speech_before(x, sr, pause_start, window_s=short_window_s)
    f0_short = f0_contour(short_seg, sr)
    local_run_durs = _voiced_runs(f0_short)
    local_rate = len(local_run_durs) / short_window_s
    turn_rate = max(n_words_rate_proxy, 1e-3)
    local_rate_deceleration = local_rate / turn_rate

    feats = np.array([
        energy_final,
        energy_slope,
        energy_rel_to_turn,
        energy_range_local,
        voiced_ratio_local,
        f0_final,
        f0_final_z,
        f0_slope_last_voiced,
        final_voiced_run_dur,
        voiced_run_len_ratio,
        pause_start,          # elapsed_time
        float(pause_index),
        mean_prior,
        max_prior,
        n_words_rate_proxy,
        trailing_silence_so_far,
        local_rate_deceleration,
    ], dtype=np.float32)

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats

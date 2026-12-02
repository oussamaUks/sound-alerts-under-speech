"""Validation analysis (Step 11) and streaming scenes (Step 12)."""
import csv
import json
import math

import numpy as np
import torch

from .config import Config
from .train import labels_from_rows, CONDITIONS

LOOKALIKES = ["door_wood_creaks", "footsteps", "cat", "laughing", "clock_tick"]
SHORT = {"door_wood_knock": "knock", "crying_baby": "baby", "clock_alarm": "alarm"}


# =========================================================================== Step 11
class EvalMeta:
    """Manifest of the fixed evaluation set, without features (for analysing saved scores)."""

    def __init__(self, partition="val", cfg=Config):
        self.rows = list(csv.DictReader(open(cfg.SPLITS / f"{partition}_fixed_manifest.csv")))
        self.Y = labels_from_rows(self.rows, cfg).numpy()
        self.cond = np.array([r["tsr"] if r["kind"] == "clip" else "speech_only" for r in self.rows])
        self.cat = np.array([r["category"] for r in self.rows])
        self.is_clip = self.cond != "speech_only"


def load_run(name, cfg=Config):
    s = json.load(open(cfg.ROOT / "results" / "runs" / name / "summary.json"))
    scores = np.load(cfg.OUT / "runs" / name / "val_scores.npy")
    return s, scores


def ap_by_condition(scores, meta, cfg=Config):
    from sklearn.metrics import average_precision_score
    out = {}
    for c in CONDITIONS:
        m = meta.cond == c
        out[c] = {t: float(average_precision_score(meta.Y[m, k], scores[m, k])) for k, t in enumerate(cfg.TARGETS)}
    return out


def choose_thresholds(scores, meta, cfg=Config):
    """Per target: the clip-logit threshold that maximises F1 on all validation clips
    (all 5 conditions pooled; speech-only items not used for choosing)."""
    from sklearn.metrics import precision_recall_curve
    thr = {}
    m = meta.is_clip
    for k, t in enumerate(cfg.TARGETS):
        p, r, th = precision_recall_curve(meta.Y[m, k], scores[m, k])
        f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        i = int(np.argmax(f1))
        thr[t] = {"logit": float(th[i]), "f1": float(f1[i]), "precision": float(p[i]), "recall": float(r[i])}
    return thr


def alert_tables(scores, meta, thr, cfg=Config):
    """Hits and false alerts at the chosen thresholds.

    Returns three lists of rows:
      per_condition: condition | recall per target | false-alert rate on non-target clips (any target fires)
      speech_only:   any-alert rate on the 200 speech-only clips, per target, and false alerts per hour
      lookalikes:    for each look-alike category, rate of any alert (all 5 conditions), per target
    """
    T = cfg.TARGETS
    th = np.array([thr[t]["logit"] for t in T])
    fire = scores > th                                      # (N, 3)
    neg = meta.Y.sum(1) == 0
    per_cond = []
    for c in CONDITIONS:
        m = meta.cond == c
        row = {"condition": c}
        for k, t in enumerate(T):
            pos = m & (meta.Y[:, k] == 1)
            row[f"recall_{SHORT[t]}"] = float(fire[pos, k].mean())
        row["false_alert_rate_negatives"] = float(fire[m & neg].any(1).mean())
        row["n_negatives"] = int((m & neg).sum())
        per_cond.append(row)
    sp = meta.cond == "speech_only"
    n_sp = int(sp.sum())
    hours = n_sp * cfg.CLIP_S / 3600
    speech = [{"items": n_sp, "any_alert_rate": float(fire[sp].any(1).mean()),
               **{f"rate_{SHORT[t]}": float(fire[sp, k].mean()) for k, t in enumerate(T)},
               "false_alerts_per_hour": float(fire[sp].any(1).sum() / hours)}]
    look = []
    for c in LOOKALIKES:
        m = meta.cat == c
        look.append({"category": c, "items": int(m.sum()), "any_alert_rate": float(fire[m].any(1).mean()),
                     **{f"rate_{SHORT[t]}": float(fire[m, k].mean()) for k, t in enumerate(T)}})
    return per_cond, speech, look


# =========================================================================== Step 12
SCENE_S = 10.0
ONSET_RANGE = (2.0, 5.0)
FRAME_S = 0.08               # one model output frame


def output_frame_end_time(j):
    """Output frame j summarises mel frames <= 4j+3; mel frame k ends at k * 20 ms."""
    return (4 * j + 3) * 0.02


def first_active_time(y, cfg=Config):
    """Time (s) of the first 20 ms frame within 20 dB of the clip's loudest frame."""
    from .data import FRAME, ACTIVE_DB
    n = len(y) // FRAME
    p = (y[: n * FRAME].reshape(n, FRAME).astype(np.float64) ** 2).mean(1)
    k = int(np.argmax(p >= p.max() * 10 ** (-ACTIVE_DB / 10)))
    return k * FRAME / cfg.SR


def active_mask_20ms(y, active_db=20.0, frame=320):
    n = len(y) // frame
    p = (y[: n * frame].reshape(n, frame).astype(np.float64) ** 2).mean(1)
    return p >= p.max() * 10 ** (-active_db / 10)


def speech_window(speech, rng, n):
    spk = sorted(speech)[rng.integers(len(speech))]
    s = speech[spk]
    i = int(rng.integers(len(s) - n + 1))
    return s[i:i + n].astype(np.float32) / 32768.0, spk


def build_scene(target_wave, speech10, onset_s, tsr, cfg=Config):
    """10 s scene: speech everywhere, the 5 s target clip inserted at onset_s.

    TSR is set between the target clip and the 10 s of speech (active frames, as in Step 5);
    tsr=None gives the target alone (no speech). Returns (scene, target_part, speech_part).
    """
    from .data import active_power, PEAK_MAX
    n = int(cfg.SR * SCENE_S)
    t = np.zeros(n, np.float32)
    a = int(onset_s * cfg.SR)
    seg = target_wave[: n - a]
    t[a:a + len(seg)] = seg
    if tsr is None:
        s = np.zeros(n, np.float32)
    else:
        g = math.sqrt(active_power(target_wave) / (active_power(speech10) * 10 ** (tsr / 10)))
        s = (g * speech10).astype(np.float32)
    m = t + s
    peak = float(np.abs(m).max())
    k = PEAK_MAX / peak if peak > PEAK_MAX else 1.0
    return m * k, t * k, s * k


def make_scene_plan(val_rows, n_draws=2, tsrs=(10, 0, -5), n_speech_only=100, seed=Config.SEED, cfg=Config):
    """Reproducible list of scenes. The same speech + onset is used for every TSR of a (clip, draw)."""
    rng = np.random.default_rng([seed, 12])
    plan = []
    targets = [(i, r) for i, r in enumerate(val_rows) if r["target"]]
    for i, r in targets:
        for d in range(n_draws):
            onset = float(rng.uniform(*ONSET_RANGE))
            sp_seed = int(rng.integers(2 ** 31))
            for tsr in tsrs:
                plan.append({"kind": "target", "clip_index": i, "filename": r["filename"], "target": r["target"],
                             "draw": d, "onset_insert_s": onset, "tsr": tsr, "speech_seed": sp_seed})
    for j in range(n_speech_only):
        plan.append({"kind": "speech_only", "clip_index": -1, "filename": "", "target": "", "draw": j,
                     "onset_insert_s": float("nan"), "tsr": "", "speech_seed": int(rng.integers(2 ** 31))})
    return plan


def windowed_lme(frame_logits, W=62):
    """Streaming clip score: log-mean-exp over the last W output frames (5 s, like training clips)."""
    T = frame_logits.shape[0]
    out = np.empty_like(frame_logits)
    for j in range(T):
        w = frame_logits[max(0, j - W + 1): j + 1]
        out[j] = np.log(np.mean(np.exp(w - w.max(0)), axis=0)) + w.max(0)
    return out


@torch.no_grad()
def stream(model, feat, wave, device, record_delta=False):
    """Run the causal model over a whole scene. Returns frame logits (T, 3) and mean delta (T,) or None."""
    model.eval()
    blk = getattr(model, "block", None)
    if record_delta and hasattr(blk, "record_delta"):
        blk.record_delta = True
    x = feat(torch.from_numpy(wave).to(device))
    _, frame = model(x)
    delta = None
    if record_delta and hasattr(blk, "record_delta"):
        delta = blk.last_delta[0].mean(-1).cpu().numpy()
        blk.record_delta = False
    return frame[0].cpu().numpy(), delta


def rising_edges(fire):
    """Number of times a boolean sequence switches from False to True."""
    f = np.asarray(fire, bool)
    return int(f[0]) + int((f[1:] & ~f[:-1]).sum())

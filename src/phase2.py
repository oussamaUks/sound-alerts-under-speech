"""Phase 2 training (see PHASE2_PLAN.md). Phase 1 code (train.py, models.py) is NOT changed.

R1 = fixed training process: exactly 40 epochs, cosine learning rate 1e-3 -> ~0, keep the FINAL model
     (validation is only logged, never used to pick an epoch). No early stopping.
R2 = R1 + data augmentation on training data only, identical for every model:
     time shift (circular), gain +-6 dB on the whole mix, household background (p=0.3, 10-30 dB below
     the mix, ESC-50 folds 1-3 only), frequency masking (p=0.5, 1-2 bands of 1-8 mel bins).

Same as Phase 1: data, splits, speakers, speech mixing (p_mixed, TSR range, speech-only negatives),
features, the four architectures (and their initialisation), loss, pos_weight 49, Adam, batch 32.
Model init and the base mixture draws use the same seeds as Phase 1, so a Phase 2 run and the Phase 1
run with the same seed start from the same weights (paired comparison).

Run names: <kind>-S-<recipe>_seed<seed>, e.g. M-S-R2_seed2026.
Big files  -> OUT/phase2/runs/<name>/        final.pt, val_scores.npy (final epoch), last.pt (resume)
Small files-> ROOT/results/phase2/runs/<name>/ log.csv, summary.json
"""
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .train import TRAIN_CFG, TrainSampler, predict, ap_table, mean_ap

RECIPES = {
    "R1": {**TRAIN_CFG, "epochs": 40, "schedule": "cosine", "selection": "final epoch", "augment": False},
    "R2": {**TRAIN_CFG, "epochs": 40, "schedule": "cosine", "selection": "final epoch", "augment": True},
}
for _r in RECIPES.values():                        # not used in Phase 2 (no early stopping)
    _r.pop("max_epochs"); _r.pop("patience")

AUG_CFG = {
    "time_shift": "circular, uniform over the 5 s clip",
    "gain_db": 6.0,                                 # whole mix, uniform in [-6, +6] dB
    "p_background": 0.3,
    "background_db_below_mix": [10.0, 30.0],        # uniform
    "background_classes": ["rain", "wind", "vacuum_cleaner", "washing_machine", "engine", "crackling_fire"],
    "p_freq_mask": 0.5,
    "freq_mask_bands": [1, 2],                      # uniform choice
    "freq_mask_width_bins": [1, 8],                 # uniform integer, out of 64 mel bins
}
MODELS_ORDER = ["M", "L", "P", "G"]                 # G last: dropped first if time is short
SEEDS = [2026, 2027, 2028, 2029, 2030]


def run_name(kind, recipe, seed):
    return f"{kind}-S-{recipe}_seed{seed}"


def default_dirs(cfg=Config):
    return cfg.OUT / "phase2" / "runs", cfg.ROOT / "results" / "phase2" / "runs"


# --------------------------------------------------------------------------- augmentation
class AugSampler(TrainSampler):
    """Phase 1 sampler (mode "S") + R2 augmentation.

    The base draws (order, speech segments, TSR) use the Phase 1 rng exactly as before; all augmentation
    draws come from a separate rng, so R1 and R2 see the same base mixtures for the same seed.
    Yields (waves (B, 80000), labels (B, 3), fmask (B, 2, 2) = [start, width] per band, width 0 = none).
    """

    def __init__(self, waves, rows, speech, rng, aug_rng, augment, tcfg, acfg=AUG_CFG, cfg=Config):
        super().__init__(waves, rows, speech, "S", rng, tcfg, cfg)
        self.augment, self.arng, self.a = augment, aug_rng, acfg
        bg = set(acfg["background_classes"])
        self.bg_idx = np.array([i for i, r in enumerate(rows) if r["category"] in bg])
        assert all(rows[i]["partition"] == "train" for i in self.bg_idx)

    def _augment(self, y):
        from .data import active_power, PEAK_MAX
        r, a = self.arng, self.a
        if r.random() < a["p_background"]:
            bg = np.roll(self.waves[self.bg_idx[r.integers(len(self.bg_idx))]], int(r.integers(self.n)))
            pm, pb = active_power(y), active_power(bg)
            if pm > 0 and pb > 0:
                lo, hi = a["background_db_below_mix"]
                y = y + np.sqrt(pm / (pb * 10 ** (r.uniform(lo, hi) / 10))) * bg
        y = y * 10 ** (r.uniform(-a["gain_db"], a["gain_db"]) / 20)
        peak = float(np.abs(y).max())
        if peak > PEAK_MAX:
            y = y * (PEAK_MAX / peak)
        return y.astype(np.float32)

    def _fmask(self):
        m = np.zeros((2, 2), np.int64)
        if self.augment and self.arng.random() < self.a["p_freq_mask"]:
            lo, hi = self.a["freq_mask_width_bins"]
            for b in range(int(self.arng.integers(self.a["freq_mask_bands"][0], self.a["freq_mask_bands"][1] + 1))):
                w = int(self.arng.integers(lo, hi + 1))
                m[b] = [int(self.arng.integers(0, 64 - w + 1)), w]
        return m

    def epoch(self):
        from .data import mix, speech_only, active_power
        N = len(self.waves)
        items = [("clip", i) for i in range(N)] + [("speech", -1)] * int(round(self.t["speech_only_frac"] * N))
        order = self.rng.permutation(len(items))
        B = self.t["batch"]
        for b in range(0, len(order), B):
            xs, ys, ms = [], [], []
            for j in order[b:b + B]:
                kind, i = items[j]
                if kind == "speech":
                    y, lab = speech_only(self._speech()), np.zeros(3, np.float32)
                else:
                    y, lab = self.waves[i], self.Y[i]
                    if self.augment:
                        y = np.roll(y, int(self.arng.integers(self.n)))
                    if self.rng.random() < self.t["p_mixed"] and active_power(y) > 0:
                        y = mix(y, self._speech(), self.rng.uniform(self.t["tsr_lo"], self.t["tsr_hi"]))[0]
                if self.augment:
                    y = self._augment(y)
                xs.append(y); ys.append(lab); ms.append(self._fmask())
            yield np.stack(xs), np.stack(ys), np.stack(ms)


def apply_fmask(x, masks):
    """x: normalised log-mel (B, 1, 64, T); masked bins are set to 0 (= the training mean)."""
    for i, m in enumerate(masks):
        for f0, w in m:
            if w > 0:
                x[i, :, f0:f0 + w, :] = 0.0
    return x


# --------------------------------------------------------------------------- one run
def train_run_p2(kind, recipe, seed, waves, rows, speech, ev, feat, device, cfg=Config, epochs=None,
                 out_dir=None, res_dir=None, verbose=True):
    from .config import seed_everything
    from .models import Detector, count_params
    tcfg = dict(RECIPES[recipe])
    if epochs is not None:                          # smoke test only
        tcfg["epochs"] = epochs
    d_out, d_res = default_dirs(cfg)
    name = run_name(kind, recipe, seed)
    big, small = (out_dir or d_out) / name, (res_dir or d_res) / name
    big.mkdir(parents=True, exist_ok=True)
    small.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)                           # same init as the Phase 1 run with this seed
    rng, aug_rng = np.random.default_rng([seed, 10]), np.random.default_rng([seed, 20])
    model = Detector(kind).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["epochs"], eta_min=0.0)
    pos_weight = torch.full((3,), tcfg["pos_weight"], device=device)
    sampler = AugSampler(waves, rows, speech, rng, aug_rng, tcfg["augment"], tcfg, cfg=cfg)

    log, start_ep, minutes_before, t_start = [], 1, 0.0, time.time()
    if (big / "last.pt").exists():                  # resume an interrupted run
        ck = torch.load(big / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.bit_generator.state, aug_rng.bit_generator.state = ck["rng"], ck["aug_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        log, start_ep, minutes_before = ck["log"], ck["epoch"] + 1, ck["minutes"]
        if verbose:
            print(f"  {name}: resuming after epoch {ck['epoch']}", flush=True)

    scores = None
    for ep in range(start_ep, tcfg["epochs"] + 1):
        model.train()
        t0, losses, lr = time.time(), [], opt.param_groups[0]["lr"]
        for xb, yb, mb in sampler.epoch():
            with torch.no_grad():
                x = apply_fmask(feat(torch.from_numpy(xb).to(device)), mb)
            loss = F.binary_cross_entropy_with_logits(model(x)[0], torch.from_numpy(yb).to(device),
                                                      pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        scores = predict(model, ev.X)               # monitoring only, never used to choose an epoch
        table = ap_table(scores, ev, cfg)
        row = {"epoch": ep, "lr": lr, "train_loss": float(np.mean(losses)), "val_mean_ap": mean_ap(table),
               **{f"ap_{c}": float(np.mean(list(v.values()))) for c, v in table.items()},
               "seconds": time.time() - t0}
        log.append(row)
        if verbose:
            print(f"  {name} ep {ep:2d}  lr {lr:.1e}  loss {row['train_loss']:.3f}  val mAP {row['val_mean_ap']:.3f} "
                  f"(clean {row['ap_clean']:.2f} / 0dB {row['ap_0']:.2f} / -5dB {row['ap_-5']:.2f})  "
                  f"{row['seconds']:.0f}s", flush=True)
        with open(small / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log[0]))
            w.writeheader()
            w.writerows(log)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": rng.bit_generator.state, "aug_rng": aug_rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "log": log, "epoch": ep, "minutes": minutes_before + (time.time() - t_start) / 60},
                   big / "last.pt")

    if scores is None:                              # resumed after the last epoch had already finished
        model.load_state_dict(torch.load(big / "last.pt", map_location=device, weights_only=False)["model"])
        scores = predict(model, ev.X)
        table = ap_table(scores, ev, cfg)
    torch.save(model.state_dict(), big / "final.pt")
    np.save(big / "val_scores.npy", scores)
    summary = {"name": name, "kind": kind, "mode": "S", "recipe": recipe, "seed": seed,
               "params": count_params(model), "epochs_run": len(log),
               "final_val_mean_ap": mean_ap(table), "final_val_ap": table,
               "max_val_mean_ap_info_only": max(r["val_mean_ap"] for r in log),
               "minutes": minutes_before + (time.time() - t_start) / 60,
               "train_cfg": tcfg, "aug_cfg": AUG_CFG if tcfg["augment"] else None,
               "status": "Phase 2, validation (final epoch, not selected)"}
    json.dump(summary, open(small / "summary.json", "w"), indent=1)
    (big / "last.pt").unlink(missing_ok=True)
    return summary, log


# =========================================================================== evaluation helpers (notebooks 09-12)
CONFIGS_ALL = [(k, r) for r in ["R1", "R2"] for k in MODELS_ORDER]
P1_RUNS = ["P-S", "G-S", "L-S", "M-S"]               # Phase 1 runs compared with Phase 2 (speech training)


def complete_configs(res_dir, seeds=SEEDS):
    """Configurations (kind, recipe) whose runs exist for ALL seeds (only these are frozen and tested)."""
    return [(k, r) for k, r in CONFIGS_ALL
            if all((res_dir / run_name(k, r, s) / "summary.json").exists() for s in seeds)]


def sha256(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_p2_model(kind, recipe, seed, device, out_dir=None, cfg=Config):
    from .models import Detector
    m = Detector(kind).to(device)
    m.load_state_dict(torch.load((out_dir or default_dirs(cfg)[0]) / run_name(kind, recipe, seed) / "final.pt",
                                 map_location=device))
    return m.eval()


def load_p1_model(run, seed, device, cfg=Config):
    from .models import Detector
    m = Detector(run[0]).to(device)
    m.load_state_dict(torch.load(cfg.OUT / "runs" / f"{run}_seed{seed}" / "best.pt", map_location=device))
    return m.eval()


@torch.no_grad()
def frame_logits_many(model, feat, waves, device, batch=32):
    """Equal-length waveforms (N, n) -> frame logits (N, T, 3) (causal model, whole signal at once)."""
    model.eval()
    out = []
    for i in range(0, len(waves), batch):
        x = feat(torch.from_numpy(np.ascontiguousarray(waves[i:i + batch])).to(device))
        out.append(model(x)[1].float().cpu())
    return torch.cat(out).numpy()


def windowed_lme_batch(frame_logits, W):
    """Vectorised analysis.windowed_lme: log-mean-exp over the last W frames (fewer at the start). (N,T,3)->(N,T,3)"""
    z = torch.from_numpy(np.asarray(frame_logits, np.float64))
    N, T, K = z.shape
    zp = torch.cat([torch.full((N, W - 1, K), -float("inf"), dtype=z.dtype), z], 1)
    win = zp.unfold(1, W, 1)                                  # (N, T, K, W)
    cnt = torch.clamp(torch.arange(1, T + 1, dtype=z.dtype), max=W)
    return (torch.logsumexp(win, -1) - torch.log(cnt)[None, :, None]).numpy()


@torch.no_grad()
def delta_variation(model, X, batch=256):
    """Plan Q4: for each item and channel, std of delta over time / mean over time; averaged over channels+items."""
    model.eval()
    blk = model.block
    blk.record_delta = True
    vals = []
    for i in range(0, len(X), batch):
        model(X[i:i + batch])
        d = blk.last_delta.float()                            # (B, T, E)
        vals.append((d.std(1) / d.mean(1)).mean(1).cpu())
    blk.record_delta = False
    return float(torch.cat(vals).mean())


def verdict(d):
    """Phase 1 rule: all seeds the same sign and |mean| > std."""
    d = np.asarray(d, float)
    if len(d) > 1 and (np.all(d > 0) or np.all(d < 0)) and abs(d.mean()) > d.std(ddof=1):
        return "supported" if d.mean() > 0 else "reversed"
    return "not supported / unclear"

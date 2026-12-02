"""Training utilities (Steps 9-10, Person B)."""
import time

import torch
import torch.nn.functional as F

from .config import Config


def labels_from_rows(rows, cfg=Config):
    """(N, 3) multi-hot targets: column k = 1 if the clip's target is cfg.TARGETS[k]."""
    return torch.tensor([[float(r["target"] == t) for t in cfg.TARGETS] for r in rows])


def overfit_test(model, x, y, steps=400, lr=1e-3, loss_tol=0.05, device="cpu", log_every=100):
    """Step 9: the model must memorise a small batch (x, y).

    Full-batch Adam on plain BCE. Passes if the final training loss < loss_tol and every
    clip/target decision (sigmoid > 0.5) is correct in eval mode.
    Returns dict(ok, loss, acc, steps, seconds, history).
    """
    model = model.to(device).train()
    x, y = x.to(device), y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        loss = F.binary_cross_entropy_with_logits(model(x)[0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"    step {step:4d}  loss {hist[-1]:.4f}")
    model.eval()
    with torch.no_grad():
        logits = model(x)[0]
        loss_eval = F.binary_cross_entropy_with_logits(logits, y).item()
        acc = ((logits > 0).float() == y).float().mean().item()
    ok = loss_eval < loss_tol and acc == 1.0
    return {"ok": ok, "loss": loss_eval, "acc": acc, "steps": steps, "seconds": time.time() - t0,
            "history": hist}


# =========================================================================== Step 10
import csv
import json

import numpy as np

TRAIN_CFG = {
    "lr": 1e-3, "batch": 32, "max_epochs": 60, "patience": 10, "pos_weight": 49.0,
    "p_mixed": 0.75, "tsr_lo": -5.0, "tsr_hi": 15.0, "speech_only_frac": 0.10,
}


# --------------------------------------------------------------------------- in-memory data
def load_wave_cache(partition="train", cfg=Config, progress=True):
    """Resampled ESC clips (N, 80000) float32 + rows, cached to OUT/cache (built once)."""
    from tqdm.auto import tqdm
    from .data import load_esc
    rows = [r for r in csv.DictReader(open(cfg.SPLITS / "esc50_splits.csv")) if r["partition"] == partition]
    path = cfg.OUT / "cache" / f"esc_{partition}_wave.npy"
    if path.exists():
        waves = np.load(path)
    else:
        waves = np.stack([load_esc(r["filename"], cfg) for r in tqdm(rows, desc=f"cache {partition} clips",
                                                                       disable=not progress)])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, waves)
    assert len(waves) == len(rows)
    return waves, rows


def load_speech_cache(partition="train", cfg=Config, progress=True):
    """Per-speaker concatenated speech (int16 to save RAM), cached to OUT/cache."""
    import soundfile as sf
    from tqdm.auto import tqdm
    path = cfg.OUT / "cache" / f"speech_{partition}.npz"
    if not path.exists():
        utts = [u for u in csv.DictReader(open(cfg.SPLITS / "speech_utterances.csv")) if u["partition"] == partition]
        by_spk = {}
        for u in tqdm(utts, desc=f"cache {partition} speech", disable=not progress):
            y, sr = sf.read(cfg.DATA / u["path"], dtype="int16")
            assert sr == cfg.SR
            by_spk.setdefault(u["speaker"], []).append(y)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{s: np.concatenate(v) for s, v in by_spk.items()})
    d = np.load(path)
    return {s: d[s] for s in d.files}


class TrainSampler:
    """Draws a fresh training epoch (new mixtures every epoch), as waveforms.

    mode "S": p_mixed of clips mixed with speech at TSR ~ U(tsr_lo, tsr_hi), rest clean,
              plus speech_only_frac * N extra speech-only clips (all labels 0).
    mode "O": clean clips only.
    """

    def __init__(self, waves, rows, speech, mode, rng, tcfg=TRAIN_CFG, cfg=Config):
        assert mode in ("S", "O")
        self.waves, self.mode, self.rng, self.t, self.cfg = waves, mode, rng, tcfg, cfg
        self.Y = labels_from_rows(rows, cfg).numpy()
        self.speakers = sorted(speech)
        self.speech = speech
        self.n = int(cfg.SR * cfg.CLIP_S)

    def _speech(self):
        s = self.speech[self.speakers[self.rng.integers(len(self.speakers))]]
        i = int(self.rng.integers(len(s) - self.n + 1))
        return s[i:i + self.n].astype(np.float32) / 32768.0

    def epoch(self):
        """Yields (wave batch (B, 80000) float32, label batch (B, 3)) in random order."""
        from .data import mix, speech_only, active_power
        N = len(self.waves)
        items = [("clip", i) for i in range(N)]
        if self.mode == "S":
            items += [("speech", -1)] * int(round(self.t["speech_only_frac"] * N))
        order = self.rng.permutation(len(items))
        B = self.t["batch"]
        for b in range(0, len(order), B):
            xs, ys = [], []
            for j in order[b:b + B]:
                kind, i = items[j]
                if kind == "speech":
                    xs.append(speech_only(self._speech()))
                    ys.append(np.zeros(3, np.float32))
                    continue
                y = self.waves[i]
                if self.mode == "S" and self.rng.random() < self.t["p_mixed"] and active_power(y) > 0:
                    y = mix(y, self._speech(), self.rng.uniform(self.t["tsr_lo"], self.t["tsr_hi"]))[0]
                xs.append(y)
                ys.append(self.Y[i])
            yield np.stack(xs), np.stack(ys)


# --------------------------------------------------------------------------- evaluation
class EvalSet:
    """Fixed evaluation set (Step 7): normalised features on the device + manifest."""

    def __init__(self, partition="val", feat=None, device="cpu", cfg=Config):
        self.rows = list(csv.DictReader(open(cfg.SPLITS / f"{partition}_fixed_manifest.csv")))
        raw = torch.from_numpy(np.load(cfg.OUT / "eval" / f"{partition}_logmel_raw.npy"))
        m, s = feat.mean.cpu(), feat.std.cpu()
        self.X = ((raw - m[None, :, None]) / s[None, :, None]).unsqueeze(1).to(device)   # (N,1,64,251)
        self.Y = labels_from_rows(self.rows, cfg).numpy()
        self.cond = np.array([r["tsr"] if r["kind"] == "clip" else "speech_only" for r in self.rows])


@torch.no_grad()
def predict(model, X, batch=256):
    model.eval()
    return torch.cat([model(X[i:i + batch])[0] for i in range(0, len(X), batch)]).float().cpu().numpy()


CONDITIONS = ["clean", "10", "5", "0", "-5"]


def ap_table(scores, ev, cfg=Config):
    """AP per condition (that condition's clips only) x target. Returns {cond: {target: AP}}."""
    from sklearn.metrics import average_precision_score
    out = {}
    for c in CONDITIONS:
        m = ev.cond == c
        out[c] = {t: float(average_precision_score(ev.Y[m, k], scores[m, k])) for k, t in enumerate(cfg.TARGETS)}
    return out


def mean_ap(table):
    """Selection metric: macro-AP (mean over targets) averaged over the 5 conditions."""
    return float(np.mean([np.mean(list(v.values())) for v in table.values()]))


# --------------------------------------------------------------------------- one run
def train_run(kind, mode, seed, waves, rows, speech, ev, feat, device, tcfg=TRAIN_CFG, cfg=Config,
              verbose=True):
    """Train one condition (e.g. kind="M", mode="S") with one seed; early-stop on val mean AP.

    Saves to OUT/runs/<name>/          : best.pt, val_scores.npy (best epoch)
    and to ROOT/results/runs/<name>/   : log.csv, summary.json (small, committed).
    """
    from .config import seed_everything
    from .models import Detector, count_params
    name = f"{kind}-{mode}_seed{seed}"
    big, small = cfg.OUT / "runs" / name, cfg.ROOT / "results" / "runs" / name
    big.mkdir(parents=True, exist_ok=True)
    small.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    rng = np.random.default_rng([seed, 10])
    model = Detector(kind).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    pos_weight = torch.full((3,), tcfg["pos_weight"], device=device)
    sampler = TrainSampler(waves, rows, speech, mode, rng, tcfg, cfg)

    log, best, best_ep, bad, best_table, t_start = [], -1.0, -1, 0, None, time.time()
    start_ep, minutes_before = 1, 0.0
    if (big / "last.pt").exists():                       # resume an interrupted run
        ck = torch.load(big / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        log, best, best_ep, bad, best_table = ck["log"], ck["best"], ck["best_ep"], ck["bad"], ck["best_table"]
        start_ep, minutes_before = ck["epoch"] + 1, ck["minutes"]
        if verbose:
            print(f"  {name}: resuming after epoch {ck['epoch']} (best {best:.3f} at epoch {best_ep})", flush=True)
        if bad >= tcfg["patience"]:
            start_ep = tcfg["max_epochs"] + 1            # it had already stopped
    for ep in range(start_ep, tcfg["max_epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for xb, yb in sampler.epoch():
            with torch.no_grad():
                x = feat(torch.from_numpy(xb).to(device))
            loss = F.binary_cross_entropy_with_logits(model(x)[0], torch.from_numpy(yb).to(device),
                                                      pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        scores = predict(model, ev.X)
        table = ap_table(scores, ev, cfg)
        val = mean_ap(table)
        row = {"epoch": ep, "train_loss": float(np.mean(losses)), "val_mean_ap": val,
               **{f"ap_{c}": float(np.mean(list(v.values()))) for c, v in table.items()},
               "seconds": time.time() - t0}
        log.append(row)
        improved = val > best
        if improved:
            best, best_ep, bad, best_table = val, ep, 0, table
            torch.save(model.state_dict(), big / "best.pt")
            np.save(big / "val_scores.npy", scores)
        else:
            bad += 1
        if verbose:
            print(f"  {name} ep {ep:2d}  loss {row['train_loss']:.3f}  val mAP {val:.3f} "
                  f"(clean {row['ap_clean']:.2f} / 0dB {row['ap_0']:.2f} / -5dB {row['ap_-5']:.2f})"
                  f"  {row['seconds']:.0f}s{'  *' if improved else ''}", flush=True)
        with open(small / "log.csv", "w", newline="") as f:      # rewritten every epoch -> live progress
            w = csv.DictWriter(f, fieldnames=list(log[0]))
            w.writeheader()
            w.writerows(log)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "log": log, "best": best, "best_ep": best_ep, "bad": bad, "best_table": best_table,
                    "epoch": ep, "minutes": minutes_before + (time.time() - t_start) / 60}, big / "last.pt")
        if bad >= tcfg["patience"]:
            break

    summary = {"name": name, "kind": kind, "mode": mode, "seed": seed, "params": count_params(model),
               "best_epoch": best_ep, "epochs_run": len(log), "best_val_mean_ap": best,
               "best_val_ap": best_table, "minutes": minutes_before + (time.time() - t_start) / 60,
               "train_cfg": tcfg, "status": "preliminary, validation"}
    json.dump(summary, open(small / "summary.json", "w"), indent=1)
    (big / "last.pt").unlink(missing_ok=True)            # finished: the resume file is no longer needed
    return summary, log

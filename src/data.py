"""Data splits, speech partitions, mixing and features (Person A)."""
import csv
from pathlib import Path

from .config import Config


# ---------------------------------------------------------------- Step 3: ESC-50 splits
def make_esc_splits(cfg=Config):
    """Folds 1-3 train, fold 4 val, fold 5 test.

    Validation clips cut from the same source recording (src_file) as a test clip
    are dropped, otherwise the test set leaks into threshold/model selection.
    Returns (rows, dropped): rows are dicts with filename, fold, category, src_file,
    partition, target (target name or "" for non-targets).
    """
    with open(cfg.ESC / "meta" / "esc50.csv", newline="") as f:
        meta = list(csv.DictReader(f))

    test_src = {r["src_file"] for r in meta if cfg.FOLD_PARTITION[int(r["fold"])] == "test"}
    rows, dropped = [], []
    for r in meta:
        part = cfg.FOLD_PARTITION[int(r["fold"])]
        if part != "test" and r["src_file"] in test_src:
            dropped.append(r)
            continue
        rows.append({
            "filename": r["filename"],
            "fold": int(r["fold"]),
            "category": r["category"],
            "src_file": r["src_file"],
            "partition": part,
            "target": r["category"] if r["category"] in cfg.TARGETS else "",
        })
    return rows, dropped


def check_esc_splits(rows, cfg=Config):
    """Step 3 check: 1200/398/400 clips, 24/8/8 positives per target (7 for one in val)."""
    counts = {p: sum(r["partition"] == p for r in rows) for p in ("train", "val", "test")}
    pos = {p: {t: sum(r["partition"] == p and r["target"] == t for r in rows) for t in cfg.TARGETS}
           for p in counts}
    assert counts == {"train": 1200, "val": 398, "test": 400}, counts
    assert all(v == 24 for v in pos["train"].values()), pos["train"]
    assert all(v == 8 for v in pos["test"].values()), pos["test"]
    assert sorted(pos["val"].values()) == [7, 8, 8], pos["val"]
    # no source recording shared between test and any other partition
    test_src = {r["src_file"] for r in rows if r["partition"] == "test"}
    assert not any(r["src_file"] in test_src for r in rows if r["partition"] != "test")
    for f in (cfg.ESC / "audio" / r["filename"] for r in rows):
        assert f.exists(), f
    return counts, pos


# ---------------------------------------------------------------- Step 4: speech partitions
def read_speakers(subset_dir: Path, subset: str):
    """Speaker metadata from LibriSpeech SPEAKERS.TXT, limited to speakers present in subset_dir."""
    present = {d.name for d in subset_dir.iterdir() if d.is_dir()}
    out = {}
    with open(subset_dir.parent / "SPEAKERS.TXT", encoding="utf-8") as f:
        for line in f:
            if line.startswith(";"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4 and parts[2] == subset and parts[0] in present:
                out[parts[0]] = {"gender": parts[1], "minutes": float(parts[3])}
    assert set(out) == present, f"{subset}: SPEAKERS.TXT and folders disagree"
    return out


def make_speaker_splits(cfg=Config, n_val_per_gender=5, seed=None):
    """dev-clean -> 30 train / 10 val speakers (gender-balanced, seeded); test-clean -> 40 test.

    Returns rows: speaker, gender, subset, partition, minutes, n_utts.
    """
    import random
    rng = random.Random(cfg.SEED if seed is None else seed)
    rows = []
    for subset, sdir in (("dev-clean", cfg.LS_DEV), ("test-clean", cfg.LS_TEST)):
        spk = read_speakers(sdir, subset)
        if subset == "dev-clean":
            val = set()
            for g in ("F", "M"):
                ids = sorted(s for s, m in spk.items() if m["gender"] == g)
                val |= set(rng.sample(ids, n_val_per_gender))
        for s in sorted(spk, key=int):
            part = "test" if subset == "test-clean" else ("val" if s in val else "train")
            rows.append({
                "speaker": s,
                "gender": spk[s]["gender"],
                "subset": subset,
                "partition": part,
                "minutes": spk[s]["minutes"],
                "n_utts": sum(1 for _ in (sdir / s).rglob("*.flac")),
            })
    return rows


def list_utterances(speaker_rows, cfg=Config):
    """One row per .flac: path (relative to Dataset/), speaker, partition."""
    root = {"dev-clean": cfg.LS_DEV, "test-clean": cfg.LS_TEST}
    out = []
    for r in speaker_rows:
        for f in sorted((root[r["subset"]] / r["speaker"]).rglob("*.flac")):
            out.append({"path": f.relative_to(cfg.DATA).as_posix(),
                        "speaker": r["speaker"], "partition": r["partition"]})
    return out


def check_speaker_splits(rows):
    """Step 4 check: 30/10/40 speakers, gender-balanced, no speaker in two partitions."""
    by_part = {p: [r for r in rows if r["partition"] == p] for p in ("train", "val", "test")}
    counts = {p: len(v) for p, v in by_part.items()}
    genders = {p: {g: sum(r["gender"] == g for r in v) for g in ("F", "M")} for p, v in by_part.items()}
    assert counts == {"train": 30, "val": 10, "test": 40}, counts
    assert genders["train"] == {"F": 15, "M": 15} and genders["val"] == {"F": 5, "M": 5}, genders
    sets = {p: {r["speaker"] for r in v} for p, v in by_part.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"]), "speaker appears in two partitions"
    assert all(r["subset"] == "test-clean" for r in by_part["test"])
    assert all(r["subset"] == "dev-clean" for r in by_part["train"] + by_part["val"])
    return counts, genders


# ---------------------------------------------------------------- Step 5: mixing
FRAME = 320            # 20 ms at 16 kHz, used only to find active frames
ACTIVE_DB = 20.0       # a frame is active if within 20 dB of the loudest frame
PEAK_MAX = 0.99        # mixtures are scaled down (both sources together) if they would clip
SPEECH_ONLY_DBFS = -25.0  # active level of speech-only clips


def load_esc(filename, cfg=Config):
    """ESC-50 clip -> float32 mono at cfg.SR, exactly CLIP_S seconds (80,000 samples)."""
    import numpy as np
    import soundfile as sf
    import librosa
    y, sr = sf.read(cfg.ESC / "audio" / filename, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != cfg.SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=cfg.SR, res_type="soxr_hq")
    return _fix_length(y, int(cfg.SR * cfg.CLIP_S))


def _fix_length(y, n):
    import numpy as np
    y = np.asarray(y, dtype=np.float32)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def active_power(y, frame=FRAME, active_db=ACTIVE_DB):
    """Mean power over active frames (frames within active_db of the loudest frame).

    Whole-clip power would count the silence around a short knock and make the
    target look quieter than it sounds, so TSR is measured on active frames only.
    """
    import numpy as np
    n = len(y) // frame
    p = (y[: n * frame].reshape(n, frame).astype(np.float64) ** 2).mean(axis=1)
    if p.max() <= 0:
        return 0.0
    active = p >= p.max() * 10 ** (-active_db / 10)
    return float(p[active].mean())


def tsr_db(target, speech):
    import numpy as np
    return 10 * np.log10(active_power(target) / active_power(speech))


def speech_segment(utts, rng, cfg=Config, n=None):
    """Random n-sample speech segment from one random speaker of `utts` (rows of speech_utterances.csv).

    Utterances of that speaker are concatenated in random order until long enough,
    then a random window is cut.
    """
    import numpy as np
    import soundfile as sf
    n = n or int(cfg.SR * cfg.CLIP_S)
    speakers = sorted({u["speaker"] for u in utts})
    spk = speakers[rng.integers(len(speakers))]
    own = [u for u in utts if u["speaker"] == spk]
    pieces, total = [], 0
    for i in rng.permutation(len(own)):
        y, sr = sf.read(cfg.DATA / own[i]["path"], dtype="float32")
        assert sr == cfg.SR, sr
        pieces.append(y)
        total += len(y)
        if total >= n:
            break
    y = np.concatenate(pieces)
    if len(y) < n:                       # speaker has < 5 s in total (should not happen)
        y = np.pad(y, (0, n - len(y)))
    start = int(rng.integers(len(y) - n + 1))
    return y[start:start + n].astype(np.float32), spk


def mix(target, speech, tsr):
    """Scale speech so that active-frame TSR == tsr dB, add, and avoid clipping.

    Returns (mixture, info). The final peak scaling is applied to both sources,
    so it does not change the TSR. info holds the scaled sources for checking.
    """
    import numpy as np
    pt, ps = active_power(target), active_power(speech)
    if pt <= 0 or ps <= 0:
        raise ValueError("silent target or speech")
    g = np.sqrt(pt / (ps * 10 ** (tsr / 10)))
    t, s = target.astype(np.float32), (g * speech).astype(np.float32)
    m = t + s
    peak = float(np.abs(m).max())
    k = PEAK_MAX / peak if peak > PEAK_MAX else 1.0
    t, s = t * k, s * k
    return t + s, {"tsr_req": tsr, "tsr_meas": tsr_db(t, s), "speech_gain": g * k, "peak_scale": k,
                   "target": t, "speech": s}


def speech_only(speech, dbfs=SPEECH_ONLY_DBFS):
    """Speech alone at a fixed active level (for speech-only negatives)."""
    import numpy as np
    g = np.sqrt(10 ** (dbfs / 10) / active_power(speech))
    y = (g * speech).astype(np.float32)
    peak = float(np.abs(y).max())
    return y * (PEAK_MAX / peak) if peak > PEAK_MAX else y


# ---------------------------------------------------------------- Step 7: fixed evaluation set
EVAL_TSRS = ["clean", 10, 5, 0, -5]


def eval_item_rng(cfg, partition, kind, i):
    """Independent, reproducible RNG per item (does not depend on build order)."""
    import numpy as np
    tag = {"val": 7, "test": 13}[partition] * 10 + {"clip": 1, "speech": 2}[kind]
    return np.random.default_rng([cfg.SEED, tag, i])


def build_eval_set(clips, utts, partition, n_speech_only=200, cfg=Config, progress=True):
    """Every clip at clean / +10 / +5 / 0 / -5 dB plus n speech-only clips.

    The same speech segment is used for all TSRs of one clip, so TSR conditions are
    paired. Returns (manifest rows, raw log-mel array (N, 64, 251) float32).
    """
    import numpy as np
    import torch
    from tqdm.auto import tqdm
    from .features import LogMel
    f = LogMel()
    rows, feats = [], []

    def add(wav, row):
        row["idx"] = len(rows)
        rows.append(row)
        feats.append(f.raw(torch.from_numpy(wav))[0, 0].numpy())

    for i, r in enumerate(tqdm(clips, desc=f"{partition} clips", disable=not progress)):
        rng = eval_item_rng(cfg, partition, "clip", i)
        y = load_esc(r["filename"], cfg)
        s, spk = speech_segment(utts, rng, cfg)
        for tsr in EVAL_TSRS:
            m = y if tsr == "clean" else mix(y, s, tsr)[0]
            add(m, {"kind": "clip", "item": i, "filename": r["filename"], "category": r["category"],
                    "target": r["target"], "tsr": tsr, "speaker": "" if tsr == "clean" else spk})
    for i in tqdm(range(n_speech_only), desc=f"{partition} speech-only", disable=not progress):
        rng = eval_item_rng(cfg, partition, "speech", i)
        s, spk = speech_segment(utts, rng, cfg)
        add(speech_only(s), {"kind": "speech_only", "item": i, "filename": "", "category": "speech",
                             "target": "", "tsr": "", "speaker": spk})
    order = ["idx", "kind", "item", "filename", "category", "target", "tsr", "speaker"]
    return [{k: r[k] for k in order} for r in rows], np.stack(feats).astype(np.float32)


def regenerate_eval_wave(row, clips, utts, partition, cfg=Config):
    """Rebuild one item's waveform from its manifest row (for listening / checks)."""
    kind = "speech" if row["kind"] == "speech_only" else "clip"
    i = int(row["item"])
    rng = eval_item_rng(cfg, partition, kind, i)
    s, _ = speech_segment(utts, rng, cfg)
    if kind == "speech":
        return speech_only(s)
    y = load_esc(clips[i]["filename"], cfg)
    tsr = row["tsr"]
    return y if str(tsr) == "clean" else mix(y, s, float(tsr))[0]


def save_rows(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

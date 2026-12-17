# inference.py — offline evaluator entry point for Submission 3 (3-model forensic ensemble).
#
#   python inference.py --input-dir <folder of test images> --output <predictions.csv>
#   (also accepts: positional "<input_dir> <output>", --input_dir/--data-dir, --output-csv, and the INPUT_DIR /
#    OUTPUT_PATH environment variables; an output that is a folder gets predictions.csv inside it)
#
# * Zero network: every architecture is built from weights/ensemble_config.json (no pretrained download exists in
#   fx_common), and every tensor comes from ./weights/ next to this file.
# * Decides from pixels only: file names are used as ids, never as features.
# * Branch A: CLIP-L/14 + DINOv2-L/14 frozen probe (6 crops -> 3 views), Branch B: ConvNeXt-L @384,
#   Branch C: SRM + FFT dual stream @384. 3-view TTA per branch -> temperature-calibrated probabilities ->
#   learned weights -> learned threshold.
# * Robust: corrupt files -> a row with the fallback label, grayscale / RGBA / palette -> RGB, tiny images ->
#   reflection padding, DataLoader worker failure -> single-process fallback, CUDA OOM -> batch split.
import argparse
import csv
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fx_common as fx  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Deepfake image track: offline 3-model forensic ensemble")
    p.add_argument("positional", nargs="*", help="optional: <input_dir> [<output_csv>]")
    p.add_argument("--input-dir", "--input_dir", "--data-dir", "--test-dir", dest="input_dir",
                   default=os.environ.get("INPUT_DIR") or os.environ.get("SM_CHANNEL_TEST"))
    p.add_argument("--output", "--output-csv", "--output_csv", "--output-path", dest="output",
                   default=os.environ.get("OUTPUT_PATH") or os.environ.get("OUTPUT_CSV"))
    p.add_argument("--weights-dir", default=str(HERE / "weights"))
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto (16 on GPU, 2 on CPU)")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.positional:
        a.input_dir = a.input_dir or a.positional[0]
        if len(a.positional) > 1:
            a.output = a.output or a.positional[1]
    if not a.input_dir:
        p.error("an input directory is required (--input-dir)")
    out = Path(a.output or "predictions.csv")
    if out.is_dir() or (a.output and a.output.endswith(("/", "\\"))):
        out = out / "predictions.csv"
    a.output = out
    return a


def list_files(folder):
    files = [p for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith(".")]
    imgs = [p for p in files if p.suffix.lower() in fx.EXTS or p.suffix == ""]
    return sorted(imgs or files, key=lambda p: p.name)


def collate(items):
    return {"idx": [it["idx"] for it in items], "ok": [it["ok"] for it in items],
            "a": torch.stack([it["a"] for it in items]), "bc": torch.stack([it["bc"] for it in items])}


def shm_free_gb():
    try:
        return shutil.disk_usage("/dev/shm").free / 1e9
    except Exception:
        return 0.0


def main():
    args = parse_args()
    t_start = time.time()
    files = list_files(args.input_dir)
    print(f"{len(files)} files in {args.input_dir}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False                 # same kernels whatever the batch composition
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        print("WARNING: no GPU found, running on CPU (slow)", flush=True)

    weights_dir = Path(args.weights_dir)
    assert (weights_dir / "ensemble_config.json").is_file(), f"missing {weights_dir / 'ensemble_config.json'}"
    cfg, model_a, heads, model_b, model_c = fx.load_ensemble(weights_dir, device)
    thr = float(cfg["threshold"])
    fallback = int(cfg.get("fallback_prediction", 0))
    print(f"loaded ensemble in {time.time() - t_start:.1f}s | weights {cfg['weights']} | T {cfg['temperatures']} "
          f"| threshold {thr:.3f}", flush=True)

    probs = {}                                            # file index -> ensemble probability (None = unreadable)

    def score_batch(batch):
        a, bc, ids, ok = batch["a"], batch["bc"], batch["idx"], batch["ok"]
        keep = [j for j, o in enumerate(ok) if o]
        for j, o in enumerate(ok):
            if not o:
                probs[ids[j]] = None
        if not keep:
            return
        a, bc = a[keep], bc[keep]
        ids = [ids[j] for j in keep]
        try:
            logits = fx.ensemble_view_logits(a, bc, model_a, heads, model_b, model_c, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(ids) == 1:
                raise
            h = len(ids) // 2
            for part in (slice(0, h), slice(h, None)):
                score_batch({"a": a[part], "bc": bc[part], "idx": ids[part], "ok": [True] * len(ids[part])})
            return
        p = fx.combine(logits, cfg)
        for i, v in zip(ids, p):
            probs[i] = float(v) if math.isfinite(float(v)) else None

    bs = args.batch_size or (16 if device.type == "cuda" else 2)
    workers = args.workers if shm_free_gb() > 1.0 else 0
    todo = list(range(len(files)))
    for attempt_workers in ([workers, 0] if workers > 0 else [0]):
        todo = [i for i in range(len(files)) if i not in probs]
        if not todo:
            break
        try:
            if attempt_workers > 0:
                torch.multiprocessing.set_sharing_strategy("file_system")
            ds = torch.utils.data.Subset(fx.InferenceDataset(files), todo)
            dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=attempt_workers,
                                             pin_memory=device.type == "cuda", collate_fn=collate,
                                             prefetch_factor=4 if attempt_workers > 0 else None)
            done, t0 = 0, time.time()
            for batch in dl:
                score_batch(batch)
                done += len(batch["idx"])
                if done % (bs * 40) < bs:
                    rate = done / max(time.time() - t0, 1e-6)
                    print(f"  {done}/{len(todo)} images | {rate:.1f} img/s", flush=True)
        except Exception as exc:                          # worker crash, shm exhaustion, ...
            if attempt_workers == 0:
                raise
            print(f"DataLoader with {attempt_workers} workers failed ({type(exc).__name__}: {exc}); "
                  f"continuing single-process", flush=True)

    rows, n_bad = [], 0
    for i, path in enumerate(files):
        p = probs.get(i)
        if p is None:
            n_bad += 1
            rows.append((path.stem, fallback))
        else:
            rows.append((path.stem, int(p >= thr)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "prediction"])
        w.writerows(rows)

    # self-check of the written file
    assert len(rows) == len(files), "row count mismatch"
    assert all(r[1] in (0, 1) for r in rows), "non-binary prediction"
    assert len({r[0] for r in rows}) == len(rows), "duplicate ids"
    n_fake = sum(r[1] for r in rows)
    print(f"wrote {len(rows)} rows to {args.output} | fake={n_fake} real={len(rows) - n_fake} | unreadable={n_bad} "
          f"| total {time.time() - t_start:.1f}s on {device.type}", flush=True)


if __name__ == "__main__":
    main()

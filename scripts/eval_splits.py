"""Sim-to-real and real-to-real on MM-Fi with subject / room splits.

For every fold, the test set is the real WiFi of the held-out subjects. Two training sets:
- sim-to-real: simulated WiFi of the other subjects only (no real data, and no motion of
  a test subject, since the meshes come from the same MM-Fi recordings)
- real-to-real: real WiFi of the other subjects (upper bound)

Both classifiers are trained per fold: the paper's 33 features + linear softmax, and the CNN.

Protocols (clip names are ``E0x_Syy_Azz``; MM-Fi rooms: E01 = S01-S10 ... E04 = S31-S40):
- mmfi: MM-Fi's standard split (train S01-S30, test S31-S40 = unseen people in room E04)
- loro: leave one room out, 4 folds
- subjects: one fold, test subjects from ``--test-subjects``

Usage:
    python scripts/eval_splits.py --sim PATH/simset --real PATH/real --out PATH/results --protocol mmfi loro
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from rfsim.baseline import first_per_key, fuse, make_baseline, oversample
from rfsim.dataset import load_samples, repetition_table
from rfsim.deep import WindowSpec, make_windows, predict_proba, train

ROOMS = {f"E0{e}": {f"S{s:02d}" for s in range(10 * e - 9, 10 * e + 1)} for e in range(1, 5)}


def subject(s) -> str:
    return s.clip.split("_")[1]


def folds_for(protocol, test_subjects=None):
    if protocol == "mmfi":
        return {"mmfi_S31-S40": ROOMS["E04"]}
    if protocol == "loro":
        return {f"room_{e}": subj for e, subj in ROOMS.items()}
    if protocol == "subjects":
        return {"subjects_" + "-".join(sorted(test_subjects)): set(test_subjects)}
    raise ValueError(protocol)


SKIP_REAL2REAL = False


def sources(tr_sim, tr_real):
    """Training sets to run: sim-to-real only when simulated data is given."""
    return ([("sim2real", tr_sim)] if tr_sim else []) + ([] if SKIP_REAL2REAL else [("real2real", tr_real)])


def recording_scores(proba, y_idx, keys, n_classes):
    """Per unit (window / repetition) accuracy, per recording accuracy and macro F1, confusion."""
    uk, fp = fuse(proba, keys)
    yk = first_per_key(y_idx, keys, uk)
    pk = fp.argmax(1)
    return {"unit_acc": float(np.mean(proba.argmax(1) == y_idx)), "n_units": int(len(y_idx)),
            "rec_acc": float(np.mean(pk == yk)), "rec_f1": float(f1_score(yk, pk, average="macro")),
            "n_rec": int(len(uk)), "cm": confusion_matrix(yk, pk, labels=range(n_classes)).tolist()}


def run_baseline(train_s, test_s, classes, seed):
    Xs, ys, _, _ = repetition_table(train_s)
    Xr, yr, _, kr = repetition_table(test_s)
    Xo, yo = oversample(Xs, ys, np.random.default_rng(seed))
    model = make_baseline().fit(Xo, yo)
    pr = np.zeros((len(yr), len(classes)))
    pr[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(Xr)
    return recording_scores(pr, np.searchsorted(classes, yr), kr, len(classes))


def run_deep(train_s, test_s, classes, epochs, seed, device="cpu", target_s=None):
    spec = WindowSpec()
    Xs, ys, _, _ = make_windows(train_s, spec)
    Xr, yr, _, kr = make_windows(test_s, spec)
    Xg = make_windows(target_s, spec)[0] if target_s else None
    net = train(Xs, np.searchsorted(classes, ys), len(classes), epochs=epochs, seed=seed, log=None, device=device,
                X_target=Xg)
    return recording_scores(predict_proba(net, Xr), np.searchsorted(classes, yr), kr, len(classes))


def md_cm(cm, classes):
    rows = ["| true \\ pred | " + " | ".join(classes) + " |", "| --- " * (len(classes) + 1) + "|"]
    return "\n".join(rows + [f"| {c} | " + " | ".join(str(v) for v in r) + " |" for c, r in zip(classes, cm)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", default=None, help="simulated set; omit for real-to-real only")
    ap.add_argument("--real", help="real set (required unless --report)")
    ap.add_argument("--report", help="only write report.md from DIR/results.json (e.g. from cloud/train_modal.py)")
    ap.add_argument("--out", default="outputs/splits")
    ap.add_argument("--protocol", nargs="+", default=["mmfi", "loro"], choices=("mmfi", "loro", "subjects"))
    ap.add_argument("--test-subjects", nargs="*", default=None)
    ap.add_argument("--max-copy", type=int, default=None, help="use simulated copies 0..max-copy only")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["baseline", "deep"], choices=("baseline", "deep", "dann", "dann_t"))
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--skip-real2real", action="store_true", help="only sim-to-real")
    args = ap.parse_args()
    if args.report:
        print(write_report(json.loads((Path(args.report) / "results.json").read_text()), args.report))
        return
    global SKIP_REAL2REAL
    SKIP_REAL2REAL = args.skip_real2real
    if args.threads:
        torch.set_num_threads(args.threads)

    sim = load_samples(args.sim) if args.sim else []
    if args.max_copy is not None:
        sim = [s for s in sim if s.copy <= args.max_copy]
    real = load_samples(args.real)
    classes = np.unique([s.label for s in (sim or real)])
    real = [s for s in real if s.label in set(classes)]
    print(f"simulated: {len(sim)} recordings; real: {len(real)}; classes: {list(classes)}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"classes": classes.tolist(), "n_sim": len(sim), "n_real": len(real), "args": vars(args), "folds": {}}
    folds = {}
    for p in args.protocol:
        folds.update(folds_for(p, args.test_subjects))
    for name, test_subj in folds.items():
        res = fold_info(sim, real, test_subj)
        for source, _ in sources(sim, real):
            for m in args.models:
                r = run_job(sim, real, classes, test_subj, source, m, args.epochs, args.seed, args.device)
                res[f"{source}/{m}"] = r
                print(f"{name} {source}/{m}: recording acc {r['rec_acc']:.3f}, macro F1 {r['rec_f1']:.3f} "
                      f"({r['n_rec']} rec, {r['seconds']:.0f} s)", flush=True)
        results["folds"][name] = res
        (out / "results.json").write_text(json.dumps(results, indent=1))
    print(write_report(results, out))


def fold_info(sim, real, test_subj) -> dict:
    return {"test_subjects": sorted(test_subj), "n_test": sum(subject(s) in test_subj for s in real),
            "n_train_sim": sum(subject(s) not in test_subj for s in sim),
            "n_train_real": sum(subject(s) not in test_subj for s in real)}


def run_job(sim, real, classes, test_subj, source, model, epochs=30, seed=0, device="cpu") -> dict:
    """Train one model on one training source for one fold; test on the fold's held-out subjects.

    source: sim2real (train sim, test real), real2real (train real, test real), sim2sim (train sim,
    test the unchanged copy 0 of the held-out subjects' simulations: is the simulated task learnable?).
    model: baseline, deep, dann (deep + domain-adversarial with the unlabeled real WiFi of the
    training subjects), dann_t (same, but with the unlabeled real WiFi of the test subjects:
    transductive, as in standard unsupervised domain adaptation).
    """
    if source == "sim2sim":
        test = [s for s in sim if subject(s) in test_subj and s.copy == 0]
    else:
        test = [s for s in real if subject(s) in test_subj]
    tr = [s for s in (real if source == "real2real" else sim) if subject(s) not in test_subj]
    target = None
    if model == "dann":
        target = [s for s in real if subject(s) not in test_subj]
    elif model == "dann_t":
        target = [s for s in real if subject(s) in test_subj]
    t0 = time.time()
    r = (run_baseline(tr, test, classes, seed) if model == "baseline"
         else run_deep(tr, test, classes, epochs, seed, device, target))
    r["seconds"] = round(time.time() - t0, 1)
    return r


def write_report(results, out, title="MM-Fi: sim-to-real and real-to-real") -> str:
    """report.md from results.json content. Returns the summary table."""
    classes = results["classes"]
    folds = results["folds"]
    order = {"sim2sim": 0, "sim2real": 1, "real2real": 2}
    runs = sorted({k for f in folds.values() for k in f if "/" in k}, key=lambda r: (order.get(r.split("/")[0], 3), r))
    lines = [f"# {title}\n",
             f"Simulated recordings: {results['n_sim']}. Real recordings: {results['n_real']}. "
             f"Classes: {', '.join(classes)}.",
             f"Chance is {1 / len(classes):.3f}. Scores are per recording (accuracy / macro F1).\n",
             "| fold | test rec | " + " | ".join(runs) + " |", "| --- " * (len(runs) + 2) + "|"]
    cell = lambda f, r: f"{f[r]['rec_acc']:.3f} / {f[r]['rec_f1']:.3f}" if r in f else "-"
    for name, f in folds.items():
        lines.append(f"| {name} | {f['n_test']} | " + " | ".join(cell(f, r) for r in runs) + " |")
    loro = [n for n in folds if n.startswith("room_")]
    if loro:
        mean = lambda r, k: np.mean([folds[n][r][k] for n in loro if r in folds[n]])
        lines.append("| room mean | | " + " | ".join(f"{mean(r, 'rec_acc'):.3f} / {mean(r, 'rec_f1'):.3f}"
                                                  for r in runs) + " |")
    n_summary = len(lines)
    for name, f in folds.items():
        lines.append(f"\n## {name}\n")
        for r in runs:
            if r in f:
                lines += [f"### {r}\n", md_cm(f[r]["cm"], classes) + "\n"]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "report.md").write_text("\n".join(lines))
    return "\n".join(lines[:n_summary])

if __name__ == "__main__":
    main()

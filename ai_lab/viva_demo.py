"""A read-only walk through the AI for a live demo: the data, training, the model file, one prediction, and the test lock.

    venv-analysis\\Scripts\\python -m ai_lab.viva_demo            # all five parts
    venv-analysis\\Scripts\\python -m ai_lab.viva_demo data       # one part: data, train, model, predict or lock

Nothing in the project is written: the retrained model goes to a temporary folder and is compared with the one the
site uses (app/ai/data/nb_params_v1.json). Only the TRAIN split is read; the test split stays closed.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

from ai_lab import final_run, splits
from ai_lab import naive_bayes as lab_nb
from ai_lab.splits import load_train
from app.ai import naive_bayes as app_nb


def line(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def show_data() -> None:
    """Part 1: where the data is and what one row looks like."""
    line("1. THE DATA  (ai_lab/data/pairs.csv, made by: python -m ai_lab.generate, seed 2026)")
    train = load_train()
    print(f"Train split: {len(train):,} pairs (rider, ride), {train['rider_id'].nunique():,} riders, "
          f"{train['driver_id'].nunique():,} drivers.")
    print(f"Good trips (rating 4 or 5): {train['good'].mean():.4f}  <- this is the prior P(good)")
    print("\nThe 7 evidence columns the model learns from, plus the outcome, for 5 rows:")
    columns = list(app_nb.load_params()["evidence"]) + ["rating", "good"]
    print(train[columns].head(5).to_string(index=False))
    print("\nEmpty = missing (the person hid it). The model skips missing values.")


def show_training() -> None:
    """Part 2: train from scratch into a temporary folder and compare with the site's model."""
    line("2. TRAINING FROM SCRATCH  (ai_lab/naive_bayes.py: fit_spec, likelihood_table, train)")
    site = app_nb.load_params()
    train = load_train()
    meta = {key: site[key] for key in ("seed", "trained_on", "training_file", "training_file_sha256",
                                       "protocol_sha256")}
    fresh = lab_nb.train(train, list(site["evidence"]), site["alpha"], meta)
    with tempfile.TemporaryDirectory() as folder:
        lab_nb.write_params(fresh, Path(folder) / "nb_params_v1.json")
    same = (fresh["variables"] == site["variables"] and fresh["prior_good"] == site["prior_good"])
    print(f"Retrained on {len(train):,} train rows with alpha = {site['alpha']}.")
    print(f"Every learned number equals the site's model file: {same}")


def show_model() -> None:
    """Part 3: what is inside the model file."""
    line("3. THE MODEL FILE  (app/ai/data/nb_params_v1.json)")
    params = app_nb.load_params()
    print(f"prior P(good) = {params['prior_good']:.4f}   ->  prior log-odds = {app_nb.prior_log_odds(params):+.3f}")
    print(f"alpha (Laplace) = {params['alpha']}, explanation threshold = {params['explanation_threshold']}")
    for name in ("shared_interest_count", "detour_min"):
        spec = params["variables"][name]
        edges = f"  edges {spec['edges']}" if "edges" in spec else ""
        print(f"\n{name} ({spec['kind']}{edges})")
        print(f"  {'bin':6s} {'P(bin|good)':>12s} {'P(bin|not good)':>16s} {'log-odds added':>15s}")
        for level in spec["levels"]:
            good, bad = spec["p_good"][level], spec["p_not_good"][level]
            print(f"  {level:6s} {good:12.4f} {bad:16.4f} {math.log(good / bad):+15.3f}")


def show_prediction() -> None:
    """Part 4: one real train row, scored step by step by the SAME function the site uses."""
    line("4. ONE PREDICTION, STEP BY STEP  (app/ai/naive_bayes.py: predict)")
    params = app_nb.load_params()
    row = load_train().iloc[0]
    evidence = {name: (None if app_nb.is_missing(row[name]) else row[name].item()
                       if hasattr(row[name], "item") else row[name]) for name in params["evidence"]}
    prediction = app_nb.predict(params, evidence)
    print(f"Pair {row['pair_id']}: rider {row['rider_id']}, ride {row['ride_id']}")
    total = app_nb.prior_log_odds(params)
    print(f"  start: prior log-odds                          {total:+.3f}")
    for item in prediction.contributions:
        total += item.log_odds
        print(f"  + {item.variable:22s} = {str(evidence[item.variable]):>8s} (bin {item.bin:3s})"
              f"  {item.log_odds:+.3f}   total {total:+.3f}")
    skipped = [name for name in params["evidence"] if evidence[name] is None]
    if skipped:
        print(f"  skipped (missing): {', '.join(skipped)}")
    print(f"  probability = 1 / (1 + e^-({total:.3f})) = {prediction.probability:.3f}"
          f"  ->  match {app_nb.match_percentage(prediction)}%")
    print(f"  reasons shown: {list(prediction.reasons)}")
    print(f"  what really happened in the data: rating {int(row['rating'])}, good = {int(row['good'])}")


def show_lock() -> None:
    """Part 5: the test split cannot be opened by accident, and the final run never runs twice (nothing is opened)."""
    line("5. THE TEST SPLIT IS LOCKED  (ai_lab/splits.py: load_test, ai_lab/final_run.py: require_unopened)")
    try:
        splits.load_test()
    except splits.TestSplitLocked as error:
        print(f"load_test() without final=True -> refused: {error}")
    log = splits.DATA_DIR / splits.ACCESS_LOG
    print(f"\nThe access log ({log.name}) records the one opening: {log.read_text(encoding='utf-8').strip()!r}")
    try:
        final_run.require_unopened()
    except final_run.FinalRunRefused as error:
        print(f"A second final run -> refused: {error}")


PARTS = {"data": show_data, "train": show_training, "model": show_model, "predict": show_prediction,
         "lock": show_lock}


def main(argv=None) -> int:
    chosen = (argv if argv is not None else sys.argv[1:]) or list(PARTS)
    for name in chosen:
        PARTS[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

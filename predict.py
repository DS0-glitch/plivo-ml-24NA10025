"""Ships the trained model. Interface required by the assignment:

    python predict.py --data_dir eot_data/english --out predictions.csv
    python predict.py --data_dir eot_data/hindi   --out predictions.csv

Loads model.pkl (already trained offline by train.py on both language
folders -- see RUNLOG.md / SUMMARY.html) and scores every pause in
--data_dir. Does NOT retrain; works on any folder with the same
labels.csv/audio schema, seen or unseen, and does not require the 'label'
column to be present (see data_utils.build_dataset).
"""
import argparse
import csv
import os
import pickle

from data_utils import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "model.pkl"))
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]

    X, _y, _groups, keys = build_dataset(args.data_dir, has_labels=False)
    p = model.predict_proba(X)[:, 1]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pidx), pi in zip(keys, p):
            w.writerow([tid, pidx, f"{pi:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")


if __name__ == "__main__":
    main()

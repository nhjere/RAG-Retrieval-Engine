"""Make one speedup graph per parallel mode from benchmark/results/*.csv.

Usage: python3 benchmark/plot.py   (run from proj3/)
Writes benchmark/speedup-mapreduce.png and benchmark/speedup-steal.png,
and prints a speedup table for the report.
"""

import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = {"small": 0, "medium": 1, "large": 2}


def load():
    rows = []
    for path in glob.glob(os.path.join(HERE, "results", "*.csv")):
        with open(path) as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise SystemExit("no CSV files in benchmark/results/ (run benchmark/run.sh first)")
    return rows


def main():
    rows = load()
    datasets = sorted({r["dataset"] for r in rows}, key=lambda d: (ORDER.get(d, 9), d))
    seq = {r["dataset"]: float(r["seconds"]) for r in rows if r["mode"] == "seq"}

    titles = {"mapreduce": "Map-reduce speedup", "steal": "Work-stealing speedup"}
    for mode, title in titles.items():
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        top = 1
        for d in datasets:
            pts = sorted((int(r["threads"]), seq[d] / float(r["seconds"]))
                         for r in rows if r["dataset"] == d and r["mode"] == mode)
            if not pts:
                continue
            xs, ys = zip(*pts)
            top = max(top, max(xs))
            ax.plot(xs, ys, marker="o", label=d)
        ax.plot([1, top], [1, top], linestyle="--", color="gray", label="ideal")
        ax.set_xlabel("Threads")
        ax.set_ylabel("Speedup (sequential time / parallel time)")
        ax.set_title(f"{title} (IVF search, nprobe = 16)")
        ax.grid(alpha=0.3)
        ax.legend()
        out = os.path.join(HERE, f"speedup-{mode}.png")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}")

    # table for the report
    for d in datasets:
        print(f"\n{d}: sequential {seq[d]:.3f}s")
        print("| Threads | Map-reduce | Speedup | max/avg | Work stealing | Speedup | max/avg | Steals |")
        print("|---|---|---|---|---|---|---|---|")
        by = {(r["mode"], int(r["threads"])): r for r in rows if r["dataset"] == d}
        for t in sorted({k[1] for k in by if k[0] != "seq"}):
            mr, ws = by.get(("mapreduce", t)), by.get(("steal", t))
            cell = lambda r: (f"{float(r['seconds']):.3f}s", f"{seq[d] / float(r['seconds']):.2f}x",
                              r["max_avg"]) if r else ("", "", "")
            a, b = cell(mr), cell(ws)
            print(f"| {t} | {a[0]} | {a[1]} | {a[2]} | {b[0]} | {b[1]} | {b[2]} | {ws['steals'] if ws else ''} |")


if __name__ == "__main__":
    main()

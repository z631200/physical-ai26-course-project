"""P0-5: per-cup coverage heatmaps for Cup A, V3 Wide, V3 Eval and V5 Eval on one grid and colour scale.

Reads only stores/<name>/dataset.ttl (initial cup positions recorded by `store.py ingest`) and
my_specs/object_pose.ttl; uses the course package's lattice_index so cell counts match `store.py verify`.
Episodes outside a cup's spec area are not binned (as in verify) and are listed under each panel.
Also writes the ordered (blue cell, pink cell) pair counts for each dataset.
Run from the workspace root:
    physical-ai26-course-project/.venv/bin/python experiment_records/plot_coverage.py
With --p2 it draws only V5 Eval and the P2 formal V7.8-C2 ACT set (cup_v78_c2_act) in the same format and
writes figures/coverage_v5_v78.{png,svg,csv,json} instead, leaving coverage_datasets.* untouched.
"""
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from rdflib import RDF, Graph, Namespace

root = Path(__file__).resolve().parent.parent
repo = root / "physical-ai26-course-project"
import sys
sys.path.insert(0, str(repo / "packages/data_verification/src"))
from data_verification.grid import lattice_index  # noqa: E402

CP = Namespace("http://taica.course/cp/ontology#")
STORES = [("cup_a", "Cup A (official SM)"), ("cup_v3_wide", "V3 Wide"),
          ("cup_v3_eval", "V3 Eval"), ("cup_v5_eval", "V5 Eval")]
P2 = "--p2" in sys.argv[1:]
STEM = "coverage_datasets"
if P2:
    STORES = [("cup_v5_eval", "V5 Eval"), ("cup_v78_c2_act", "V7.8-C2 ACT (P2)")]
    STEM = "coverage_v5_v78"
CUPS = ("blue_cup", "pink_cup")
spec = (repo / "my_specs/object_pose.ttl").read_text()


def area(cup):
    blk = spec.split(f"spec:{cup}_area a cp:AreaConfiguration")[1].split(" .\n")[0]
    v = {k: Decimal(n) for k, n in re.findall(r"cp:(area[XY]M(?:in|ax)) ([\d.]+)", blk)}
    return v["areaXMin"], v["areaXMax"], v["areaYMin"], v["areaYMax"]


AREA = {c: area(c) for c in CUPS}
N, MIN_PER_CELL = 3, 2
assert "cp:numCellW 3 ; cp:numCellH 3" in spec and spec.count("cp:minEpisodesPerCell 2") == 2


def load(store):
    g = Graph().parse(repo / "stores" / store / "dataset.ttl")
    eps = {}
    for ep in g.subjects(RDF.type, CP.Episode):
        if g.value(ep, CP["index"]) is None or "/episode/" not in str(ep):
            continue
        idx = int(g.value(ep, CP["index"]))
        pos = {}
        for obj in g.objects(ep, CP.hasTaskObject):
            p = g.value(obj, CP.hasPosition)
            pos[str(g.value(obj, CP.name))] = (Decimal(str(g.value(p, CP.positionX))), Decimal(str(g.value(p, CP.positionY))))
        if set(pos) == set(CUPS):
            eps[idx] = pos
    return eps


def cell(cup, xy):
    x0, x1, y0, y1 = AREA[cup]
    i, j = lattice_index(xy[0], x0, x1, N), lattice_index(xy[1], y0, y1, N)
    return (i, j) if 0 <= i < N and 0 <= j < N else None


def excess_mm(cup, xy):
    x0, x1, y0, y1 = AREA[cup]
    parts = []
    for name, v, lo, hi in (("X", xy[0], x0, x1), ("Y", xy[1], y0, y1)):
        if v < lo:
            parts.append(f"{name} −{float(lo - v) * 1000:.2f} mm")
        elif v >= hi and lattice_index(v, lo, hi, N) >= N:
            parts.append(f"{name} +{float(v - hi) * 1000:.2f} mm")
    return ", ".join(parts)


results = {}
for store, label in STORES:
    eps = load(store)
    res = dict(label=label, n=len(eps), counts={}, outside={}, pairs=Counter())
    for cup in CUPS:
        cnt = [[0] * N for _ in range(N)]
        out = []
        for idx in sorted(eps):
            c = cell(cup, eps[idx][cup])
            if c is None:
                out.append((idx, excess_mm(cup, eps[idx][cup])))
            else:
                cnt[c[1]][c[0]] += 1
        res["counts"][cup], res["outside"][cup] = cnt, out
    for idx, pos in eps.items():
        b, p = cell("blue_cup", pos["blue_cup"]), cell("pink_cup", pos["pink_cup"])
        if b and p:
            res["pairs"][(b, p)] += 1
    results[store] = res

# ---------------- figure -------------------------------------------------------
vmax = max(max(max(r) for r in res["counts"][c]) for res in results.values() for c in CUPS)
ink, sub = "#17324a", "#486377"
bounds = [0, 1, 2, 4, 6, 9, max(vmax + 1, 10)]
cmap = ListedColormap(["#f2f4f5", "#f3d9c6", "#bfe0dc", "#7fc4bb", "#2f9a8e", "#0b5e57"])
norm = BoundaryNorm(bounds, cmap.N)
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "font.size": 9.5, "svg.fonttype": "none"})
NC = len(STORES)
fig, axes = plt.subplots(2, NC, figsize=(12.5 if NC == 4 else 7.2, 7.9))
if NC == 4:
    fig.subplots_adjust(left=.07, right=.925, top=.73, bottom=.11, wspace=.18, hspace=.72)
else:
    fig.subplots_adjust(left=.11, right=.87, top=.73, bottom=.11, wspace=.28, hspace=.72)
fig.text(.02, .945, "Initial cup-position coverage of the recorded datasets", size=17 if NC == 4 else 13.5, weight="bold")
fig.text(.02, .895, "Spec: 20 × 20 cm area per cup, 3 × 3 cells, ≥ 2 episodes per cell (my_specs/object_pose.ttl)."
         + (" " if NC == 4 else "\n") + "Same grid and colour scale in every panel; cells below 2 are outlined.",
         size=10.5 if NC == 4 else 9, color=sub)
for col, (store, _) in enumerate(STORES):
    res = results[store]
    for row, cup in enumerate(CUPS):
        ax = axes[row, col]
        cnt = res["counts"][cup]
        ax.imshow(cnt, origin="lower", cmap=cmap, norm=norm, extent=(0, N, 0, N))
        x0, x1, y0, y1 = (float(v) for v in AREA[cup])
        for j in range(N):
            for i in range(N):
                v = cnt[j][i]
                ax.text(i + .5, j + .5, str(v), ha="center", va="center", size=12, weight="bold",
                        color="white" if v >= 6 else ink)
                if v < MIN_PER_CELL:
                    ax.add_patch(plt.Rectangle((i + .04, j + .04), .92, .92, fill=False, ec="#b5523b", lw=1.6))
        ax.set_xticks(range(N + 1), [f"{x0 + k * (x1 - x0) / N:.3f}" for k in range(N + 1)], size=7.5)
        ax.set_yticks(range(N + 1), [f"{y0 + k * (y1 - y0) / N:.3f}" for k in range(N + 1)], size=7.5)
        ax.tick_params(length=0, pad=3)
        for s in ax.spines.values():
            s.set_color("#c4d0d6")
        covered = sum(v >= MIN_PER_CELL for r in cnt for v in r)
        name = "Blue cup" if cup == "blue_cup" else "Pink cup"
        title = f"{res['label']}" if row == 0 else ""
        if title:
            ax.text(0, 1.30, title, transform=ax.transAxes, size=12.5, weight="bold")
            ax.text(0, 1.19, f"{res['n']} episodes · pairs seen {len(res['pairs'])}/81", transform=ax.transAxes,
                    size=9, color=sub)
        ax.set_title(f"{name}: {covered}/9 cells covered", loc="left", size=10, weight="bold",
                     color=ink if covered == 9 else "#b5523b", pad=6)
        out = res["outside"][cup]
        note = f"outside area: {len(out)}" if out else "outside area: 0"
        ax.text(0, -.25 if row == 0 else -.36, note, transform=ax.transAxes, size=8.5, color="#b5523b" if out else sub)
        if col == 0:
            ax.set_ylabel("Y (m, env-local)")
        if row == 1:
            ax.set_xlabel("X (m, env-local)")
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cax = fig.add_axes([.952, .30, .013, .36] if NC == 4 else [.91, .30, .02, .36])
cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=[.5, 1.5, 3, 5, 7.5, (9 + bounds[-1]) / 2])
cb.ax.set_yticklabels(["0", "1", "2–3", "4–5", "6–8", "≥9"], size=8.5)
cb.outline.set_visible(False)
cax.set_title("Episodes\nper cell", size=9, color=sub, pad=6)
out_dir = root / "experiment_records/figures"
for ext in ("png", "svg"):
    fig.savefig(out_dir / f"{STEM}.{ext}", dpi=200)
plt.close(fig)

# ---------------- tables ---------------------------------------------------------
summary = {}
with open(out_dir / f"{STEM}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["store", "episodes", "cup", "cells_covered", "counts_row_y0_to_y2", "outside_area_episodes"])
    for store, res in results.items():
        summary[store] = dict(episodes=res["n"], pairs_seen=len(res["pairs"]),
                              pair_histogram=dict(sorted(Counter(res["pairs"].values()).items())),
                              both_in_area=sum(res["pairs"].values()))
        for cup in CUPS:
            cnt = res["counts"][cup]
            cov = sum(v >= MIN_PER_CELL for r in cnt for v in r)
            summary[store][cup] = dict(covered=cov, counts=cnt, outside=res["outside"][cup])
            w.writerow([store, res["n"], cup, f"{cov}/9", json.dumps(cnt),
                        "; ".join(f"ep{i} {e}" for i, e in res["outside"][cup])])
(out_dir / f"{STEM}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
for store, s in summary.items():
    print(store, s["episodes"], "blue", s["blue_cup"]["covered"], "pink", s["pink_cup"]["covered"],
          "pairs", s["pairs_seen"], s["pair_histogram"], "both_in", s["both_in_area"],
          "out", [(c, s[c]["outside"]) for c in CUPS if s[c]["outside"]])

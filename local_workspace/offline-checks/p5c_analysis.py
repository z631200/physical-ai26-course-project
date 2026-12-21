"""C5 acceptance and descriptive recovery metrics, aligned to p5c/NEXT.md."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5_check import WS, REPO, p3c, p15, read_run, match, paired, training
from p5w_analysis import approach, summarise, verify_images

OUT = WS / "experiment_records/p5/c5"
ROOT = REPO / "outputs/p5/c"
STORES = {"v5": "cup_v5_eval", "c1": "cup_p5c_recovery"}


def recovery(t, r):
    tr = t["tr"]
    a, d = r["A"], r["D"]
    end = min(tr.last, r["R"] - 1 if r["R"] else tr.last)
    hi = d - 1 if d else end
    # Do not combine missing D with the pre-D event counts.
    out = dict(
        observable=bool(a and d and a < d),
        forward=None,
        over20=None,
        peak=None,
        no_D_forward=None,
        returned=None,
        exited_again=None,
        possible_return=None,
        lat20=None,
        along20=None,
    )
    if not r["lift"]:
        return out
    uv = p15.along_lat(tr, r["lift"])

    def off(k):
        return tr.at(tr.d, k)

    if d:
        dx, dy = uv(off(d))
        out.update(lat20=abs(dy) > 20, along20=dx > 20)
    if not a or a > hi:
        return out

    def first3(test):
        return next(
            (k for k in range(a, hi - 1) if all(test(j) for j in range(k, k + 3))), None
        )

    event = first3(lambda k: not p15.aligned(off(k)) and uv(off(k))[0] > 0)
    if d:
        out.update(
            forward=event is not None,
            over20=first3(lambda k: uv(off(k))[0] > 20) is not None,
            peak=max(uv(off(k))[0] for k in range(a, hi + 1)),
        )
    else:
        out["no_D_forward"] = event is not None
    if event:
        back = next((k for k in range(event + 3, end + 1) if p15.aligned(off(k))), None)
        out.update(
            returned=back is not None,
            exited_again=any(not p15.aligned(off(k)) for k in range(back + 1, end + 1))
            if back
            else None,
        )
        if r["status"] == "failed" and not r["R"] and not back:
            out["possible_return"] = math.copysign(1, tr.at(tr.grip, end)) < 0 and abs(
                uv(off(end))[0]
            ) < abs(uv(off(end - 10))[0])
    return out


def analyse(name, store):
    folder = ROOT / name
    tracks, rows = read_run(ROOT, name, store, p3c.SEED)
    source = (
        REPO / "outputs/train" / store
        if name == "v5"
        else WS / "glows-results/p5c/physical-ai26-course-project/outputs/train" / store
    )
    for file, cwd in [
        ("evaluator_sha256.txt", WS),
        ("source_sha256.txt", source / "checkpoints/056170/pretrained_model"),
        ("sha256_after.txt", folder / "pretrained_model"),
    ]:
        subprocess.run(
            ["sha256sum", "--quiet", "-c", folder / file], cwd=cwd, check=True
        )
    report = json.loads((folder / "compare/compare.json").read_text())["comparisons"][0]
    assert (REPO / "outputs/rollout" / (report["rollout"] + ".jsonl")).read_bytes() == (
        folder / "official.jsonl"
    ).read_bytes()
    attempts = [x for x in p15.jl(folder / "diag.jsonl") if x["type"] == "attempt"]
    for t, r, b in zip(tracks, rows, attempts, strict=True):
        assert r["ep"] == b["attempt"] and (
            r["status"] == "succeeded" or r["steps"] == 1200
        )
        r.update(approach(b), **recovery(t, r))
    s = summarise(rows)
    s.update(frames=verify_images(folder / "shots", rows), official=report["rollout"])
    times = sorted(r["steps"] for r in rows if r["status"] == "succeeded")
    s["steps"] = (
        dict(
            median=median(times),
            p90=times[math.ceil(0.9 * len(times)) - 1],
            max=max(times),
            gt1000=sum(k > 1000 for k in times),
        )
        if times
        else None
    )
    for key in (
        "forward",
        "over20",
        "no_D_forward",
        "lat20",
        "along20",
        "possible_return",
    ):
        s[key] = [
            sum(r[key] is True for r in rows),
            sum(r[key] is not None for r in rows),
        ]
    s["lateral_overlap"] = sum(bool(r["lat20"] and r["along20"]) for r in rows)
    forward = [r for r in rows if r["forward"]]
    back = [r for r in forward if r["returned"]]
    s["recovery"] = dict(
        returned=len(back),
        reexit=sum(r["exited_again"] for r in back),
        successful=sum(r["status"] == "succeeded" for r in back),
        median_peak_mm=median(r["peak"] for r in forward) if forward else None,
    )
    s["possible_return_eps"] = [r["ep"] for r in rows if r["possible_return"]]
    return tracks, rows, s


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p3c.SEED, p3c.N = 20261223, 50
    assert training(STORES["v5"]) == training(STORES["c1"])
    a, x, v = analyse("v5", STORES["v5"])
    b, y, c = analyse("c1", STORES["c1"])
    ids = match(a, b)
    assert ids == list(range(50))
    assert (
        len({json.dumps([t["factors"], t["instruction"]], sort_keys=True) for t in a})
        == 50
    )
    rows = x + y
    result = dict(seed=p3c.SEED, v5=v, c1=c, success=paired(rows, "c1", "v5", ids))
    result["lift"] = paired(
        [dict(r, status="succeeded" if r["lift"] else "failed") for r in rows],
        "c1",
        "v5",
        ids,
    )
    both = [i for i in ids if x[i]["lift"] and y[i]["lift"]]
    result["both_lifted"] = paired(rows, "c1", "v5", both)
    delta = [
        y[i]["steps"] - x[i]["steps"]
        for i in ids
        if x[i]["status"] == y[i]["status"] == "succeeded"
    ]
    result["both_success_median_step_delta"] = median(delta) if delta else None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "episodes.csv"
        p15.write_rows(str(path), rows)
        for f, data in [
            ("episodes.csv", path.read_bytes()),
            (
                "summary.json",
                (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
            ),
        ]:
            if "--verify" in sys.argv:
                assert (OUT / f).read_bytes() == data
            else:
                with (OUT / f).open("xb") as stream:
                    stream.write(data)
    print("C5 PASS", result["success"])


if __name__ == "__main__":
    main()

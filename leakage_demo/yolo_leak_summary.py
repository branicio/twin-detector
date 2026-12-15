#!/usr/bin/env python3
import json, glob, statistics as st
ROOT = "runs/yolo-leak"
out = {}
for arm in ("leaky", "clean"):
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/{arm}-f*/result.json"))]
    v = [r["map50"] for r in rs]
    out[arm] = {"n": len(v), "per_fold": v, "mean": st.mean(v) if v else None, "sd": st.stdev(v) if len(v) > 1 else None,
                "precision": [r["precision"] for r in rs], "recall": [r["recall"] for r in rs], "map50_95": [r["map50_95"] for r in rs]}
    print(arm, "mAP50 per fold", ["%.3f" % x for x in v], "mean %.3f sd %.3f" % (out[arm]["mean"] or 0, out[arm]["sd"] or 0))
if out["leaky"]["mean"] and out["clean"]["mean"]:
    out["ratio"] = out["leaky"]["mean"] / out["clean"]["mean"]; print("inflation factor %.2f" % out["ratio"])
json.dump(out, open(f"{ROOT}/summary.json", "w"), indent=1)

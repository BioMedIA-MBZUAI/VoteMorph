"""Write results/<dataset>.csv (all methods, test set) from results/source/paper_data.json, the data behind the paper tables."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
data = json.loads((root / "source" / "paper_data.json").read_text())
for dataset, block in data.items():
    rows = [dict(block["ours"], name="VoteMorph", track="proposed")] + sorted(block["rows"], key=lambda r: -r["mean"][0])
    with open(root / f"{dataset}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        head = ["method", "type", "seeds", "test_pairs", "dsc_percent", "dsc_sd", "hd95_mm", "hd95_sd",
                "folded_voxels_percent", "sd_log_jacobian", "parameters"]
        if dataset == "AbdomenCTCT":
            head[4:4] = ["dsc4_percent", "dsc4_sd"]
        writer.writerow(head)
        for r in rows:
            m, s = r["mean"], r["std"]
            line = [r["name"], {"deep": "learning", "conv": "optimization"}.get(r.get("track"), r.get("track")),
                    len(r.get("seeds") or [42]), r.get("n"), f"{100 * m[0]:.2f}", f"{100 * s[0]:.2f}", f"{m[1]:.2f}", f"{s[1]:.2f}",
                    f"{m[3]:.4f}", f"{m[4]:.3f}", r.get("params") or ""]
            if dataset == "AbdomenCTCT":
                line[4:4] = [f"{100 * m[9]:.2f}", f"{100 * s[9]:.2f}" if len(s) > 9 and s[9] is not None else ""]
            writer.writerow(line)
    print(dataset, len(rows), "methods")

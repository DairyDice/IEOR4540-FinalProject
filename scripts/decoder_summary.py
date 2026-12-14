"""Equal-weight comparisons for the frozen single-seed panel."""
import math
from statistics import mean

from m2_seeds import arch, save_csv

METRICS = ("mae", "near_mae", "chamfer", "ms_1", "ms_128", "ms_8192")


def aggregate(rows, metric, group):
    values = {model: [r[model+"_"+metric] for r in rows] for model in ("pe", "m2", "decoder")}
    if metric in METRICS[:3]:
        values["archived"] = [r["archived_"+metric] for r in rows]
    result = dict(group=group, metric=metric, count=len(rows))
    for model, data in values.items():
        result[model] = mean(data)
        if model != "decoder":
            result["gain_pct_vs_"+model] = 100*(1-mean(values["decoder"])/mean(data))
            result["wins_vs_"+model] = sum(d < b for d, b in zip(values["decoder"], data))
    result["wins_vs_both"] = sum(d < min(p, m) for d, p, m in
                                 zip(values["decoder"], values["pe"], values["m2"]))
    return result


def summarize(report, new):
    original = arch.rows("reports/architecture/full/comparison.csv")
    measured = arch.rows(report/"models.csv")
    lookup = {(r["mesh"], r["model"]): r for r in measured}
    assert len(lookup) == len(measured) == 36
    assert len({r["mesh"] for r in original}) == len(original) == 12
    rows = []
    for ref in original:
        mesh = ref["mesh"]
        row = dict(mesh=mesh, name=ref["name"], stage=ref["stage"], seed=4540, k=32)
        assert ref["seed"] == "4540" and ref["k"] == "32"
        for model, key in [("pe", "pe"), ("m2", "M2"), ("decoder", "favor_decoder")]:
            for metric in METRICS:
                value = float(lookup[mesh, key][metric])
                assert math.isfinite(value) and value > 0
                row[model+"_"+metric] = value
        for metric in METRICS[:3]:
            row["archived_"+metric] = float(ref["pe_"+metric])
        for model in ("pe", "m2", "archived"):
            row["mae_gain_pct_vs_"+model] = 100*(1-row["decoder_mae"]/row[model+"_mae"])
        rows.append(row)
    groups = {"new8": [r for r in rows if r["mesh"] in new],
              "post_freeze10": [r for r in rows if r["stage"] != "screen"], "all12": rows}
    assert list(map(len, groups.values())) == [8, 10, 12]
    stats = [aggregate(panel, metric, group) for group, panel in groups.items()
             for metric in METRICS]
    save_csv(report/"comparison.csv", rows)
    save_csv(report/"summary.csv", stats)

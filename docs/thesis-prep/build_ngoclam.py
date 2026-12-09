"""Figures and tables (Vietnamese) of the Ngoc Lam experiments, from docs/thesis-prep/results (experiments.py).

    .venv\\Scripts\\python.exe docs\\thesis-prep\\build_ngoclam.py

Writes ngoclam/figures/*.pdf + *.png and ngoclam/tables/*.tex (booktabs tabular) + *.csv, and ngoclam/numbers.json
with every number the text may quote.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, OUT = HERE / "results", HERE / "ngoclam"
INK, INK2, MUTED, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#b5b4ae"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42})

PARTS = ["occupancy_map", "occupancy_time", "motion", "spacing", "crossings", "headways"]
PART = {"occupancy_map": "Mật độ theo vị trí", "occupancy_time": "Mật độ theo thời gian", "motion": "Chuyển động",
        "spacing": "Khoảng cách gần nhất", "crossings": "Lượt qua vạch", "headways": "Giãn cách qua vạch"}
SPLIT = {"train": "Huấn luyện", "val": "Chọn mô hình", "test": "Kiểm tra"}
FITS, CLONES = ["fit-s1", "fit-s2", "fit-s3"], ["clone-s1", "clone-s2", "clone-s3"]


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def vn(x, d=3):
    return "--" if x is None else f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return vn(100 * x, d)


def save(fig, name):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def table(name, header, rows, align=None):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    with open(OUT / "tables" / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])
    esc = lambda s: str(s).replace("%", r"\%") if "$" in str(s) else str(s).replace("%", r"\%").replace("_", r"\_")
    lines = [r"\begin{tabular}{" + (align or "l" + "r" * (len(header) - 1)) + "}", r"\toprule",
             " & ".join(esc(h) for h in header) + r" \\", r"\midrule",
             *(" & ".join(esc(c) for c in r) + r" \\" for r in rows), r"\bottomrule", r"\end{tabular}", ""]
    (OUT / "tables" / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def comma(axis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def main():
    score = {s: {**load(f"score-{s}.json")["configs"], **load(f"score-hand-{s}.json")["configs"]} for s in SPLIT}
    chosen, noise, data = load("chosen.json"), load("noise.json"), load("dataset.json")
    fit, clone = chosen["fit"], chosen["clone"]
    models = [("idm", "IDM", GREEN), ("hand", "Lựa chọn, chọn tay", "#d5d4ce"), ("choice-default", "Lựa chọn, điểm bắt đầu", "#8a8984"),
              (fit, "Lựa chọn, hiệu chỉnh", BLUE), (clone, "Mạng nơ-ron", ORANGE)]
    test = score["test"]
    numbers = {"chosen": chosen, "noise_floor_score": noise["score"]}

    # ---- results per model and split
    rows = []
    for key, label, _ in models:
        rows.append([label] + [vn(score[s][key][m]) for s in SPLIT for m in ("score", "objective")]
                    + [pct(test[key]["crash_share"]), pct(test[key]["waiting_share"])])
    table("results-main", ["Mô hình", "D (HL)", "J (HL)", "D (chọn)", "J (chọn)", "D (KT)", "J (KT)",
                           "Va chạm/rời đường (%)", "Không vào được (%)"], rows)
    table("results-parts-test", ["Thành phần"] + [m[1] for m in models],
          [[PART[p]] + [vn(test[k]["parts"].get(p)) for k, _, _ in models] for p in PARTS])
    numbers["models"] = {s: {k: {m: score[s][k][m] for m in ("score", "objective", "crash_share", "waiting_share",
                                                             "exited_share", "parts")} for k in score[s]} for s in SPLIT}

    # ---- per-clip pairs: difference with a bootstrap interval over clips
    def per_clip(key, what):
        out = {}
        for r in test[key]["rows"]:
            v = r["total"] + (0.5 * r["crash_share"] + r["waiting_share"] if what == "objective" else 0)
            out.setdefault(r["clip"], []).append(v)
        return np.array([np.mean(out[c]) for c in sorted(out)])
    rng, pairs, prow = np.random.default_rng(0), {}, []
    for a, b, la, lb in [(fit, "hand", "Hiệu chỉnh", "chọn tay"), (fit, "choice-default", "Hiệu chỉnh", "điểm bắt đầu"),
                         ("choice-default", "hand", "Điểm bắt đầu", "chọn tay"), (clone, "hand", "Mạng nơ-ron", "chọn tay"),
                         (clone, fit, "Mạng nơ-ron", "hiệu chỉnh"), ("hand", "idm", "Chọn tay", "IDM"),
                         (fit, "idm", "Hiệu chỉnh", "IDM")]:
        row = [f"{la} $-$ {lb}"]
        for what in ("score", "objective"):
            d = per_clip(a, what) - per_clip(b, what)
            boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            pairs[f"{a} - {b} {what}"] = {"mean": d.mean(), "ci95": [lo, hi], "better_clips": int((d < 0).sum()), "n": len(d)}
            row += [vn(d.mean()), f"[{vn(lo)}; {vn(hi)}]", f"{int((d < 0).sum())}/{len(d)}"]
        prow.append(row)
    numbers["paired_test"] = {k: {kk: (float(vv) if isinstance(vv, float) else [float(x) for x in vv] if isinstance(vv, list) else vv)
                                  for kk, vv in v.items()} for k, v in pairs.items()}
    table("paired-test", ["So sánh", "Hiệu D", "KTC 95% (D)", "Đoạn tốt hơn", "Hiệu J", "KTC 95% (J)", "Đoạn tốt hơn"], prow)

    # ---- stability over seeds, ablation
    rows = []
    for title, names in (("Hiệu chỉnh", FITS), ("Mạng nơ-ron", CLONES)):
        for n in names:
            rows.append([f"{title}, hạt giống {n[-1]}" + (" *" if n in (fit, clone) else "")]
                        + [vn(score["val"][n]["objective"]), vn(test[n]["score"]), vn(test[n]["objective"]), pct(test[n]["crash_share"])])
        numbers[f"spread {title}"] = {m: [float(np.mean([test[n][m] for n in names])), float(np.std([test[n][m] for n in names], ddof=1))]
                                      for m in ("score", "objective", "crash_share")}
    table("seeds", ["Lần chạy", "J (chọn)", "D (KT)", "J (KT)", "Va chạm/rời đường (%)"], rows)
    table("ablation-penalty", ["Hàm mục tiêu khi tìm", "D (KT)", "J (KT)", "Va chạm/rời đường (%)", "Không vào được (%)"],
          [[lab] + [vn(test[k]["score"]), vn(test[k]["objective"]), pct(test[k]["crash_share"]), pct(test[k]["waiting_share"])]
           for k, lab in (("fit-s1", "Có thành phần phạt"), ("fit-nopenalty", "Không có thành phần phạt"))])
    table("ablation-dagger", ["Chính sách (hạt giống 1)", "D (KT)", "J (KT)", "Va chạm/rời đường (%)"],
          [[lab] + [vn(test[k]["score"]), vn(test[k]["objective"]), pct(test[k]["crash_share"])]
           for k, lab in (("clone-s1-round0", "Nhân bản hành vi"), ("clone-s1", "Nhân bản hành vi + DAgger"))])

    # ---- parameters
    reports = {n: load(f"{n}.report.json") for n in FITS + ["fit-nopenalty"]}
    names = list(reports["fit-s1"]["parameters"])
    unit = {"v0": "m/s", "v0_seen": "--", "a": "m/s$^2$", "b": "m/s$^2$", "T": "s", "s0": "m", "clat": "m", "w_pos": "m$^{-2}$",
            "tau": "s", "w_risk": "--"}
    sym = {"v0": "$v_0$", "v0_seen": r"$k_v$", "a": "$a_{\\max}$", "b": "$b$", "T": "$T$", "s0": "$s_0$",
           "clat": r"$c_{\mathrm{lat}}$", "w_pos": r"$w_{\mathrm{pos}}$", "tau": r"$\tau$", "w_risk": r"$w_{\mathrm{risk}}$"}
    log_scale = {n: n != "tau" for n in names}
    rows = []
    for n in names:
        p = reports["fit-s1"]["parameters"][n]
        rows.append([sym[n], unit[n], f"[{vn(p['bounds'][0], 3).rstrip('0').rstrip(',')}; {vn(p['bounds'][1], 1)}]", vn(p["start"])]
                    + [vn(reports[f]["parameters"][n]["fitted"]) for f in FITS])
    table("parameters", ["Tham số", "Đơn vị", "Miền", "Ban đầu", "Hạt giống 1", "Hạt giống 2", "Hạt giống 3"], rows, "llcrrrr")

    def u(n, v):
        lo, hi = reports["fit-s1"]["parameters"][n]["bounds"]
        return np.log(v / lo) / np.log(hi / lo) if log_scale[n] else (v - lo) / (hi - lo)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    y = np.arange(len(names))[::-1]
    for yy, n in zip(y, names):
        vals = [u(n, reports[f]["parameters"][n]["fitted"]) for f in FITS]
        ax.plot([min(vals), max(vals)], [yy, yy], color=BLUE, lw=2, zorder=2, alpha=0.5)
        ax.scatter(vals, [yy] * 3, s=42, color=BLUE, edgecolor="white", linewidth=1, zorder=3,
                   label="Hiệu chỉnh (ba hạt giống)" if n == names[0] else None)
        ax.scatter([u(n, reports["fit-s1"]["parameters"][n]["start"])], [yy], s=85, marker="D", facecolor="white",
                   edgecolor=INK2, linewidth=1.2, zorder=2.5, label="Điểm bắt đầu" if n == names[0] else None)
    ax.set_yticks(y, [sym[n] for n in names])
    ax.set_xlim(-0.03, 1.03)
    comma(ax.xaxis)
    ax.set_xlabel("Vị trí trong miền tìm kiếm (0: cận dưới, 1: cận trên)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
    save(fig, "parameters")
    numbers["parameter_spread_unit"] = {n: float(np.ptp([u(n, reports[f]["parameters"][n]["fitted"]) for f in FITS])) for n in names}

    # ---- convergence
    best = np.array([[h["best"] for h in reports[f]["history"]] for f in FITS])
    med = np.array([[h["median"] for h in reports[f]["history"]] for f in FITS])
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    g = np.arange(best.shape[1])
    for arr, style, lab in ((med, "-", "Trung vị thế hệ"), (best, "--", "Tốt nhất thế hệ")):
        ax.fill_between(g, arr.min(0), arr.max(0), color=BLUE, alpha=0.13, lw=0)
        ax.plot(g, arr.mean(0), style, color=BLUE, lw=2, label=lab)
    start = reports["fit-s1"]["before"]["fit"]["objective"]
    ax.axhline(start, color=INK2, lw=1, ls=":")
    ax.text(g[-1], start, "Điểm bắt đầu", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.set_xlabel("Thế hệ")
    ax.set_ylabel(r"Hàm mục tiêu $J$")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    comma(ax.yaxis)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    save(fig, "convergence")

    # ---- score and failures by model (test)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, f, xl, d in ((axes[0], lambda c: c["score"], r"Độ sai khác $D$", 3),
                         (axes[1], lambda c: 100 * c["crash_share"], "Va chạm hoặc rời lòng đường (%)", 1)):
        for yy, (k, _, col) in zip(y, models):
            v = f(test[k])
            ax.barh(yy, v, height=0.55, color=col, zorder=2)
            clips = {}
            for r in test[k]["rows"]:
                clips.setdefault(r["clip"], []).append(r["total"] if ax is axes[0] else 100 * r["crash_share"])
            pts = [np.mean(c) for c in clips.values()]
            ax.scatter(pts, np.full(len(pts), yy), s=9, color=INK, alpha=0.45, zorder=3, linewidth=0)
            ax.text(max(v, max(pts)) + 0.025 * ax.get_xlim()[1], yy, vn(v, d), va="center", color=INK, fontsize=9)
        ax.set_xlabel(xl)
        ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        ax.spines["left"].set_visible(False)
        comma(ax.xaxis)
    axes[0].axvline(noise["score"], color=INK2, lw=1, ls=":", zorder=4)
    axes[0].text(noise["score"], len(models) - 0.5, "giữa các hạt giống", ha="center", va="bottom", color=INK2, fontsize=8)
    axes[0].set_yticks(y, [m[1] for m in models])
    fig.tight_layout()
    save(fig, "score-by-model")

    # ---- parts
    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    base, h = np.arange(len(PARTS))[::-1], 0.165
    for i, (k, lab, col) in enumerate(models):
        yy = base + ((len(models) - 1) / 2 - i) * h
        vals = [test[k]["parts"].get(p, 0) for p in PARTS]
        ax.barh(yy, vals, height=h * 0.88, color=col, label=lab, zorder=2)
        for a, v in zip(yy, vals):
            ax.text(v + 0.004, a, vn(v, 2), va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(base, [PART[p] for p in PARTS])
    ax.set_xlabel("Độ sai khác của thành phần (0: giống nhau, 1: khác hoàn toàn)")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    comma(ax.xaxis)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3, columnspacing=1)
    save(fig, "score-parts")

    # ---- DAgger rounds (val clips)
    dist, fail = [], []
    for n in CLONES:
        text = (RES / f"{n}.log.txt").read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"clone r(\d+)\s+all\s+distance ([\d.]+) m, failures ([\d.]+)%", text)
        dist.append([float(x[1]) for x in m])
        fail.append([float(x[2]) for x in m])
    dist, fail = np.array(dist), np.array(fail)
    numbers["dagger"] = {"distance_m": dist.tolist(), "failure_percent": fail.tolist()}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, arr, lab in ((axes[0], dist, "Sai số vị trí trung bình (m)"), (axes[1], fail, "Tỉ lệ thất bại (%)")):
        g = np.arange(arr.shape[1])
        ax.fill_between(g, arr.min(0), arr.max(0), color=ORANGE, alpha=0.18, lw=0)
        ax.plot(g, arr.mean(0), "-o", color=ORANGE, lw=2, ms=5)
        ax.set_xlabel("Vòng DAgger (0: nhân bản hành vi)")
        ax.set_ylabel(lab)
        ax.set_ylim(0)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        comma(ax.yaxis)
    fig.tight_layout()
    save(fig, "dagger")

    # ---- tracking noise, dataset
    bins = sorted({int(b) for r in data for b in r["noise_by_distance"]})
    vals = [[r["noise_by_distance"][str(b)] for r in data if str(b) in r["noise_by_distance"]] for b in bins]
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    x = [b + 5 for b in bins]
    ax.fill_between(x, [min(v) for v in vals], [max(v) for v in vals], color=BLUE, alpha=0.15, lw=0, label="Khoảng giữa các đoạn")
    ax.plot(x, [np.mean(v) for v in vals], "-o", color=BLUE, lw=2, ms=5, label="Trung bình")
    ax.set_xlabel("Khoảng cách tới camera (m)")
    ax.set_ylabel("Nhiễu vị trí (m)")
    ax.set_ylim(0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    comma(ax.yaxis)
    ax.legend(loc="upper left")
    save(fig, "tracking-noise")
    rows = []
    for s, lab in SPLIT.items():
        d = [r for r in data if r["split"] == s]
        tot = sum(r["stitched_tracks"] for r in d)
        kind = lambda *ks: sum(r["kinds"].get(k, 0) for r in d for k in ks)
        rows.append([lab, len(d), vn(sum(r["duration_s"] for r in d) / 60, 1), tot, kind("motorcycle", "bicycle"), kind("car", "van"),
                     kind("bus", "truck"), vn(np.mean([r["median_track_s"] for r in d]), 1), vn(np.mean([r["noise_sd_m"] for r in d]), 2),
                     pct(sum(r["off_layout_share"] * r["stitched_tracks"] for r in d) / tot, 0)])
    table("dataset", ["Tập", "Số đoạn", "Phút", "Quỹ đạo", "Xe hai bánh", "Ô tô con, van", "Buýt, tải", "Độ dài trung vị (s)",
                      "Nhiễu (m)", "Ngoài làn vẽ (%)"], rows)

    # ---- cost
    rows = [[f"Hiệu chỉnh CMA-ES, hạt giống {n[-1]}", vn(reports[n]["wall_s"] / 60, 1)] for n in FITS]
    rows += [[f"Nhân bản hành vi + DAgger, hạt giống {n[-1]}", vn(load(f"{n}.json")["wall_s"] / 60, 1)] for n in CLONES]
    table("compute-cost", ["Lần chạy", "Thời gian (phút)"], rows)
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written to", OUT)


if __name__ == "__main__":
    main()

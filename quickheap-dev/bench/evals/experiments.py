#!/usr/bin/env python3
"""Usage: python gen.py experiment.json   (a single object or a list of objects)

Input files (in data/experiments/), for experiment "name":
  name_avx.csv    runtime per backend (x86); may contain extra perf-stat columns
                  (cycles, cache_misses, ...) that exist only for x86
  name_neon.csv   runtime per backend (ARM)
  name_stats.csv  optional; backend-independent stats (one file, not per backend).
                  Joined onto every backend row via the key columns WITHOUT
                  simd_backend. Its columns must not collide with runtime columns.
At least one of the avx/neon files must exist. Metrics missing for a backend
(NaN) are skipped in plots and shown as "--" in tables.

Mode is selected per experiment:
  - "mode": "scaling" | "instance"  (explicit), otherwise
  - "baseline" in config -> instance mode (per-instance speedup, grouped bars)
  - else -> scaling mode (n on x-axis, line plots)

Optional "plot_backends": ["Avx512", "Neon", ...] selects the backends to plot
(default: all backends found in the data).

Scaling table options:
  table_workload: string, list of strings, or "all"/omitted (= all workloads)
  table_backend:  string or list (default: all backends)

Figures are a fixed width (FIG_W, fits the text width of an A4 page).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "experiments"
OUT_DIR = DATA_DIR / "plots"
KEY_COLS = ["elem_type", "simd_backend", "n", "workload", "heap"]
INST_KEY_COLS = ["simd_backend", "instance", "workload", "heap"]
LINESTYLES = {"Avx512": "-", "Avx2": "--", "Neon": ":"}
WORKLOAD_NAMES = {"MonotoneConstantSize": "MCS", "RandomConstantSizeManyEqual": "RME"}

FIG_W = 6.3      # inches, ~ A4 text width
FIG_H = 3.4      # inches, height of one row of subplots

MACHINES = {"avx": "hellman", "neon": "iverson"}   # default machine per file suffix

def _machine_dir(cfg, suffix):
    return DATA_DIR / cfg.get("machines", {}).get(suffix, MACHINES[suffix])

def wl_name(cfg, wl):
    """Per-experiment 'workload_mappings' override the global WORKLOAD_NAMES."""
    return cfg.get("workload_mappings", {}).get(wl, WORKLOAD_NAMES.get(wl, wl))

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})

TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
           "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}"}


def tex(s):
    return "".join(TEX_ESC.get(c, c) for c in str(s))


def as_list(x):
    return [x] if isinstance(x, str) else list(x)


def get_mode(cfg):
    if "mode" in cfg:
        return cfg["mode"]
    return "instance" if "baseline" in cfg else "scaling"


def select_backends(df, cfg, metric=None):
    """Backends to plot: cfg['plot_backends'] (in the given order) or all in the data.
    If metric is given, only backends with at least one non-NaN value are kept."""
    src = df if metric is None or metric not in df.columns else df[df[metric].notna()]
    present = set(src["simd_backend"])
    available = [b for b in LINESTYLES if b in present] + sorted(present - set(LINESTYLES))
    wanted = cfg.get("plot_backends")
    if not wanted:
        return available

    missing = [b for b in wanted if b not in set(df["simd_backend"])]
    if missing:
        print(f"[warn] plot_backends not in data: {missing} "
                f"(available: {available})", file=sys.stderr)
    return [b for b in wanted if b in available]


def _save(fig, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ loading
def load(cfg):
    name = cfg["name"]
    mode = get_mode(cfg)
    keys = INST_KEY_COLS if mode == "instance" else KEY_COLS

    frames = []
    for suffix in ("neon", "avx"):
        path = _machine_dir(cfg, suffix) / f"{name}_{suffix}.csv"
        if path.exists():
            frames.append(pd.read_csv(path, quotechar='"'))
    if not frames:
        raise FileNotFoundError(
            f"No data found: {_machine_dir(cfg, 'neon') / (name + '_neon.csv')} or "
            f"{_machine_dir(cfg, 'avx') / (name + '_avx.csv')}")
    df = pd.concat(frames, ignore_index=True)

    stats_path = DATA_DIR / f"{name}_stats.csv"
    stats = pd.read_csv(stats_path, quotechar='"') if stats_path.exists() else None

    if mode == "instance":
        for d in (df, stats):
            if d is not None and "workload" not in d.columns:  # e.g. decrease_key
                d["workload"] = cfg.get("default_workload", name)

    dup = df.duplicated(subset=keys)
    if dup.any():
        raise ValueError(f"Duplicate rows:\n{df[dup][keys]}")

    if stats is not None and not cfg.get("stats_table"):
        skeys = [k for k in keys if k != "simd_backend"]
        if "simd_backend" in stats.columns:
            raise ValueError(f"{stats_path.name} must not contain 'simd_backend' "
                             "(stats are backend-independent)")
        dup = stats.duplicated(subset=skeys)
        if dup.any():
            raise ValueError(f"Duplicate rows in {stats_path.name}:\n{stats[dup][skeys]}")
        new_cols = [c for c in stats.columns if c not in skeys]
        clash = [c for c in new_cols if c in df.columns]
        if clash:
            raise ValueError(f"Stats columns collide with runtime columns: {clash}")
        df = df.merge(stats, on=skeys, how="left", validate="many_to_one")
        for c in new_cols:
            if df[c].isna().all():
                print(f"[warn] stats column '{c}' matched no runtime rows", file=sys.stderr)
    return df


# ------------------------------------------------------------------ scaling mode
def make_plots(df, cfg):
    hm = cfg.get("heap_mappings", {})
    hc = cfg.get("heap_colors", {})
    mm = cfg.get("metric_mappings", {})
    cache_sizes = cfg.get("cache_sizes")
    types = cfg["plot_types"]
    heaps = list(dict.fromkeys(df["heap"]))
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {h: hc.get(h, default_colors[i % len(default_colors)]) for i, h in enumerate(heaps)}

    for metric in cfg["plot_by"]:
        if metric not in df.columns:
            print(f"[warn] metric '{metric}' not in data columns {list(df.columns)}",
                  file=sys.stderr)
            continue
        backends = select_backends(df, cfg, metric)
        if not backends:
            print(f"[warn] no backend has data for '{metric}'", file=sys.stderr)
            continue
        for workload in sorted(df["workload"].unique()):
            base = df[(df["workload"] == workload) & df["elem_type"].isin(types) &
                      df["simd_backend"].isin(backends) & df[metric].notna()]
            if base.empty:
                continue
            bes = [b for b in backends if b in set(base["simd_backend"])]
            fig, axes = plt.subplots(1, len(types), figsize=(FIG_W, FIG_H),
                                     sharey=True, squeeze=False)
            ymax = base[metric].max()
            for ax, t in zip(axes[0], types):
                sub = base[base["elem_type"] == t]
                for (heap, be), g in sub.groupby(["heap", "simd_backend"]):
                    g = g.sort_values("n")
                    ax.plot(g["n"], g[metric], color=colors[heap],
                            linestyle=LINESTYLES.get(be, "-"))
                for c in cache_sizes or []:
                    ax.axvline(c, color="lightgrey", linestyle="--", linewidth=0.8, zorder=0)
                ax.set_xscale("log", base=2)
                if len(sub):
                    ax.set_xlim(sub["n"].min() / 1.1, sub["n"].max() * 1.1)
                ax.set_ylim(0, ymax * 1.05)
                ax.set_title(t)
                ax.set_xlabel("n")
                ax.grid(alpha=0.3)
            axes[0][0].set_ylabel(mm.get(metric, metric))

            handles = [Line2D([], [], color=colors[h], label=hm.get(h, h)) for h in heaps]
            if len(bes) > 1:
                handles += [Line2D([], [], color="k", linestyle=LINESTYLES.get(b, "-"), label=b)
                            for b in bes]
            fig.suptitle(workload)
            fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4),
                       frameon=False)
            nrows_leg = -(-len(handles) // 4)
            fig.tight_layout(rect=(0, 0.07 + 0.045 * nrows_leg, 1, 0.94))
            _save(fig, f"{cfg['name']}_{metric}_{workload}")

def make_table(df, cfg):
    hm = cfg.get("heap_mappings", {})
    mm = cfg.get("metric_mappings", {})
    cols = cfg["table_cols"]
    speedup = cfg.get("show_speedup", False)
    sp_metric = cfg.get("speedup_metric", "nano_seconds")
    sp_j = cols.index(sp_metric) if sp_metric in cols else None
    show_sp = speedup and sp_j is not None

    tw = cfg.get("table_workload")
    workloads = sorted(df["workload"].unique()) if tw in (None, "all") else as_list(tw)
    tb = cfg.get("table_backend")
    backends = as_list(tb) if tb else select_backends(df, cfg)
    heaps = list(dict.fromkeys(df["heap"]))
    multi_wl = len(workloads) > 1

    header = (["Workload"] if multi_wl else []) + ["Backend", "Heap"] + \
             [tex(mm.get(c, c)) for c in cols] + (["Speedup"] if show_sp else [])
    n_lead = 3 if multi_wl else 2

    def fmt(v, bold=False):
        if v is None:
            return "--"
        s = f"{v:.2f}"
        return rf"\textbf{{{s}}}" if bold else s

    lines = [r"\begin{table}[ht]", r"\centering",
             r"\begin{tabular}{" + "l" * n_lead + "r" * (len(header) - n_lead) + "}", r"\hline",
             " & ".join(header) + r" \\", r"\hline"]

    for wl in workloads:
        wl_first = True
        for be in backends:
            sub = df[(df["n"] == cfg["table_n"]) & (df["elem_type"] == cfg["table_type"]) &
                     (df["workload"] == wl) & (df["simd_backend"] == be)]
            if sub.empty:
                print(f"[warn] table: no data for workload={wl}, backend={be}", file=sys.stderr)
                continue
            values = {}
            for h in heaps:
                row = sub[sub["heap"] == h]
                vals = []
                for c in cols:
                    v = float(row.iloc[0][c]) if len(row) and c in row.columns else np.nan
                    vals.append(None if np.isnan(v) else v)
                values[h] = vals

            best = []
            for j in range(len(cols)):
                present = [values[h][j] for h in heaps if values[h][j] is not None]
                best.append(min(present) if present else None)
            ref = None
            if sp_j is not None:
                ref = next((values[h][sp_j] for h in heaps if values[h][sp_j] is not None), None)

            for i, h in enumerate(heaps):
                cells = [fmt(v, j == sp_j and v is not None and v == best[j])
                         for j, v in enumerate(values[h])]
                if show_sp:
                    v = values[h][sp_j]
                    cells.append("--" if v is None or ref is None else rf"{ref / v:.2f}$\times$")
                lead = []
                if multi_wl:
                    lead.append(tex(wl_name(cfg, wl)) if wl_first and i == 0 else "")
                lead.append(tex(be) if i == 0 else "")
                lead.append(tex(hm.get(h, h)))
                lines.append(" & ".join(lead + cells) + r" \\")
            wl_first = False
            lines.append(r"\hline")

    caption = f"type: {cfg['table_type']}, $n = {cfg['table_n']}$"
    if not multi_wl:
        caption += f", workload: {tex(wl_name(cfg, workloads[0]))}"
    lines += [r"\end{tabular}",
              rf"\caption{{{caption}}}", rf"\label{{tab:{cfg['name']}}}",
              r"\end{table}"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{cfg['name']}_table.tex").write_text("\n".join(lines) + "\n")


def make_stats_table(df, cfg):
    sc = cfg.get("stats_table")
    if not sc:
        return
    cols = sc["cols"]
    path = DATA_DIR / f"{cfg['name']}_stats.csv"
    if not path.exists():
        print(f"[warn] stats table: {path} not found", file=sys.stderr)
        return
    st = pd.read_csv(path, quotechar='"')

    n = sc.get("n", cfg.get("table_n"))
    typ = sc.get("type", cfg.get("table_type"))
    if "n" in st.columns and n is not None:
        st = st[st["n"] == n]
    if "elem_type" in st.columns and typ is not None:
        st = st[st["elem_type"] == typ]
    if "workload" not in st.columns:
        st = st.assign(workload=cfg.get("default_workload", cfg["name"]))

    tw = sc.get("workload", cfg.get("table_workload"))
    workloads = sorted(st["workload"].unique()) if tw in (None, "all") else as_list(tw)
    heaps = sc.get("heaps") or list(dict.fromkeys(st["heap"]))
    cols = [c for c in cols if c in st.columns]
    hm, mm = cfg.get("heap_mappings", {}), cfg.get("metric_mappings", {})
    multi_wl = len(workloads) > 1
    n_lead = 2 if multi_wl else 1

    header = (["Workload"] if multi_wl else []) + ["Heap"] + [tex(mm.get(c, c)) for c in cols]
    lines = [r"\begin{table}[ht]", r"\centering",
             r"\begin{tabular}{" + "l" * n_lead + "r" * len(cols) + "}", r"\hline",
             " & ".join(header) + r" \\", r"\hline"]
    for wl in workloads:
        sub = st[st["workload"] == wl]
        if sub.empty:
            print(f"[warn] stats table: no data for workload={wl}", file=sys.stderr)
            continue
        for i, h in enumerate(heaps):
            row = sub[sub["heap"] == h]
            cells = ["--" if row.empty or pd.isna(row.iloc[0][c]) else _fmt_val(row.iloc[0][c])
                     for c in cols]
            lead = ([tex(wl_name(cfg, wl)) if i == 0 else ""] if multi_wl else []) + \
                   [tex(hm.get(h, h))]
            lines.append(" & ".join(lead + cells) + r" \\")
        lines.append(r"\hline")

    parts = []
    if typ is not None:
        parts.append(f"type: {typ}")
    if n is not None:
        parts.append(f"$n = {n}$")
    if not multi_wl and workloads:
        parts.append(f"workload: {tex(wl_name(cfg, workloads[0]))}")
    lines += [r"\end{tabular}", rf"\caption{{{', '.join(parts)}}}",
              rf"\label{{tab:{cfg['name']}_stats}}", r"\end{table}"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{cfg['name']}_stats_table.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------- instance mode
def _geomean(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v) and v > 0])
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def _pivot(df, workload, backend, metric, instances):
    sub = df[(df["workload"] == workload) & (df["simd_backend"] == backend)]
    return sub.pivot(index="instance", columns="heap", values=metric).reindex(instances)


def _inst_setup(df, cfg):
    metric = cfg.get("metric", "nano_seconds")
    if metric not in df.columns:
        raise KeyError(f"Metric '{metric}' not in data columns {list(df.columns)}")
    base = cfg["baseline"]
    instances = cfg.get("instance_order") or list(dict.fromkeys(df["instance"]))
    heaps = cfg.get("heap_order") or list(dict.fromkeys(df["heap"]))
    backends = select_backends(df, cfg, metric)
    workloads = cfg.get("workloads") or sorted(df["workload"].unique())
    return metric, base, instances, heaps, backends, workloads


def make_instance_plots(df, cfg):
    hm = cfg.get("heap_mappings", {})
    hc = cfg.get("heap_colors", {})
    im = cfg.get("instance_mappings", {})
    metric, base, instances, heaps, backends, workloads = _inst_setup(df, cfg)
    if not backends:
        print(f"[warn] no backend has data for '{metric}'", file=sys.stderr)
        return
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {h: hc.get(h, default_colors[i % len(default_colors)]) for i, h in enumerate(heaps)}
    bars = [h for h in heaps if h != base]
    log_y = cfg.get("log_y", True)
    with_gm = cfg.get("geomean", True)
    ylabel = cfg.get("ylabel", f"Speedup vs. {hm.get(base, base)} (higher = better)")

    for workload in workloads:
        fig, axes = plt.subplots(1, len(backends), figsize=(FIG_W, FIG_H + 0.4),
                                 sharey=True, squeeze=False)
        for ax, be in zip(axes[0], backends):
            piv = _pivot(df, workload, be, metric, instances)
            if base not in piv.columns:
                print(f"[warn] baseline '{base}' missing for {workload}/{be}", file=sys.stderr)
                continue
            sp = piv[base].values[:, None] / piv.reindex(columns=bars).values  # inst x heaps
            labels = [im.get(i, i) for i in instances]
            if with_gm:
                gm = np.array([_geomean(sp[:, j]) for j in range(len(bars))])
                sp = np.vstack([sp, gm])
                labels.append("geomean")
            x = np.arange(len(labels))
            w = 0.8 / max(len(bars), 1)
            for j, h in enumerate(bars):
                off = (j - (len(bars) - 1) / 2) * w
                v = sp[:, j]
                ok = np.isfinite(v)
                ax.bar(x[ok] + off, v[ok] - 1, width=w, bottom=1, color=colors[h])
            ax.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
            if with_gm:
                ax.axvline(len(labels) - 1.5, color="gray", linewidth=0.6)
            if log_y:
                ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_title(be)
            ax.grid(axis="y", alpha=0.3)
        axes[0][0].set_ylabel(ylabel)
        handles = [Line2D([], [], color=colors[h], linewidth=6, label=hm.get(h, h)) for h in bars]
        handles.append(Line2D([], [], color="k", linestyle="--",
                              label=f"{hm.get(base, base)} (baseline)"))
        fig.suptitle(workload)
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4),
                   frameon=False)
        nrows_leg = -(-len(handles) // 4)
        fig.tight_layout(rect=(0, 0.06 + 0.045 * nrows_leg, 1, 0.94))
        _save(fig, f"{cfg['name']}_{metric}_{workload}")


def _fmt_val(v):
    """Print the value as it is in the CSV (no scaling/rounding)."""
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(v)


def make_instance_tables(df, cfg):
    hm = cfg.get("heap_mappings", {})
    mm = cfg.get("metric_mappings", {})
    im = cfg.get("instance_mappings", {})
    metric, base, instances, heaps, backends, workloads = _inst_setup(df, cfg)
    be = cfg.get("table_backend") or (backends[0] if backends else None)
    if be is None:
        return
    unit = tex("ns" if metric == "nano_seconds" else mm.get(metric, metric))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for workload in workloads:
        piv = _pivot(df, workload, be, metric, instances)
        cols = [h for h in heaps if h in piv.columns]
        if base not in cols:
            print(f"[warn] baseline '{base}' missing for {workload}/{be}", file=sys.stderr)
            continue
        sp = {h: piv[base] / piv[h] for h in cols}
        lines = [r"\begin{table}[ht]", r"\centering",
                 r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\hline",
                 "Instance & " + " & ".join(tex(hm.get(h, h)) for h in cols) + r" \\", r"\hline"]
        for inst in instances:
            row = piv.loc[inst, cols]
            present = row.dropna()
            best = present.min() if len(present) else None
            cells = []
            for h in cols:
                v = row[h]
                if pd.isna(v):
                    cells.append("--")
                    continue
                s = _fmt_val(v)
                cells.append(rf"\textbf{{{s}}}" if v == best else s)
            lines.append(tex(im.get(inst, inst)) + " & " + " & ".join(cells) + r" \\")
        gm = {h: _geomean(sp[h].values) for h in cols}
        gm_best = max((v for v in gm.values() if np.isfinite(v)), default=None)
        cells = []
        for h in cols:
            v = gm[h]
            if not np.isfinite(v):
                cells.append("--")
                continue
            s = f"{v:.2f}$\\times$"
            cells.append(rf"\textbf{{{s}}}" if v == gm_best else s)
        lines += [r"\hline", "Geomean speedup & " + " & ".join(cells) + r" \\", r"\hline",
                  r"\end{tabular}",
                  rf"\caption{{workload: {tex(workload)}, backend: {tex(be)}, "
                  rf"{tex(mm.get(metric, metric)) if metric != 'nano_seconds' else 'runtime'} "
                  rf"in {unit}; speedup relative to {tex(hm.get(base, base))}}}",
                  rf"\label{{tab:{cfg['name']}_{workload}}}",
                  r"\end{table}"]
        (OUT_DIR / f"{cfg['name']}_{workload}_table.tex").write_text("\n".join(lines) + "\n")


def main():
    cfgs = json.loads(Path(sys.argv[1]).read_text())
    if isinstance(cfgs, dict):
        cfgs = [cfgs]
    for cfg in cfgs:
        df = load(cfg)
        if get_mode(cfg) == "instance":
            make_instance_plots(df, cfg)
            make_instance_tables(df, cfg)
        else:
            make_plots(df, cfg)
            make_table(df, cfg)
            make_stats_table(df, cfg)


if __name__ == "__main__":
    main()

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

Optional "plot_workloads" groups workloads into figures (plots only), e.g.
  [["MonotoneConstantSize"], ["RandomConstantSize", "ManyEqualElements"]]
gives one figure for the first workload and one with two subfigures for the
other two. A plain string is the same as a group of one. Only listed workloads
are plotted. Default: one figure per workload.

Figure titles: subplots are only titled by what differs between them (workload,
type, backend). Each plot gets a <stem>_figure.tex with a caption naming
metric, type(s), workload(s) and backend(s).

Scaling table options:
  table_workload: string, list of strings, or "all"/omitted (= all workloads)
  table_backend:  string or list (default: all backends)

Figures are a fixed width (FIG_W, fits the text width of an A4 page).

Instance table options (instance mode):
  table_instances: list of instances (default: all, in instance_order)
  table_cols:      list of CSV columns, e.g. ["nano_seconds", "cache_misses_l2", "ipc"]
                   (default: [metric])
  table_backend:   string or list (default: all backends; a Backend column
                   appears if more than one)
  metric_mappings: column -> header label (as in scaling mode)
  show_speedup / speedup_metric: optional Speedup column relative to baseline
  higher_is_better: columns where the largest value is bold (default ["ipc"])

"""
import json
import sys
from pathlib import Path

from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "experiments"
OUT_DIR = DATA_DIR / "plots"
KEY_COLS = ["elem_type", "simd_backend", "n", "workload", "heap"]
INST_KEY_COLS = ["simd_backend", "instance", "workload", "heap"]
LINESTYLES = {"Avx512": "-", "Avx2": "--", "Neon": "-."}
WORKLOAD_NAMES = {"MonotoneConstantSize": "MCS", "RandomConstantSizeManyEqual": "RME"}

EXTRA_STYLES = ["-.", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]

FIG_W = 6.3      # inches, ~ A4 text width
FIG_H = 3.4      # inches, height of one row of subplots

MACHINES = {"avx": "hellman", "neon": "iverson"}   # default machine per file suffix

def linestyles(backends):
    extra = iter(EXTRA_STYLES)
    return {b: LINESTYLES[b] if b in LINESTYLES else next(extra, "-") for b in backends}

def _machine_dirs(cfg, suffix):
    """Machine dir name(s) for a file suffix; config value may be a string or a list."""
    return as_list(cfg.get("machines", {}).get(suffix, MACHINES[suffix]))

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


# ------------------------------------------------------------------ figure helpers
def workload_groups(cfg, default):
    """cfg['plot_workloads'] as a list of groups; default: one group per workload."""
    groups = cfg.get("plot_workloads") or list(default)
    return [as_list(g) for g in as_list(groups)]


def available_in_group(group, present):
    missing = [w for w in group if w not in present]
    if missing:
        print(f"[warn] plot_workloads: no data for {missing}", file=sys.stderr)
    return [w for w in group if w in present]


def layout_fig(fig, handles, height):
    """Legend at the bottom; its space is fixed in inches, independent of fig height."""
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4),
               frameon=False)
    nrows_leg = -(-len(handles) // 4)
    fig.tight_layout(rect=(0, (0.24 + 0.16 * nrows_leg) / height, 1, 1))


def write_figure_tex(cfg, stem, metric, workloads, backends, types=()):
    label = cfg.get("metric_mappings", {}).get(metric, metric)
    parts = []
    for name, values in (("type", types),
                         ("workload", [wl_name(cfg, w) for w in workloads]),
                         ("backend", backends)):
        if values:
            plural = "s" if len(values) > 1 else ""
            parts.append(f"{name}{plural}: {', '.join(tex(v) for v in values)}")
    lines = [r"\begin{figure}[ht]", r"\centering",
             rf"\includegraphics[width=\linewidth]{{{stem}.pdf}}",
             rf"\caption{{{tex(label)}; {'; '.join(parts)}}}",
             rf"\label{{fig:{stem}}}", r"\end{figure}"]
    (OUT_DIR / f"{stem}_figure.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ loading
def load(cfg):
    name = cfg["name"]
    mode = get_mode(cfg)
    keys = INST_KEY_COLS if mode == "instance" else KEY_COLS

    frames, tried = [], []
    for suffix in ("neon", "avx"):
        for m in _machine_dirs(cfg, suffix):
            path = DATA_DIR / m / f"{name}_{suffix}.csv"
            tried.append(str(path))
            if path.exists():
                d = pd.read_csv(path, quotechar='"')
                d["machine"] = m
                frames.append(d)
    if not frames:
        raise FileNotFoundError("No data found, tried:\n" + "\n".join(tried))
    df = pd.concat(frames, ignore_index=True)

    # Same backend on several machines -> "Neon (iverson)", "Neon (macbook)"
    n_mach = df.groupby("simd_backend")["machine"].nunique()
    clash = n_mach[n_mach > 1].index
    mask = df["simd_backend"].isin(clash)
    df.loc[mask, "simd_backend"] = df.loc[mask, "simd_backend"] + " (" + df.loc[mask, "machine"] + ")"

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
def heaps_to_plot(cfg, heaps):
    """Heaps minus cfg['exclude_heap']. Only affects plots, not tables."""
    excluded = set(as_list(cfg.get("exclude_heap", [])))
    unknown = excluded - set(heaps)
    if unknown:
        print(f"[warn] exclude_heap not in data: {sorted(unknown)}", file=sys.stderr)
    return [h for h in heaps if h not in excluded]

def make_plots(df, cfg):
    hm = cfg.get("heap_mappings", {})
    hc = cfg.get("heap_colors", {})
    mm = cfg.get("metric_mappings", {})
    cache_sizes = cfg.get("cache_sizes")
    types = cfg["plot_types"]
    heaps = list(dict.fromkeys(df["heap"]))
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {h: hc.get(h, default_colors[i % len(default_colors)]) for i, h in enumerate(heaps)}
    shown = heaps_to_plot(cfg, heaps)
    groups = workload_groups(cfg, sorted(df["workload"].unique()))

    for metric in cfg["plot_by"]:
        if metric not in df.columns:
            print(f"[warn] metric '{metric}' not in data columns {list(df.columns)}",
                  file=sys.stderr)
            continue
        backends = select_backends(df, cfg, metric)
        if not backends:
            print(f"[warn] no backend has data for '{metric}'", file=sys.stderr)
            continue
        for group in groups:
            base = df[df["workload"].isin(group) & df["elem_type"].isin(types) &
                      df["simd_backend"].isin(backends) & df[metric].notna() &
                      df["heap"].isin(shown)]
            workloads = available_in_group(group, set(base["workload"]))
            if not workloads:
                continue
            bes = [b for b in backends if b in set(base["simd_backend"])]
            lsmap = linestyles(bes)

            # one type: workloads side by side; otherwise rows = workloads, cols = types
            panels = [(w, t) for w in workloads for t in types]
            ncols = len(types) if len(types) > 1 else len(workloads)
            nrows = len(panels) // ncols
            height = FIG_H * nrows
            shared = len(workloads) == 1
            fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_W, height),
                                     sharey=shared, squeeze=False)
            for ax, (workload, t) in zip(axes.flat, panels):
                sub = base[(base["workload"] == workload) & (base["elem_type"] == t)]
                for (heap, be), g in sub.groupby(["heap", "simd_backend"]):
                    g = g.sort_values("n")
                    ax.plot(g["n"], g[metric], color=colors[heap],
                            linestyle=lsmap[be])
                for c in cache_sizes or []:
                    ax.axvline(c, color="lightgrey", linestyle="--", linewidth=0.8, zorder=0)
                ax.set_xscale("log", base=2)
                if len(sub):
                    ax.set_xlim(sub["n"].min() / 1.1, sub["n"].max() * 1.1)
                if len(sub):
                    top = base[metric].max() if shared else sub[metric].max()
                    ax.set_ylim(0, top * 1.05)
                title = ([workload] if len(workloads) > 1 else []) + \
                        ([t] if len(types) > 1 else [])
                ax.set_title(", ".join(title))
                ax.set_xlabel("n")
                ax.grid(alpha=0.3)
            for row in axes:
                row[0].set_ylabel(mm.get(metric, metric))

            handles = [Line2D([], [], color=colors[h], label=hm.get(h, h)) for h in shown]
            if len(bes) > 1:
                handles += [Line2D([], [], color="k", linestyle=lsmap[b], label=b)
                            for b in bes]
            layout_fig(fig, handles, height)
            stem = f"{cfg['name']}_{metric}_{'_'.join(workloads)}"
            _save(fig, stem)
            write_figure_tex(cfg, stem, metric, workloads, bes, types)

def _as_ns(n):
    """table_n may be a scalar or a list of ns."""
    return list(n) if isinstance(n, (list, tuple)) else [n]


def _pow2(n):
    """1024 -> '2^{10}' (math mode); n is always a power of two."""
    return f"2^{{{int(n).bit_length() - 1}}}"


def make_table(df, cfg):
    """Rows are grouped Backend -> n -> Heap. 'table_n' may be a number or a list;
    with several ns an extra column uses \\multirow (needs \\usepackage{multirow})."""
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
    ns = _as_ns(cfg["table_n"])
    multi_n = len(ns) > 1
    types = as_list(cfg["table_type"])
    multi_type = len(types) > 1

    header = (["Workload"] if multi_wl else []) + (["Type"] if multi_type else []) + \
             ["Backend"] + (["$n$"] if multi_n else []) + ["Heap"] + \
             [tex(mm.get(c, c)) for c in cols] + (["Speedup"] if show_sp else [])
    n_lead = 2 + multi_wl + multi_type + multi_n

    def fmt(v, bold=False):
        if v is None:
            return "--"
        s = f"{v:.2f}"
        return rf"\textbf{{{s}}}" if bold else s

    lines = [r"\begin{table}[ht]", r"\centering",
             r"\begin{tabular}{" + "l" * n_lead + "r" * (len(header) - n_lead) + "}", r"\hline",
             " & ".join(header) + r" \\", r"\hline"]

    for wl, typ in product(workloads, types):
        if typ == types[0]:
            wl_first = True
        type_first = True
        for be in backends:
            be_first = True
            for n in ns:
                sub = df[(df["n"] == n) & (df["elem_type"] == typ) &
                         (df["workload"] == wl) & (df["simd_backend"] == be)]
                if sub.empty:
                    print(f"[warn] table: no data for workload={wl}, type={typ}, "
                          f"backend={be}, n={n}", file=sys.stderr)
                    continue
                values = {}
                for h in heaps:
                    row = sub[sub["heap"] == h]
                    vals = []
                    for c in cols:
                        v = float(row.iloc[0][c]) if len(row) and c in row.columns else np.nan
                        vals.append(None if np.isnan(v) else v)
                    values[h] = vals

                # best value and speedup reference are determined per n
                best = []
                for j in range(len(cols)):
                    present = [values[h][j] for h in heaps if values[h][j] is not None]
                    best.append(min(present) if present else None)
                ref = None
                if sp_j is not None:
                    ref = next((values[h][sp_j] for h in heaps if values[h][sp_j] is not None),
                               None)

                if multi_n and not be_first:
                    # partial rule between n blocks, starting right of Backend
                    lines.append(rf"\cline{{{n_lead - 1}-{len(header)}}}")

                for i, h in enumerate(heaps):
                    cells = [fmt(v, j == sp_j and v is not None and v == best[j])
                             for j, v in enumerate(values[h])]
                    if show_sp:
                        v = values[h][sp_j]
                        cells.append("--" if v is None or ref is None
                                     else rf"{ref / v:.2f}$\times$")
                    lead = []
                    if multi_wl:
                        lead.append(tex(wl_name(cfg, wl)) if wl_first and i == 0 else "")
                    if multi_type:
                        lead.append(tex(typ) if type_first and i == 0 else "")
                    lead.append(tex(be) if be_first and i == 0 else "")
                    if multi_n:
                        lead.append(rf"\multirow{{{len(heaps)}}}{{*}}{{${_pow2(n)}$}}" if i == 0 else "")
                    lead.append(tex(hm.get(h, h)))
                    lines.append(" & ".join(lead + cells) + r" \\")
                wl_first = be_first = type_first = False
            if not be_first:
                lines.append(r"\hline")

    caption = f"type{'s' if multi_type else ''}: {', '.join(tex(t) for t in types)}"
    if not multi_n:
        caption += f", $n = {_pow2(ns[0])}$"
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
    ns = [None]                      # [None]: no filtering / grouping by n
    if n is not None:
        ns = _as_ns(n)
    has_n = "n" in st.columns
    if has_n and n is not None:
        st = st[st["n"].isin(ns)]
    multi_n = has_n and len(ns) > 1
    has_type = "elem_type" in st.columns
    types = as_list(typ) if has_type and typ is not None else [None]
    if types != [None]:
        st = st[st["elem_type"].isin(types)]
    multi_type = len(types) > 1
    if "workload" not in st.columns:
        st = st.assign(workload=cfg.get("default_workload", cfg["name"]))

    tw = sc.get("workload", cfg.get("table_workload"))
    workloads = sorted(st["workload"].unique()) if tw in (None, "all") else as_list(tw)
    heaps = sc.get("heaps") or list(dict.fromkeys(st["heap"]))
    cols = [c for c in cols if c in st.columns]
    hm, mm = cfg.get("heap_mappings", {}), cfg.get("metric_mappings", {})
    multi_wl = len(workloads) > 1
    n_lead = 1 + multi_wl + multi_type + multi_n

    header = (["Workload"] if multi_wl else []) + (["Type"] if multi_type else []) + \
             (["$n$"] if multi_n else []) + ["Heap"] + [tex(mm.get(c, c)) for c in cols]
    lines = [r"\begin{table}[ht]", r"\centering",
             r"\begin{tabular}{" + "l" * n_lead + "r" * len(cols) + "}", r"\hline",
             " & ".join(header) + r" \\", r"\hline"]
    for wl, t in product(workloads, types):
        if t == types[0]:
            wl_first = True
        type_first = True
        wl_sub = st[st["workload"] == wl]
        if t is not None:
            wl_sub = wl_sub[wl_sub["elem_type"] == t]
        if wl_sub.empty:
            print(f"[warn] stats table: no data for workload={wl}, type={t}", file=sys.stderr)
            continue
        for cur_n in (ns if multi_n else [None]):
            sub = wl_sub[wl_sub["n"] == cur_n] if multi_n else wl_sub
            if sub.empty:
                print(f"[warn] stats table: no data for workload={wl}, type={t}, n={cur_n}",
                      file=sys.stderr)
                continue
            if multi_n and not type_first:
                lines.append(rf"\cline{{{n_lead - 1}-{len(header)}}}")
            for i, h in enumerate(heaps):
                row = sub[sub["heap"] == h]
                cells = ["--" if row.empty or pd.isna(row.iloc[0][c])
                         else _fmt_val(row.iloc[0][c]) for c in cols]
                lead = []
                if multi_wl:
                    lead.append(tex(wl_name(cfg, wl)) if wl_first and i == 0 else "")
                if multi_type:
                    lead.append(tex(t) if type_first and i == 0 else "")
                if multi_n:
                    lead.append(rf"\multirow{{{len(heaps)}}}{{*}}{{${_pow2(cur_n)}$}}" if i == 0 else "")
                lead.append(tex(hm.get(h, h)))
                lines.append(" & ".join(lead + cells) + r" \\")
            wl_first = type_first = False
        lines.append(r"\hline")

    parts = []
    if types != [None]:
        parts.append(f"type{'s' if multi_type else ''}: {', '.join(tex(t) for t in types)}")
    if n is not None and len(ns) == 1:
        parts.append(f"$n = {_pow2(ns[0])}$")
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

MIN_BASELINE_POS = 0.25  # baseline (1.0) is at least this far up the axes
Y_PAD = 0.16            # headroom/footroom as a fraction of the data range

def _instance_ylim(vals, log_y):
    """y limits that follow the data, keeping the baseline high enough."""
    f = np.log if log_y else float
    inv = np.exp if log_y else float
    lo, hi, one = f(min(*vals, 1.0)), f(max(*vals, 1.0)), f(1.0)
    span = max(hi - lo, 0.1)
    top = hi + Y_PAD * span
    bottom = lo - Y_PAD * span
    if not log_y:
        bottom = max(bottom, 0.0)
    # (one - bottom) / (top - bottom) >= MIN_BASELINE_POS
    bottom = min(bottom, (one - MIN_BASELINE_POS * top) / (1 - MIN_BASELINE_POS))
    return inv(bottom), inv(top)

def make_instance_plots(df, cfg):
    hm = cfg.get("heap_mappings", {})
    hc = cfg.get("heap_colors", {})
    im = cfg.get("instance_mappings", {})
    metric, base, instances, heaps, backends, all_workloads = _inst_setup(df, cfg)
    if not backends:
        print(f"[warn] no backend has data for '{metric}'", file=sys.stderr)
        return
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {h: hc.get(h, default_colors[i % len(default_colors)]) for i, h in enumerate(heaps)}
    # baseline first in every group, then the variants
    bars = heaps_to_plot(cfg, [base] + [h for h in heaps if h != base])
    log_y = cfg.get("log_y", False)       # bars start at 0, so linear is the default
    with_gm = cfg.get("geomean", True)
    ylabel = cfg.get("ylabel", f"Runtime relative to {hm.get(base, base)}")
    single_backend = len(backends) == 1

    for group in workload_groups(cfg, all_workloads):
        workloads = available_in_group(group, set(df["workload"]))
        if not workloads:
            continue
        # one backend: workloads side by side; otherwise rows = workloads, cols = backends
        panels = [(w, b) for w in workloads for b in backends]
        ncols = len(workloads) if single_backend else len(backends)
        nrows = len(panels) // ncols
        height = (FIG_H + 0.4) * nrows
        shared = len(workloads) == 1
        fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_W, height),
                                 sharey=shared, squeeze=False)
        vals_by_ax = {}
        for ax, (workload, be) in zip(axes.flat, panels):
            title = ([workload] if len(workloads) > 1 else []) + \
                    ([] if single_backend else [be])
            ax.set_title(", ".join(title))
            piv = _pivot(df, workload, be, metric, instances)
            if base not in piv.columns:
                print(f"[warn] baseline '{base}' missing for {workload}/{be}", file=sys.stderr)
                continue
            # relative runtime: baseline = 1, 3x slower = 3, 2x faster = 0.5
            rel = piv.reindex(columns=bars).values / piv[base].values[:, None]  # inst x heaps
            labels = [im.get(i, i) for i in instances]
            if with_gm:
                gm = np.array([_geomean(rel[:, j]) for j in range(len(bars))])
                rel = np.vstack([rel, gm])
                labels.append("geomean")
            x = np.arange(len(labels))
            w = 0.8 / max(len(bars), 1)
            for j, h in enumerate(bars):
                off = (j - (len(bars) - 1) / 2) * w
                v = rel[:, j]
                ok = np.isfinite(v) & (v > 0)
                ax.bar(x[ok] + off, v[ok], width=w, color=colors[h])
                vals_by_ax.setdefault(ax, []).extend(v[ok])
            ax.axhline(1.0, color="k", linestyle="--", linewidth=0.8, zorder=3)
            if with_gm:
                ax.axvline(len(labels) - 1.5, color="gray", linewidth=0.6)
            if log_y:
                ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)

        all_vals = [v for vals in vals_by_ax.values() for v in vals]
        for ax, vals in vals_by_ax.items():
            ref = all_vals if shared else vals
            if not ref:
                continue
            bottom, top = _instance_ylim(ref, log_y)
            ax.set_ylim(bottom, top)
            if bottom < 0:  # only linear: no ticks for negative runtimes
                ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top])

        for row in axes:
            row[0].set_ylabel(ylabel)
        handles = [Patch(facecolor=colors[h],
                         label=hm.get(h, h) + (" (baseline)" if h == base else ""))
                   for h in bars]
        layout_fig(fig, handles, height)
        stem = f"{cfg['name']}_{metric}_{'_'.join(workloads)}"
        _save(fig, stem)
        write_figure_tex(cfg, stem, metric, workloads, backends)


def _fmt_val(v):
    """Print the value as it is in the CSV (no scaling/rounding)."""
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(v)


def make_instance_tables(df, cfg):
    """One table per workload and backend. One block per instance (name only in the
    first row), one row per heap, one column per entry of table_cols."""
    hm = cfg.get("heap_mappings", {})
    mm = cfg.get("metric_mappings", {})
    im = cfg.get("instance_mappings", {})
    metric, base, instances, heaps, backends, workloads = _inst_setup(df, cfg)

    cols = cfg.get("table_cols") or [metric]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"[warn] table_cols not in data: {missing}", file=sys.stderr)
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return

    ti = cfg.get("table_instances")
    sel = as_list(ti) if ti else instances
    bad = [i for i in sel if i not in set(df["instance"])]
    if bad:
        print(f"[warn] table_instances not in data: {bad}", file=sys.stderr)
    sel = [i for i in sel if i in set(df["instance"])]

    tb = cfg.get("table_backend")
    bes = as_list(tb) if tb else backends

    higher_better = set(cfg.get("higher_is_better", ["ipc"]))
    sp_metric = cfg.get("speedup_metric", metric)
    sp_j = cols.index(sp_metric) if sp_metric in cols else None
    show_sp = cfg.get("show_speedup", False) and sp_j is not None

    header = ["Instance", "Heap"] + [tex(mm.get(c, c)) for c in cols] + \
             (["Speedup"] if show_sp else [])
    n_lead = 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for workload in workloads:
        for be in bes:
            lines = [r"\begin{table}[ht]", r"\centering",
                     r"\begin{tabular}{" + "l" * n_lead + "r" * (len(header) - n_lead) + "}",
                     r"\hline", " & ".join(header) + r" \\", r"\hline"]
            n_blocks = 0
            for inst in sel:
                sub = df[(df["workload"] == workload) & (df["simd_backend"] == be) &
                         (df["instance"] == inst)].set_index("heap")
                hs = [h for h in heaps if h in sub.index]
                if not hs:
                    print(f"[warn] table: no data for {workload}/{be}/{inst}", file=sys.stderr)
                    continue
                vals = {h: [None if pd.isna(sub.loc[h, c]) else float(sub.loc[h, c])
                            for c in cols] for h in hs}
                best = []
                for j, c in enumerate(cols):
                    present = [vals[h][j] for h in hs if vals[h][j] is not None]
                    best.append((max(present) if c in higher_better else min(present))
                                if present else None)
                ref = vals[base][sp_j] if show_sp and base in vals else None
                for i, h in enumerate(hs):
                    cells = []
                    for j, v in enumerate(vals[h]):
                        if v is None:
                            cells.append("--")
                        else:
                            s = _fmt_val(v)
                            cells.append(rf"\textbf{{{s}}}" if v == best[j] else s)
                    if show_sp:
                        v = vals[h][sp_j]
                        cells.append("--" if v is None or ref is None
                                     else rf"{ref / v:.2f}$\times$")
                    lead = [tex(im.get(inst, inst)) if i == 0 else "", tex(hm.get(h, h))]
                    lines.append(" & ".join(lead + cells) + r" \\")
                lines.append(r"\hline")
                n_blocks += 1
            if not n_blocks:
                continue

            caption = f"workload: {tex(wl_name(cfg, workload))}, backend: {tex(be)}"
            if show_sp:
                caption += (f"; speedup of {tex(mm.get(sp_metric, sp_metric))} "
                            f"relative to {tex(hm.get(base, base))}")
            stem = f"{cfg['name']}_{workload}_{be}".replace(" ", "").replace("(", "_").replace(")", "")
            lines += [r"\end{tabular}", rf"\caption{{{caption}}}",
                      rf"\label{{tab:{stem}}}", r"\end{table}"]
            (OUT_DIR / f"{stem}_table.tex").write_text("\n".join(lines) + "\n")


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

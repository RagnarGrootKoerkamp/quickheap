#!/usr/bin/env python3
"""Convert a samply profile (Firefox Profiler format, .json.gz) into a LaTeX table.

Columns: Function | Self (%) | Total (%)
  Self  = samples where the function is the leaf frame
  Total = samples where the function appears anywhere on the stack
          (inclusive; recursion is counted once per sample)

Converts every *.json.gz in ./bench/evals/data/experiments/perf (override with
positional arguments) and writes <name>_perf.tex to ./bench/evals/data/experiments.

Function names: samply only stores names in the profile if it was recorded with
    samply record --unstable-presymbolicate ...
Otherwise the names are raw addresses, and this script looks for a sidecar
symbol file (<profile>.syms.json) to resolve them.

LaTeX preamble needed: \\usepackage{booktabs}, \\usepackage{array} and \\usepackage[T1]{fontenc}
(T1 so that < and > inside \\texttt render correctly).
"""
import argparse
import bisect
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

HEX_NAME = re.compile(r"^0x[0-9a-fA-F]+$")
RUST_HASH = re.compile(r"::h[0-9a-f]{16}$")

# Runtime/startup frames that sit above everything and carry no information.
# Runtime/startup frames that sit above everything and carry no information.
DEFAULT_EXCLUDE = [
    "start",
    "perf::main",
    "libc_start_call_main",
    "libc_start_main_alias",
    r"^_start$",
    r"^__libc_start",
    r"^__GI_",
    r"^_dl_",
    r"^std::rt::",
    r"^std::sys::",
    r"^std::panic",
    r"^core::ops::function::FnOnce::call_once",
    r"^std::thread::",
    r"^main$",
]

# Substrings removed from function names in the table, wherever they occur
# (plain text, not regex; display only: ranking and --exclude still see the
# full names). Longer entries are removed first. Edit freely.
REMOVE_SUBSTRINGS = [
    "quickheap::",
    "std::",
    ", Avx512",
    " as bench::Heap<i64>",
    "simd::",
    "quickheap_dev::lazy_quickheap::"
]

LATEX_ESC = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}


def esc(s):
    return "".join(LATEX_ESC.get(c, c) for c in s)


def esc_break(s):
    """Escape for LaTeX and allow line breaks after ::, <, comma and underscore."""
    out = esc(s)
    for token in ("::", "<", ",", r"\_"):
        out = out.replace(token, token + r"\allowbreak{}")
    return out


def load_json(path):
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def find_syms(profile_path, explicit):
    if explicit:
        return Path(explicit)
    s = str(profile_path)
    candidates = [s + ".syms.json"]
    if s.endswith(".json.gz"):
        candidates.append(s[: -len(".json.gz")] + ".json.syms.json")
        candidates.append(s[: -len(".json.gz")] + ".syms.json")
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return None


class Symbolicator:
    """Resolves (lib, rva) -> symbol name using a samply .syms.json sidecar."""

    def __init__(self, syms):
        self.strings = syms["string_table"]
        self.by_key = {}
        self.by_name = {}
        for lib in syms["data"]:
            table = sorted(lib.get("symbol_table", []), key=lambda e: e["rva"])
            entry = ([e["rva"] for e in table], table)
            self.by_key[(lib.get("debug_name"), lib.get("debug_id"))] = entry
            self.by_name.setdefault(lib.get("debug_name"), entry)

    def lookup(self, debug_name, debug_id, addr):
        entry = self.by_key.get((debug_name, debug_id)) or self.by_name.get(debug_name)
        if not entry:
            return None
        rvas, table = entry
        i = bisect.bisect_right(rvas, addr) - 1
        if i < 0:
            return None
        e = table[i]
        size = e.get("size", 0)
        if size and addr >= e["rva"] + size:
            return None
        return self.strings[e["symbol"]]


def clean_name(name):
    return RUST_HASH.sub("", name)


def make_resolver(profile, thread, sym):
    shared = profile.get("shared", {}) or {}
    strings = (
        shared.get("stringArray")
        or thread.get("stringArray")
        or thread.get("stringTable")
        or []
    )
    libs = profile.get("libs") or thread.get("libs") or []
    frames = thread["frameTable"]
    funcs = thread["funcTable"]
    resources = thread.get("resourceTable", {})
    cache = {}

    def resolve(frame):
        if frame in cache:
            return cache[frame]
        func = frames["func"][frame]
        name = strings[funcs["name"][func]]
        if HEX_NAME.match(name):
            lib = None
            res_list = funcs.get("resource")
            if res_list is not None and resources.get("lib") is not None:
                r = res_list[func]
                if r is not None and r >= 0:
                    li = resources["lib"][r]
                    if li is not None and li >= 0 and li < len(libs):
                        lib = libs[li]
            addr = frames.get("address", [None] * len(frames["func"]))[frame]
            if addr is None or addr < 0:
                addr = int(name, 16)
            resolved = None
            if sym and lib:
                resolved = sym.lookup(
                    lib.get("debugName") or lib.get("name"),
                    lib.get("breakpadId"),
                    addr,
                )
            if resolved:
                name = resolved
            elif lib:
                name = f"{lib.get('name', '?')}!{name}"
        name = clean_name(name)
        cache[frame] = name
        return name

    return resolve


def aggregate(profile, threads, sym):
    self_c, total_c = Counter(), Counter()
    n_total = 0
    for thread in threads:
        resolve = make_resolver(profile, thread, sym)
        stacks = thread["stackTable"]
        prefix, frame_of = stacks["prefix"], stacks["frame"]
        samples = thread["samples"]
        weights = samples.get("weight")

        per_stack = Counter()
        for i, s in enumerate(samples["stack"]):
            if s is None:
                continue
            w = weights[i] if weights and weights[i] is not None else 1
            per_stack[s] += w
        n_total += sum(per_stack.values())

        for s, w in per_stack.items():
            seen = set()
            leaf = True
            cur = s
            while cur is not None and cur >= 0:
                name = resolve(frame_of[cur])
                if leaf:
                    self_c[name] += w
                    leaf = False
                if name not in seen:
                    seen.add(name)
                    total_c[name] += w
                cur = prefix[cur]
    return self_c, total_c, n_total


def make_substring_remover(substrings):
    substrings = sorted({x for x in substrings if x}, key=len, reverse=True)

    def remove(name):
        out = name
        for sub in substrings:
            out = out.replace(sub, "")
        return out or name

    return remove


def shorten(name, max_len):
    if max_len and len(name) > max_len:
        return name[: max_len - 3] + "..."
    return name


def render(rows, n_total, args, caption, label):
    remove = make_substring_remover(
        ([] if args.no_default_remove else REMOVE_SUBSTRINGS) + args.remove
    )
    lines = [
        r"% requires: \usepackage{booktabs}, \usepackage{array}, \usepackage[T1]{fontenc}",
        r"\begin{table}[t]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{{args.col_width}}}rr}}",
        r"    \toprule",
        r"    Function & Self (\%) & Total (\%) \\",
        r"    \midrule",
    ]
    for name, self_n, total_n in rows:
        lines.append(
            f"    \\texttt{{{esc_break(shorten(remove(name), args.max_len))}}} & "
            f"{100 * self_n / n_total:.1f} & {100 * total_n / n_total:.1f} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


DEFAULT_INPUT = Path("./data/experiments/perf")
DEFAULT_OUT_DIR = Path("./data/experiments")


def collect_profiles(inputs):
    files = []
    for p in inputs:
        p = Path(p)
        if p.is_dir():
            files += sorted(p.glob("*.json.gz"))
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"Not found: {p}")
    return files


def profile_name(path):
    n = path.name
    for suffix in (".json.gz", ".json"):
        if n.endswith(suffix):
            return n[: -len(suffix)]
    return path.stem


def process(path, out_path, args):
    name = profile_name(path)
    profile = load_json(path)
    threads = profile["threads"]

    if args.thread:
        threads = [t for t in threads if args.thread in str(t.get("name", ""))]
        if not threads:
            print(f"[{name}] no thread name contains {args.thread!r}; skipped "
                  "(see --list-threads)", file=sys.stderr)
            return False

    syms_path = find_syms(path, None)
    sym = Symbolicator(load_json(syms_path)) if syms_path else None

    self_c, total_c, n_total = aggregate(profile, threads, sym)
    if n_total == 0:
        print(f"[{name}] no samples; skipped", file=sys.stderr)
        return False

    patterns = list(args.exclude)
    if not args.no_default_exclude:
        patterns += DEFAULT_EXCLUDE
    excluded = [re.compile(p) for p in patterns]

    names = [n for n in total_c if not any(p.search(n) for p in excluded)]
    key = (lambda n: (total_c[n], self_c[n])) if args.by == "total" else \
          (lambda n: (self_c[n], total_c[n]))
    names.sort(key=key, reverse=True)
    rows = [(n, self_c[n], total_c[n]) for n in names[: args.top]]

    unresolved = sum(1 for n, _, _ in rows if HEX_NAME.match(n) or "!0x" in n)
    if unresolved:
        print(f"[{name}] warning: {unresolved}/{len(rows)} rows are unsymbolicated "
              "addresses (record with --unstable-presymbolicate)", file=sys.stderr)

    metric = "inclusive" if args.by == "total" else "self"
    caption = args.caption or (
        f"Profiling results for \\texttt{{{esc(name)}}}: "
        f"functions with the highest {metric} time."
    )
    label = args.label_prefix + re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render(rows, n_total, args, caption, label), encoding="utf-8")
    print(f"[{name}] {n_total} samples -> {out_path}", file=sys.stderr)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="*", default=[str(DEFAULT_INPUT)],
                    help="profile files and/or directories "
                         f"(default: {DEFAULT_INPUT}); directories are scanned for *.json.gz")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                    help=f"where <name>_perf.tex is written (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--top", type=int, default=10, help="number of rows (default 10)")
    ap.add_argument("--by", choices=["total", "self"], default="total",
                    help="ranking metric (default: total/inclusive)")
    ap.add_argument("--thread", help="only threads whose name contains this string")
    ap.add_argument("--list-threads", action="store_true",
                    help="print thread names and sample counts per profile, then exit")
    ap.add_argument("--max-len", type=int, default=0,
                    help="truncate function names to this many chars (default 0 = never)")
    ap.add_argument("--col-width", default=r"0.7\linewidth",
                    help=r"width of the function column (default: 0.7\linewidth)")
    ap.add_argument("--exclude", action="append", default=[], metavar="REGEX",
                    help="drop matching functions from the ranking (repeatable)")
    ap.add_argument("--no-default-exclude", action="store_true",
                    help="keep runtime frames like main / std::rt::lang_start")
    ap.add_argument("--remove", action="append", default=[], metavar="SUBSTRING",
                    help="additionally remove this substring from displayed names (repeatable)")
    ap.add_argument("--no-default-remove", action="store_true",
                    help="do not remove the substrings in REMOVE_SUBSTRINGS")
    ap.add_argument("--caption", help="override the caption (same for all tables)")
    ap.add_argument("--label-prefix", default="tab:perf-",
                    help="LaTeX label = prefix + profile name (default: tab:perf-)")
    args = ap.parse_args()

    files = collect_profiles(args.inputs)
    if not files:
        sys.exit("No *.json.gz profiles found.")

    if args.list_threads:
        for f in files:
            print(f"== {f}")
            for i, t in enumerate(load_json(f)["threads"]):
                n = sum(1 for s in t["samples"]["stack"] if s is not None)
                print(f"  [{i}] {t.get('name', '?')!r}: {n} samples")
        return

    out_dir = Path(args.out_dir)
    ok = sum(process(f, out_dir / f"{profile_name(f)}_perf.tex", args) for f in files)
    print(f"Converted {ok}/{len(files)} profiles.", file=sys.stderr)


if __name__ == "__main__":
    main()

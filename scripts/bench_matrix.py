#!/usr/bin/env python3
"""Run one prefill+decode workload over models listed in a YAML file.

For each model this calls `just bench-one` (hoshino) and, unless disabled,
`just bench-llama` (the llama.cpp oracle), passing MODEL_PATH and the timing
knobs through the environment. It parses both outputs and prints one table.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_CONFIG = ".agents/private/bench-models.yaml"
DEFAULT_PROMPT = (
    "The quick brown fox jumps over the lazy dog while the morning sun rises "
    "over the quiet valley and the river carries the cold water toward the "
    "distant sea. "
) * 8

METRICS = (
    "prompt_tokens",
    "gen_tokens",
    "load_ms",
    "prefill_ms",
    "prefill_tok_s",
    "decode_ms_per_tok",
    "decode_tok_s",
    "vram_peak_mb",
    "expert_lookups",
    "expert_hits",
)

LLAMA_TIMING_RE = re.compile(
    r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]"
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help=f"YAML config (default: {DEFAULT_CONFIG})")
    ap.add_argument("--filter", help="only run models whose name contains this substring")
    ap.add_argument("--recipe", default="bench-one", help="hoshino just recipe (default: bench-one)")
    ap.add_argument("--llama-recipe", default="bench-llama", help="llama oracle just recipe (default: bench-llama)")
    ap.add_argument("--no-oracle", action="store_true", help="skip the llama.cpp oracle")
    ap.add_argument("--oracle-only", action="store_true", help="run only the llama.cpp oracle")
    ap.add_argument("--list", action="store_true", help="list configured models and exit")
    return ap.parse_args()


def load_config(path: Path) -> tuple[dict, list[dict]]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required: install python3-yaml") from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if isinstance(data, list):
        return {}, data
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a mapping with a `models` list")
    defaults = data.get("defaults") or {}
    models = data.get("models") or []
    if not isinstance(defaults, dict):
        raise SystemExit(f"{path}: `defaults` must be a mapping")
    if not isinstance(models, list):
        raise SystemExit(f"{path}: `models` must be a list")
    return defaults, models


def merged_env(defaults: dict, model: dict) -> dict[str, str]:
    env = os.environ.copy()
    for source in (defaults.get("env") or {}, model.get("env") or {}):
        for key, value in source.items():
            env[str(key)] = str(value)
    return env


def tail_lines(text: str, n: int = 4) -> str:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return " | ".join(lines[-n:]) if lines else "no output"


def run_command(cmd: list[str], env: dict[str, str], timeout: float) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return 124, out, f"timeout after {timeout:.0f}s\n{err}"


def base_env(model: dict, defaults: dict) -> tuple[dict[str, str], str, str]:
    path = model.get("model", model.get("path"))
    if not path:
        raise ValueError("missing `model`/`path`")
    path = os.path.expanduser(str(path))
    env = merged_env(defaults, model)
    env["MODEL_PATH"] = path
    env["CONTEXT"] = str(model.get("context", defaults.get("context", 512)))
    env["MAX_TOKENS"] = str(model.get("max_tokens", defaults.get("max_tokens", 8)))
    prompt = model.get("prompt", defaults.get("prompt"))
    env["PROMPT"] = DEFAULT_PROMPT if prompt is None else str(prompt)
    if model.get("warmup", defaults.get("warmup", True)):
        env["WARMUP"] = "1"
    else:
        env.pop("WARMUP", None)
    for key, value in (model.get("env") or {}).items():
        env[str(key)] = str(value)
    return env, path, str(env["PROMPT"])


def parse_hoshino(stdout: str) -> dict | None:
    report = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "prefill_ms" in value:
            report = value
    return report


def parse_llama(output: str) -> dict | None:
    matches = LLAMA_TIMING_RE.findall(output)
    if not matches:
        return None
    # Prefer the final summary; warmup output has its own bracketed timings.
    prompt_tok_s, gen_tok_s = (float(x) for x in matches[-1])
    return {"prefill_tok_s": prompt_tok_s, "decode_tok_s": gen_tok_s}


def run_hoshino(recipe: str, model: dict, defaults: dict) -> tuple[dict | None, str | None]:
    try:
        env, path, _prompt = base_env(model, defaults)
    except ValueError as exc:
        return None, str(exc)
    if not os.path.exists(path):
        return None, f"not found: {path}"
    args = model.get("args", defaults.get("args", [])) or []
    cmd = ["just", recipe, *(shlex.quote(str(a)) for a in args)]
    timeout = float(model.get("timeout_s", defaults.get("timeout_s", 600)))
    rc, stdout, stderr = run_command(cmd, env, timeout)
    if rc != 0:
        return None, f"exit {rc}: {tail_lines(stderr or stdout)}"
    report = parse_hoshino(stdout)
    if report is None:
        return None, f"no JSON report: {tail_lines(stdout, 1)}"
    return report, None


def run_llama(recipe: str, model: dict, defaults: dict) -> tuple[dict | None, str | None]:
    try:
        env, path, _prompt = base_env(model, defaults)
    except ValueError as exc:
        return None, str(exc)
    if not os.path.exists(path):
        return None, f"not found: {path}"
    args = model.get("llama_args", defaults.get("llama_args", [])) or []
    if isinstance(args, str):
        args = shlex.split(args)
    cmd = ["just", recipe, *(shlex.quote(str(a)) for a in args)]
    timeout = float(model.get("llama_timeout_s", defaults.get("llama_timeout_s", 600)))
    rc, stdout, stderr = run_command(cmd, env, timeout)
    combined = stdout + "\n" + stderr
    if rc != 0:
        return None, f"exit {rc}: {tail_lines(combined)}"
    report = parse_llama(combined)
    if report is None:
        return None, f"no timing line: {tail_lines(combined, 1)}"
    return report, None


def average(reports: list[dict]) -> dict:
    out = {}
    for report in reports:
        for key, value in report.items():
            if isinstance(value, (int, float)):
                out.setdefault(key, []).append(float(value))
    return {key: sum(values) / len(values) for key, values in out.items()}


def fmt(value, digits=2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def ratio(hoshino, llama) -> float | None:
    if hoshino is None or llama in (None, 0):
        return None
    return hoshino / llama


def print_table(rows: list[dict]) -> None:
    headers = [
        "model",
        "status",
        "ptok",
        "h-pre",
        "l-pre",
        "pre x",
        "h-dec",
        "l-dec",
        "dec x",
        "load ms",
        "VRAM MB",
        "hits%",
    ]
    table = [headers]
    for row in rows:
        h = row["hoshino"] or {}
        oracle = row["llama"] or {}
        lookups = h.get("expert_lookups") or 0
        hits = h.get("expert_hits") or 0
        hit_pct = (100.0 * hits / lookups) if lookups else None
        table.append(
            [
                row["name"],
                row["status"],
                fmt(h.get("prompt_tokens"), 0),
                fmt(h.get("prefill_tok_s"), 2),
                fmt(oracle.get("prefill_tok_s"), 2),
                fmt(ratio(h.get("prefill_tok_s"), oracle.get("prefill_tok_s")), 2),
                fmt(h.get("decode_tok_s"), 2),
                fmt(oracle.get("decode_tok_s"), 2),
                fmt(ratio(h.get("decode_tok_s"), oracle.get("decode_tok_s")), 2),
                fmt(h.get("load_ms"), 0),
                fmt(h.get("vram_peak_mb"), 0),
                fmt(hit_pct, 1),
            ]
        )
    widths = [max(len(line[i]) for line in table) for i in range(len(headers))]
    for i, line in enumerate(table):
        print("  ".join(cell.ljust(widths[j]) for j, cell in enumerate(line)))
        if i == 0:
            print("  ".join("-" * widths[j] for j in range(len(widths))))
    print("\nx = hoshino / llama tok/s (>1 means hoshino is faster); h- = hoshino, l- = llama oracle")


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        raise SystemExit(f"config not found: {config_path}")
    defaults, models = load_config(config_path)
    if args.filter:
        models = [m for m in models if args.filter in str(m.get("name", ""))]
    if args.list:
        for model in models:
            print(f"{model.get('name', model.get('path', '?'))}\t{model.get('model', model.get('path', '?'))}")
        return 0

    have_llama = shutil.which("llama") is not None
    rows = []
    total = len(models)
    for idx, model in enumerate(models, 1):
        name = str(model.get("name") or model.get("model") or model.get("path") or f"model-{idx}")
        if model.get("enabled", True) is False:
            print(f"[{idx}/{total}] {name}: skipped (disabled)", file=sys.stderr, flush=True)
            continue
        runs = int(model.get("runs", defaults.get("runs", 1)))
        print(f"[{idx}/{total}] {name}: {runs} run(s)", file=sys.stderr, flush=True)

        hoshino_report = None
        hoshino_error = None
        if not args.oracle_only:
            reports = []
            for run in range(runs):
                report, err = run_hoshino(args.recipe, model, defaults)
                if err:
                    hoshino_error = f"run {run + 1}: {err}" if runs > 1 else err
                    break
                reports.append(report)
            if not hoshino_error:
                hoshino_report = average(reports)

        oracle_enabled = (
            not args.no_oracle
            and have_llama
            and model.get("oracle", defaults.get("oracle", True)) is not False
        )
        llama_report = None
        llama_error = None
        if args.oracle_only and not oracle_enabled:
            llama_error = "oracle disabled for this model"
        if oracle_enabled:
            reports = []
            for run in range(runs):
                report, err = run_llama(args.llama_recipe, model, defaults)
                if err:
                    llama_error = f"run {run + 1}: {err}" if runs > 1 else err
                    break
                reports.append(report)
            if not llama_error:
                llama_report = average(reports)
        elif not args.no_oracle and not have_llama:
            llama_error = "llama not found in PATH"

        if hoshino_error and llama_error:
            status = "both-err"
        elif hoshino_error:
            status = "h-err"
        elif llama_error and oracle_enabled:
            status = "o-err"
        elif args.oracle_only:
            status = "ok" if llama_report else "o-skip"
        else:
            status = "ok" if hoshino_report else "h-err"

        row = {
            "name": name,
            "status": status,
            "hoshino": hoshino_report,
            "llama": llama_report,
            "hoshino_error": hoshino_error,
            "llama_error": llama_error,
            "oracle_enabled": oracle_enabled,
        }
        rows.append(row)
        parts = []
        if hoshino_report:
            parts.append(f"h-pre={hoshino_report.get('prefill_tok_s', 0):.2f}, h-dec={hoshino_report.get('decode_tok_s', 0):.2f}")
        if llama_report:
            parts.append(f"l-pre={llama_report.get('prefill_tok_s', 0):.2f}, l-dec={llama_report.get('decode_tok_s', 0):.2f}")
        if hoshino_error:
            parts.append(f"h-error={hoshino_error}")
        if llama_error and (oracle_enabled or args.oracle_only):
            parts.append(f"oracle-error={llama_error}")
        print(f"[{idx}/{total}] {name}: {'; '.join(parts)}", file=sys.stderr, flush=True)

    print()
    print_table(rows)
    for row in rows:
        if row["hoshino_error"]:
            print(f"! {row['name']} hoshino: {row['hoshino_error']}", file=sys.stderr)
        if row["llama_error"] and (row["oracle_enabled"] or args.oracle_only):
            print(f"! {row['name']} llama: {row['llama_error']}", file=sys.stderr)
    failed = any(row["hoshino_error"] or (row["oracle_enabled"] and row["llama_error"]) for row in rows)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

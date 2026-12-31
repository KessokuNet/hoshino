#!/usr/bin/env python3
"""Run one prefill+decode workload over models listed in a YAML file.

For each model this calls `just bench-one` (hoshino) and, unless disabled,
`just bench-llama` (the llama.cpp oracle), passing MODEL_PATH and the timing
knobs through the environment. It parses both outputs and prints one table.

With `--mode parity` (or `both`) it also boots the engines one at a time and
compares greedy completions token for token, so a behaviour regression shows
up next to the tok/s numbers instead of being noticed by hand. Three passes
run sequentially to stay inside the host's RAM: llama.cpp on the GPU, hoshino,
and llama.cpp again with `-ngl 0`. The two llama.cpp builds disagreeing is the
floor below which a hoshino difference cannot be called a defect.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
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

DEFAULT_PARITY_CASES = (
    {"name": "capital", "prompt": "The capital of France is", "max_tokens": 24},
    {"name": "arith", "prompt": "1, 2, 3, 5, 8, 13,", "max_tokens": 24},
    {"name": "prose", "prompt": "The sea was calm that morning and", "max_tokens": 32},
)

PARITY_DEFAULTS = {
    "context": 512,
    "temperature": 0.0,
    "boot_timeout_s": 240,
    "request_timeout_s": 300,
}

# llama.cpp logprob above which a divergence is treated as a real mismatch rather
# than two kernels flipping a flat coin. At greedy, a token llama emits at
# logprob >= -1.0 had >= 37% probability, so anything else taking it is a bug.
TIE_CONFIDENCE = -1.0
# How far below its own choice hoshino may rate llama's token before the split
# counts as a real distribution disagreement rather than tie-breaking, in nats.
LOG_RATIO_TIE = -1.0
PARITY_SKIP = "skip: "


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help=f"YAML config (default: {DEFAULT_CONFIG})")
    ap.add_argument("--filter", help="only run models whose name contains this substring")
    ap.add_argument("--recipe", default="bench-one", help="hoshino just recipe (default: bench-one)")
    ap.add_argument("--llama-recipe", default="bench-llama", help="llama oracle just recipe (default: bench-llama)")
    ap.add_argument("--no-oracle", action="store_true", help="skip the llama.cpp oracle")
    ap.add_argument("--oracle-only", action="store_true", help="run only the llama.cpp oracle")
    ap.add_argument("--list", action="store_true", help="list configured models and exit")
    ap.add_argument(
        "--mode",
        choices=("bench", "parity", "both"),
        default="bench",
        help="bench tok/s, run behaviour parity tests, or both (default: bench)",
    )
    ap.add_argument("--hoshino-port", type=int, default=8099, help="hoshino server port (default: 8099)")
    ap.add_argument("--llama-port", type=int, default=8098, help="llama server port (default: 8098)")
    ap.add_argument("--keep-servers", action="store_true", help="leave spawned servers running on exit")
    ap.add_argument("--show-text", action="store_true", help="print both completions for non-exact cases")
    ap.add_argument(
        "--no-tolerance",
        action="store_false",
        dest="tolerance",
        help="skip the llama-CPU pass that bounds how much two builds may disagree",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra environment for the spawned servers (repeatable, parity mode)",
    )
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


def parity_settings(model: dict, defaults: dict) -> dict:
    """Merge the global parity defaults with a per-model `parity` mapping."""
    settings = dict(PARITY_DEFAULTS)
    settings.update((defaults.get("parity") or {}))
    settings.update((model.get("parity") or {}))
    cases = settings.get("cases")
    if not cases:
        settings["cases"] = [dict(c) for c in DEFAULT_PARITY_CASES]
    else:
        settings["cases"] = [dict(c) for c in cases]
    return settings


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_http(url: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status < 500:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def spawn_server(cmd: list[str], env: dict[str, str], log_path: Path) -> tuple[subprocess.Popen, Path]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        cmd,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    return proc, log_path


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def log_tail(path: Path, n: int = 3) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"unreadable log ({exc})"
    return tail_lines(text, n)


def post_json(url: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"content-type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def completion_text(
    url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    logprobs: bool = False,
) -> dict:
    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5
    reply = post_json(url, payload, timeout)
    choices = reply.get("choices") or []
    if not choices:
        raise ValueError(f"no choices in reply: {json.dumps(reply)[:200]}")
    choice = choices[0]
    entries: list[dict] = []
    detail = choice.get("logprobs")
    if isinstance(detail, dict) and isinstance(detail.get("content"), list):
        # Chat-style: one object per token.
        for item in detail["content"]:
            if isinstance(item, dict) and "logprob" in item:
                entries.append(
                    {"token": str(item.get("token") or ""), "logprob": float(item["logprob"])}
                )
    elif isinstance(detail, dict):
        # Completions-style, what both engines send here: parallel arrays with
        # the alternatives per position keyed by their decoded text.
        toks = detail.get("tokens") or []
        levels = detail.get("token_logprobs") or []
        tops = detail.get("top_logprobs") or []
        for i, tok in enumerate(toks):
            best = tops[i] if i < len(tops) and isinstance(tops[i], dict) else {}
            entries.append(
                {
                    "token": str(tok),
                    "logprob": float(levels[i]) if i < len(levels) else None,
                    "top": {str(k): float(v) for k, v in best.items()},
                }
            )
    return {
        "text": str(choice.get("text") or ""),
        "probs": entries,
        "finish_reason": str(choice.get("finish_reason") or ""),
    }


def tokenize_ids(url: str, text: str, timeout: float) -> list[int]:
    """Prompt token ids from either engine's /tokenize endpoint."""
    reply = post_json(f"{url}/tokenize", {"content": text}, timeout)
    tokens = reply.get("tokens")
    if not isinstance(tokens, list):
        raise ValueError(f"no tokens in tokenize reply: {json.dumps(reply)[:200]}")
    return [int(t) for t in tokens]


def compare_tokens(hoshino_ids: list[int], llama_ids: list[int]) -> dict:
    shared = 0
    for a, b in zip(hoshino_ids, llama_ids):
        if a != b:
            break
        shared += 1
    return {
        "tokens_match": hoshino_ids == llama_ids,
        "token_shared": shared,
        "token_span": max(len(hoshino_ids), len(llama_ids), 1),
    }


def logprob_at_char(entries: list[dict], char_index: int) -> float | None:
    """Confidence of the token that covers `char_index` (walk token lengths)."""
    offset = 0
    for entry in entries:
        width = len(entry["token"])
        if width == 0:
            continue
        if offset + width > char_index:
            return entry["logprob"]
        offset += width
    if entries and char_index >= 0:
        last = entries[min(len(entries) - 1, max(0, len(entries) - 1))]
        return last["logprob"]
    return None


def common_prefix(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def first_token_divergence(hoshino: dict, llama: dict) -> int | None:
    """Index of the first position where the two engines picked a different
    token, or None when the token lists agree as far as both go."""
    a, b = hoshino["probs"], llama["probs"]
    for i, (x, y) in enumerate(zip(a, b)):
        if x["token"] != y["token"]:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def cross_opinion(hoshino: dict, llama: dict, index: int | None) -> dict:
    """How each engine rates the other's answer at one position.

    `hoshino_for_llama` is the interesting one: hoshino's own log-probability
    for the token llama chose. When it sits in hoshino's top-N, hoshino's
    distribution still covers llama's answer and the split is tie-breaking;
    when nothing of llama's choice shows up in hoshino's shortlist, the two
    distributions genuinely disagree.
    """
    if index is None:
        return {}
    h = hoshino["probs"][index] if index < len(hoshino["probs"]) else None
    l = llama["probs"][index] if index < len(llama["probs"]) else None
    if h is None or l is None:
        return {}
    h_top = h.get("top") or {}
    l_top = l.get("top") or {}
    return {
        "cross_index": index,
        "hoshino_token": h["token"],
        "llama_token": l["token"],
        "hoshino_self": h.get("logprob"),
        "llama_self": l.get("logprob"),
        "hoshino_for_llama": h_top.get(l["token"]),
        "llama_for_hoshino": l_top.get(h["token"]),
    }


def compare_texts(hoshino: dict, llama: dict) -> dict:
    hoshino_text = hoshino["text"]
    llama_text = llama["text"]
    matched = common_prefix(hoshino_text, llama_text)
    exact = hoshino_text == llama_text
    span = max(len(hoshino_text), len(llama_text), 1)
    prefix_only = not exact and (
        hoshino_text.startswith(llama_text) or llama_text.startswith(hoshino_text)
    )
    confidence = None if exact else logprob_at_char(llama["probs"], matched)
    if exact:
        verdict = "exact"
    elif prefix_only:
        # One engine stopped where the other kept going: a stop-token or
        # length rule differs, not a numeric divergence.
        verdict = "LENGTH"
    elif confidence is not None and confidence >= TIE_CONFIDENCE:
        verdict = "BUG"
    else:
        verdict = "tie"
    return {
        "exact": exact,
        "matched": matched,
        "span": span,
        "hoshino_text": hoshino_text,
        "llama_text": llama_text,
        "hoshino_finish": hoshino["finish_reason"],
        "llama_finish": llama["finish_reason"],
        "diverge_at": None if exact else matched,
        "confidence": confidence,
        "verdict": verdict,
        **({"token_div": None} if exact else cross_opinion(hoshino, llama, first_token_divergence(hoshino, llama))),
    }


def llama_server_binary() -> str:
    """Path to a llama.cpp server binary.

    The `llama serve` wrapper hands the model to a long-lived service daemon, so
    the port stays busy after the child exits; the plain binary stops on signal.
    """
    override = os.environ.get("LLAMA_SERVER")
    if override:
        return override
    candidates = (
        Path.home() / ".unsloth/llama.cpp/build/bin/llama-server",
        Path.home()
        / ".local/share/Atomic Chat/data/llamacpp-upstream/backends/b13597/linux-vulkan-x64/build/bin/llama-server",
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which("llama-server")
    if found:
        return found
    raise ValueError("llama-server not found; set LLAMA_SERVER or install llama.cpp")


def llama_flags(model: dict, defaults: dict) -> list[str]:
    extra = model.get("llama_args", defaults.get("llama_args", [])) or []
    if isinstance(extra, str):
        extra = shlex.split(extra)
    return [str(a) for a in extra]


def engine_env(model: dict, defaults: dict, args: argparse.Namespace) -> tuple[dict, str]:
    env, path, _prompt = base_env(model, defaults)
    for item in args.env:
        key, _, value = item.partition("=")
        env[key] = value
    if not os.path.exists(path):
        raise ValueError(f"not found: {path}")
    return env, path


def reserve_port(port: int) -> None:
    """Refuse a busy port rather than silently testing another server's model."""
    if port_in_use(port):
        raise ValueError(
            f"port {port} is already serving something; stop it or pass a different port"
        )


def boot_hoshino(
    model: dict, defaults: dict, args: argparse.Namespace, settings: dict
) -> tuple[str, subprocess.Popen]:
    env, path = engine_env(model, defaults, args)
    port = args.hoshino_port
    reserve_port(port)
    cmd = [
        "cargo", "run", "--release", "-q", "-p", "hoshino-cli", "--",
        "serve", "--model", path, "--context", str(settings.get("context", 512)),
        "--bind", f"127.0.0.1:{port}",
    ]
    proc, log = spawn_server(cmd, env, Path("/tmp") / f"parity-hoshino-{port}.log")
    timeout = float(settings.get("boot_timeout_s", PARITY_DEFAULTS["boot_timeout_s"]))
    if not wait_http(f"http://127.0.0.1:{port}/v1/models", timeout):
        stop_server(proc)
        raise TimeoutError(f"hoshino server did not come up ({log_tail(log)})")
    return f"http://127.0.0.1:{port}", proc


def boot_llama(
    model: dict,
    defaults: dict,
    args: argparse.Namespace,
    settings: dict,
    port: int,
    flags: list[str],
) -> tuple[str, subprocess.Popen]:
    env, path = engine_env(model, defaults, args)
    reserve_port(port)
    cmd = [
        llama_server_binary(), "-m", path,
        "--port", str(port), "--ctx-size", str(settings.get("context", 512)),
        "--no-warmup", "--no-webui",
        *flags,
    ]
    proc, log = spawn_server(cmd, env, Path("/tmp") / f"parity-llama-{port}.log")
    timeout = float(settings.get("boot_timeout_s", PARITY_DEFAULTS["boot_timeout_s"]))
    if not wait_http(f"http://127.0.0.1:{port}/health", timeout):
        stop_server(proc)
        raise TimeoutError(f"llama server did not come up ({log_tail(log)})")
    return f"http://127.0.0.1:{port}", proc


def run_engine_cases(
    url: str, model_id: str, settings: dict, with_logprobs: bool
) -> dict[str, dict]:
    """Tokenize and greedily complete every case against one engine."""
    temperature = float(settings.get("temperature", 0.0))
    timeout = float(settings.get("request_timeout_s", PARITY_DEFAULTS["request_timeout_s"]))
    out: dict[str, dict] = {}
    for case in settings["cases"]:
        name = str(case.get("name") or case.get("prompt", ""))[:24]
        prompt = str(case.get("prompt") or "")
        max_tokens = int(case.get("max_tokens", 24))
        text = completion_text(
            f"{url}/v1/completions",
            model_id,
            prompt,
            max_tokens,
            temperature,
            timeout,
            logprobs=with_logprobs,
        )
        text["tokens"] = tokenize_ids(url, prompt, timeout)
        out[name] = text
    return out


def run_parity(
    model: dict, defaults: dict, args: argparse.Namespace
) -> tuple[list[dict], str | None]:
    """Compare hoshino against llama.cpp, using llama's own CPU path as the
    tolerance bound: greedy decoding is deterministic per implementation, so a
    prompt where llama's Vulkan and CPU builds disagree cannot distinguish a
    bug from numeric noise."""
    settings = parity_settings(model, defaults)
    model_id = str(
        settings.get("model_id")
        or Path(str(model.get("model", model.get("path", "")))).stem
    )
    results: list[dict] = []
    try:
        try:
            url, proc = boot_llama(
                model, defaults, args, settings, args.llama_port, llama_flags(model, defaults)
            )
        except (TimeoutError, ValueError) as exc:
            return results, f"{PARITY_SKIP}llama.cpp cannot run this model ({exc})"
        try:
            reference = run_engine_cases(url, model_id, settings, True)
        finally:
            if not args.keep_servers:
                stop_server(proc)

        tolerance: dict[str, dict] = {}
        if args.tolerance:
            url, proc = boot_llama(
                model, defaults, args, settings, args.llama_port - 1, ["-ngl", "0"]
            )
            try:
                second = run_engine_cases(url, model_id, settings, False)
            finally:
                if not args.keep_servers:
                    stop_server(proc)
            for name, ref in reference.items():
                alt = str(second.get(name, {}).get("text", ""))
                shared = common_prefix(ref["text"], alt)
                tolerance[name] = {
                    "stable": ref["text"] == alt,
                    "diverge_at": None if ref["text"] == alt else shared,
                    "text": alt,
                }

        url, proc = boot_hoshino(model, defaults, args, settings)
        try:
            measured = run_engine_cases(url, model_id, settings, True)
        finally:
            if not args.keep_servers:
                stop_server(proc)

        for case in settings["cases"]:
            name = str(case.get("name") or case.get("prompt", ""))[:24]
            entry: dict = {
                "case": name,
                "max_tokens": int(case.get("max_tokens", 24)),
                "error": None,
            }
            ref = reference.get(name)
            got = measured.get(name)
            if ref is None or got is None:
                entry["error"] = "case did not run"
                results.append(entry)
                continue
            entry.update(compare_texts(got, ref))
            entry.update(compare_tokens(got["tokens"], ref["tokens"]))
            bound = tolerance.get(name)
            entry["llama_stable"] = None if bound is None else bound["stable"]
            entry["llama_cpu_diverge_at"] = None if bound is None else bound["diverge_at"]
            entry["llama_cpu_text"] = None if bound is None else bound["text"]
            if not entry["tokens_match"]:
                entry["verdict"] = "TOKENS"
            elif entry["exact"]:
                # An identical greedy completion is a match however much
                # llama's own builds disagree with each other.
                entry["verdict"] = "exact"
            elif bound is not None and bound["diverge_at"] is not None:
                # Diverging no earlier than llama's own two builds do is within
                # this model's numeric resolution, not a defect.
                if entry["diverge_at"] is None or entry["diverge_at"] >= bound["diverge_at"]:
                    entry["verdict"] = "tie"
            # Cross-opinion settles the cases text alone cannot: compare
            # hoshino's probability for llama's token against its own choice. A
            # gap under one nat means hoshino had both continuations near the
            # top and the split is tie-breaking, not a defect.
            cross = entry.get("hoshino_for_llama")
            own = entry.get("hoshino_self")
            ratio = None if cross is None or own is None else cross - own
            entry["log_ratio"] = ratio
            if entry["verdict"] == "BUG" and ratio is not None and ratio >= LOG_RATIO_TIE:
                entry["verdict"] = "tie"
                entry["cross_note"] = "hoshino rates llama's token within one nat"
            results.append(entry)
            conf = entry.get("confidence")
            if entry["verdict"] in ("LENGTH", "exact"):
                status = entry["verdict"]
            else:
                status = f"{entry['verdict']} at {entry['diverge_at']} ({entry['matched']}/{entry['span']} chars"
                status += ")" if conf is None else f", llama lp={conf:.2f})"
            if ratio is not None:
                status += f" log-ratio={ratio:+.2f}"
            print(f"  parity {name}: {status}", file=sys.stderr, flush=True)
    except (ValueError, TimeoutError) as exc:
        return results, str(exc)
    return results, None


def print_parity_table(rows: list[dict], show_text: bool = False) -> None:
    headers = [
        "model",
        "case",
        "verdict",
        "matched",
        "llama lp",
        "log-ratio",
        "first diff",
        "llama self",
    ]
    table = [headers]
    for row in rows:
        for case in row["parity"]:
            if case.get("error"):
                table.append(
                    [row["name"], case["case"], "err", "-", "-", "-", "-", case["error"][:60]]
                )
                continue
            conf = case.get("confidence")
            ratio = case.get("log_ratio")
            stable = case.get("llama_stable")
            if stable is None:
                self_note = "-"
            elif stable:
                self_note = "agrees"
            else:
                self_note = f"differs@{case['llama_cpu_diverge_at']}"
            table.append(
                [
                    row["name"],
                    case["case"],
                    case.get("verdict", "?"),
                    f"{case['matched']}/{case['span']}",
                    "-" if conf is None else f"{conf:.2f}",
                    "-" if ratio is None else f"{ratio:+.2f}",
                    "-" if case.get("exact") else str(case.get("diverge_at")),
                    self_note,
                ]
            )
    if not table[1:]:
        print("no parity cases ran")
        return
    widths = [max(len(line[i]) for line in table) for i in range(len(headers))]
    for i, line in enumerate(table):
        print("  ".join(cell.ljust(widths[j]) for j, cell in enumerate(line)))
        if i == 0:
            print("  ".join("-" * widths[j] for j in range(len(widths))))
    print(
        "\nverdicts: exact = same text; TOKENS = the prompt itself tokenized differently; "
        "LENGTH = one engine stopped where the other kept going; "
        "BUG = diverged where llama's two builds agree and llama was confident; "
        "tie = diverged where llama's own CPU build does too, or where its logprob was flat. "
        "log-ratio = hoshino's logprob for the token llama chose minus its own choice's, in nats; "
        "near 0 means both sat on top of hoshino's distribution"
    )
    if show_text:
        for row in rows:
            for case in row["parity"]:
                if case.get("error") or case.get("exact"):
                    continue
                print(f"\n{row['name']} / {case['case']}:")
                print(f"  hoshino  : {case['hoshino_text']!r}")
                print(f"  llama    : {case['llama_text']!r}")
                if case.get("llama_cpu_text") is not None:
                    print(f"  llama cpu: {case['llama_cpu_text']!r}")
                if case.get("hoshino_for_llama") is not None:
                    print(
                        "  at token "
                        f"{case['cross_index']}: hoshino {case['hoshino_token']!r} "
                        f"(lp {case['hoshino_self']}), llama {case['llama_token']!r} "
                        f"(lp {case['llama_self']}); hoshino rates llama's token "
                        f"{case['hoshino_for_llama']}"
                    )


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
        row = {
            "name": name,
            "status": "skip",
            "hoshino": None,
            "llama": None,
            "hoshino_error": None,
            "llama_error": None,
            "oracle_enabled": False,
            "parity": [],
            "parity_error": None,
        }

        if args.mode in ("bench", "both"):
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

            row.update(
                {
                    "status": status,
                    "hoshino": hoshino_report,
                    "llama": llama_report,
                    "hoshino_error": hoshino_error,
                    "llama_error": llama_error,
                    "oracle_enabled": oracle_enabled,
                }
            )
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

        if args.mode in ("parity", "both"):
            parity_results, parity_error = run_parity(model, defaults, args)
            row["parity"] = parity_results
            row["parity_skip"] = None
            if parity_error and parity_error.startswith(PARITY_SKIP):
                row["parity_skip"] = parity_error[len(PARITY_SKIP) :].strip()
                parity_error = None
            row["parity_error"] = parity_error
            if parity_error:
                print(
                    f"[{idx}/{total}] {name}: parity-error={parity_error}",
                    file=sys.stderr,
                    flush=True,
                )
            elif row["parity_skip"]:
                print(
                    f"[{idx}/{total}] {name}: parity-skipped={row['parity_skip']}",
                    file=sys.stderr,
                    flush=True,
                )

        rows.append(row)

    if args.mode in ("bench", "both"):
        print()
        print_table(rows)
    if args.mode in ("parity", "both"):
        print()
        print_parity_table(rows, show_text=args.show_text)
    for row in rows:
        if row["hoshino_error"]:
            print(f"! {row['name']} hoshino: {row['hoshino_error']}", file=sys.stderr)
        if row["llama_error"] and (row["oracle_enabled"] or args.oracle_only):
            print(f"! {row['name']} llama: {row['llama_error']}", file=sys.stderr)
        if row.get("parity_skip"):
            print(f"- {row['name']} parity: skipped ({row['parity_skip']})", file=sys.stderr)
        if row.get("parity_error"):
            print(f"! {row['name']} parity: {row['parity_error']}", file=sys.stderr)
        for case in row["parity"]:
            if case.get("error"):
                print(f"! {row['name']} parity {case['case']}: {case['error']}", file=sys.stderr)
    bench_failed = any(
        row["hoshino_error"] or (row["oracle_enabled"] and row["llama_error"]) for row in rows
    )
    parity_failed = any(
        row.get("parity_error")
        or any(
            case.get("error") or case.get("verdict") in ("BUG", "TOKENS")
            for case in row["parity"]
        )
        for row in rows
    )
    if args.mode == "bench":
        return 1 if bench_failed else 0
    if args.mode == "parity":
        return 1 if parity_failed else 0
    return 1 if (bench_failed or parity_failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())

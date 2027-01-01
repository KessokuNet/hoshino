set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

build:
    cargo build --release --workspace

# HIP builds run against the patched ROCm 7 backport in /opt/rocm: its hipconfig
# reports a version build.rs cannot map to a `hip_*` cfg, hip-sys finds the
# runtime and the include dir by shelling out to `hipconfig` on PATH, and
# `HOSHINO_DEVICE=rocm` then selects the device.
hip_env := 'PATH="/opt/rocm/bin:$PATH" CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850 HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm'

check-rocm:
    {{hip_env}} cargo check -p hoshino-cli --features rocm

build-rocm:
    {{hip_env}} cargo build --release -p hoshino-cli --features rocm

bench-prefill-rocm *args:
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the GGUF" >&2; exit 1; }
    {{hip_env}} HOSHINO_DEVICE=rocm MODEL_PATH="$MODEL_PATH" \
        cargo bench -p hoshino-core --features rocm --bench prefill_e2e -- {{args}}

test:
    cargo test --workspace

test-num:
    cargo test -p hoshino-num

test-text:
    cargo test -p hoshino-text -p hoshino-chat

test-kernels:
    cargo test -p hoshino-kernels

lint:
    cargo clippy --workspace --all-targets -- -D warnings

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

bench-kernels:
    cargo bench -p hoshino-kernels --bench prefillbench

bench-prefill *args:
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the EQ1 GGUF" >&2; exit 1; }
    MODEL_PATH="$MODEL_PATH" cargo bench -p hoshino-core --bench prefill_e2e -- {{args}}

bench-decode *args:
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the GGUF" >&2; exit 1; }
    MODEL_PATH="$MODEL_PATH" cargo bench -p hoshino-core --bench decode_e2e -- {{args}}

profile-decode seconds="10":
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the GGUF" >&2; exit 1; }
    MODEL_PATH="$MODEL_PATH" RUST_LOG="${RUST_LOG:-hoshino_core=trace}" cargo bench -p hoshino-core --bench decode_e2e -- --profile-time {{seconds}}

profile-prefill seconds="10":
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the EQ1 GGUF" >&2; exit 1; }
    MODEL_PATH="$MODEL_PATH" RUST_LOG="${RUST_LOG:-hoshino_core=debug}" cargo bench -p hoshino-core --bench prefill_e2e -- --profile-time {{seconds}}

# Span-tree flamegraph of one prefill run: writes folded stacks and a chrome
# trace, then renders SVG when inferno-flamegraph is installed.
flamegraph out="prefill" scope="prefill":
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the GGUF" >&2; exit 1; }
    MODEL_PATH="$MODEL_PATH" HOSHINO_FLAMEGRAPH="{{out}}" cargo bench -p hoshino-core --bench {{scope}}_e2e
    command -v inferno-flamegraph >/dev/null && \
        inferno-flamegraph --colors hot --minwidth 0.1 "{{out}}.folded" > "{{out}}.svg" && \
        echo "wrote {{out}}.svg" || \
        echo "inferno-flamegraph not installed; open {{out}}.json in Perfetto or chrome://tracing"

# One warmup + timed prefill/decode generation, printing the JSON report.
bench-one *args:
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the GGUF" >&2; exit 1; }
    cargo run --release -q -p hoshino-cli -- generate \
        --model "$MODEL_PATH" \
        --context "${CONTEXT:-512}" \
        --max-tokens "${MAX_TOKENS:-8}" \
        ${WARMUP:+--warmup} \
        {{args}} \
        "${PROMPT:-The quick brown fox jumps over the lazy dog while the morning sun rises over the quiet valley and the river carries the cold water toward the distant sea. }"

# Same workload through the llama.cpp CLI oracle.
bench-llama *args:
    test -n "${MODEL_PATH:-}" || { echo "set MODEL_PATH to the GGUF" >&2; exit 1; }
    command -v llama >/dev/null || { echo "llama (llama.cpp) not found in PATH" >&2; exit 1; }
    llama cli -m "$MODEL_PATH" \
        -p "${PROMPT:-The quick brown fox jumps over the lazy dog while the morning sun rises over the quiet valley and the river carries the cold water toward the distant sea. }" \
        -n "${MAX_TOKENS:-8}" \
        -c "${CONTEXT:-512}" \
        -st --simple-io --no-display-prompt --show-timings \
        ${LLAMA_ARGS:-} {{args}}

# Run the YAML model matrix (hoshino + llama.cpp oracle).
bench-matrix *args:
    python scripts/bench_matrix.py {{args}}

# Greedy behaviour parity against llama.cpp, per model in the matrix.
parity *args:
    python scripts/bench_matrix.py --mode parity {{args}}

# Tok/s table and parity tests in one pass.
bench-parity *args:
    python scripts/bench_matrix.py --mode both {{args}}

run prompt:
    cargo run --release -p hoshino-cli -- generate "{{prompt}}"

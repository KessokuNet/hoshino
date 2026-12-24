# Spec Delta

## Purpose

Resolves the Milestone 1 quantized model and its tokenizer from the configured Hugging Face cache so inference can start without copying multi-gigabyte weights onto the failing boot disk.

## ADDED Requirements

### Requirement: Model resolves from the Hugging Face cache

The system SHALL accept either a repository/file pair resolved under `HF_HUB_CACHE` or an explicit GGUF file path rooted in that cache, and SHALL reject paths outside it. The default repo/file is `unsloth/Qwen3.5-4B-GGUF` / `Qwen3.5-4B-Q4_K_M.gguf`.

#### Scenario: Cached file is used

- **WHEN** the operator runs the CLI with no model flag and the Q4_K_M GGUF is present under `/mnt/scratch/hf/hub`
- **THEN** the CLI opens that file and loads its tensors without copying or downloading anything

#### Scenario: Explicit in-cache path

- **WHEN** the operator passes `--model /mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **THEN** the CLI loads that file directly

#### Scenario: Path outside the cache

- **WHEN** the operator passes a GGUF path under `~/models`, `/mnt/scratch/models`, or the boot SSD
- **THEN** the CLI exits with a diagnostic naming `HF_HUB_CACHE` and creates no file

### Requirement: Unsupported model files fail before device setup

The system SHALL validate that the GGUF metadata describes a supported architecture and Q4_K_M tensors, and SHALL report an actionable error before allocating Vulkan buffers for any other quantization or architecture.

#### Scenario: Supported Q4_K_M file

- **WHEN** the resolved GGUF contains Qwen3.5 tensors in Q4_K_M blocks
- **THEN** loading proceeds to tokenizer and device initialization

#### Scenario: Wrong quantization

- **WHEN** the resolved GGUF uses a quantization other than Q4_K_M
- **THEN** the CLI exits with the observed quantization in the error and no Vulkan buffers are allocated

### Requirement: Tokenizer data comes from the model artifact

The system SHALL obtain prompt-token and merge/vocabulary data from the GGUF metadata or its paired Hugging Face repo file, without requiring a separate manually installed tokenizer directory.

#### Scenario: Tokenizer encoded in GGUF

- **WHEN** the GGUF contains the full tokenizer arrays
- **THEN** prompt encoding succeeds with those arrays and no external tokenizer path is required

#### Scenario: Tokenizer arrays truncated or absent

- **WHEN** the GGUF tokenizer arrays are incomplete
- **THEN** the CLI exits with an error that names the missing tokenizer data rather than encoding with a partial vocabulary

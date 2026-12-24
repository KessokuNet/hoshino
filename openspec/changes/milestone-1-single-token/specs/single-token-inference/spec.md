# Spec Delta

## Purpose

Turns one prompt into exactly one observable token through a single forward path so correctness can be checked against llama.cpp before any conversational layer exists.

## ADDED Requirements

### Requirement: One CLI invocation emits one token

The system SHALL provide a non-interactive CLI that accepts a prompt, performs tokenization, one forward pass, and sampling, then emits exactly one generated token and exits. It SHALL NOT start a listener or enter a chat loop.

#### Scenario: Single-token run

- **WHEN** the operator invokes the CLI with a prompt and a context length
- **THEN** the process prints one sampled token and terminates without binding a socket

#### Scenario: Second token requested

- **WHEN** the operator wants another token
- **THEN** a new CLI invocation is required; the first process does not continue generating

### Requirement: Next token matches llama.cpp

The system SHALL produce the same next token as llama.cpp on kikuri for an identical prompt, model file, and greedy sampling choice.

#### Scenario: Parity prompt

- **WHEN** the same prompt and Q4_K_M weights are run through llama.cpp and through this CLI with greedy sampling
- **THEN** both emit the same next token and the CLI reports the token id used for comparison

#### Scenario: Parity mismatch

- **WHEN** the tokens differ
- **THEN** the run is marked failed and the report includes both token ids and token strings

### Requirement: Inference runs without ROCm or a desktop session

The system SHALL complete the forward path on the RX 580 using Vulkan only, with no ROCm/HIP runtime, Python interpreter, desktop login, or window system.

#### Scenario: Headless greeter-state run

- **WHEN** the CLI is started from a systemd service while no graphical session is active
- **THEN** it loads the model, emits one token, and exits successfully

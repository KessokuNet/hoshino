# Spec Delta

## Purpose

Keeps one-token inference inside the RX 580's 8 GB budget and the driver's tolerance by fixing the work shapes upfront and by making timing, memory, and driver-health results observable without a desktop session.

## ADDED Requirements

### Requirement: Device buffers are allocated once at initialization

The system SHALL allocate all device and staging buffers from one declared byte budget before the first token is processed, and SHALL NOT allocate, grow, or free buffers on the token path.

#### Scenario: Budget accepted at startup

- **WHEN** the CLI starts with a byte budget and a maximum context length
- **THEN** all buffers required for that context are allocated before tokenization and the reported high-water mark stays within the budget

#### Scenario: Larger context requested

- **WHEN** the requested context exceeds the declared budget
- **THEN** startup fails with the required and available byte counts instead of retrying with a partial allocation

### Requirement: Prefill is chunked and transfers are staged

The system SHALL process prefill in chunks of at most 256 tokens and SHALL move data to and from the device only through preallocated staging buffers. It SHALL NOT use pinned-in-place transfer buffers or host readbacks inside the token loop.

#### Scenario: Two-kiloken prefill

- **WHEN** a 2k context prompt is submitted
- **THEN** prefill runs as successive 256-token chunks through the same staging buffers and no new host or device allocation appears during those chunks

#### Scenario: Hot-loop readback

- **WHEN** the token path runs
- **THEN** logits and intermediate states are never copied to the host; only the final sampled token id is copied back once, after the last kernel has finished

### Requirement: Kernel warmup precedes timing

The system SHALL execute every kernel used on the measured path at least once before recording timings, and SHALL report timings only from the warmed path.

#### Scenario: Measured prefill

- **WHEN** the measurement report is produced
- **THEN** all kernels on that path have been warmed and the reported prefill time excludes warmup iterations

### Requirement: Measurement report covers the milestone metrics

The system SHALL report prefill time in milliseconds at context lengths 512, 1024, and 2048, peak VRAM attributable to the run, and the tail of `dmesg` covering the run.

#### Scenario: Complete report

- **WHEN** the three measurement runs finish
- **THEN** a single report contains all three prefill timings, the peak VRAM number, and a `dmesg` tail with no ring timeout messages

#### Scenario: Driver ring timeout

- **WHEN** the captured `dmesg` tail contains a ring timeout
- **THEN** the report marks the run failed and includes the offending lines

### Requirement: Logging and process limits are service-safe

The system SHALL write logs only to the journal, SHALL NOT create `/tmp/*.log` files, and SHALL run under a systemd unit with an explicit `MemoryMax` cap.

#### Scenario: Service run

- **WHEN** the unit is started with no desktop session present
- **THEN** all diagnostics appear in the journal, no log file is created under `/tmp`, and the unit enforces its configured `MemoryMax`

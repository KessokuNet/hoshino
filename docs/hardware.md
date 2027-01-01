# Hardware

hoshino targets GCN-class cards without packed FP16 math. Two things about the
machine decide how fast it runs: how much VRAM the card has, and how much of
that VRAM the CPU is allowed to address.

## The BAR window

Expert banks are mmap'd host memory, and a prefill stages them into a device
slab batch by batch — about 4.3 GB for a 241-token Qwen4-35B prompt. That copy
goes through a window the CPU can address, and by default on these cards the
window is a fraction of the card's memory.

With the window smaller than the allocation, wgpu cannot treat VRAM as
host-visible and copies through a staging buffer: one extra memcpy and a
256 MiB bounce region. With a window covering the whole card, the driver marks
the device-local heap `HOST_VISIBLE` and the write lands in VRAM directly. No
hoshino code changes; the upload path already asks for a mapped write and takes
whatever the backend offers.

## Enabling large BAR

Firmware normally exposes 256 MiB and no more. Getting the full card takes two
settings, both of which are hacks in the sense that no vendor tool will do it
for you:

1. **Above 4G Decoding** in the firmware setup. Without it the platform cannot
   place a 4 GiB or larger aperture.
2. **`amdgpu.rebar=1`** on the kernel command line. The driver's parameter is
   `-1` auto, `0` disable, `1` enable; auto often decides against it on GCN.

Verify what the platform actually did:

```bash
lspci -vv -s <bdf>            # BAR 0 size, and the Resizable BAR capability mask
```

The size mask lists what the VBIOS offers. A card whose mask stops at 256 MiB
cannot be helped, and the limit is per VBIOS rather than per GPU model — two
cards of the same board can differ.

For a test without rebooting, or to check a mask by trial, the kernel exposes a
resize knob on devices that advertise the capability:

```bash
ls /sys/bus/pci/devices/<bdf>/resource0_resize
echo 8589934592 | sudo tee /sys/bus/pci/devices/<bdf>/resource0_resize
```

An unsupported size returns `EINVAL`. The GPU must not be in use, and the
setting does not survive a reboot unless the two settings above are in place.

## What large BAR does not fix

PCIe read bandwidth. Uploads get cheaper because a copy disappears; the wire
stays the same, so weights that live in host memory stay slow to read. A
2048x2048x64 GEMM against VRAM-resident weights ran at 378.6 GFLOP/s in this
repo's measurement; the same weights imported from host memory as a
zero-copy buffer ran at 22.5 GFLOP/s, which is what ~0.7 GB/s of host reads
costs. Tiering therefore has to keep hot experts resident in VRAM and upload
the rest, not stream them from page cache during the GEMM.

That measurement is also why zero-copy host-mapped experts are not a feature
here: they are correct under `VK_EXT_external_memory_host`, and slower by an
order of magnitude than staging once per prefill.

## The ROCm backport

There are two drivers in play: the one hoshino normally runs on, Vulkan through
wgpu, and HIP, which the asm path needs because SPIR-V cannot express a GCN
instruction. HIP on this card comes from a backport,
[Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803), installed at
`/opt/rocm`; the justfile's `hip_env` points at it.

AMD stopped building gfx803 after ROCm 6.0, and 7 and newer reject the card when
HSA creates the agent. The backport rebuilds the stack from source and carries
the patches that make Polaris work: ROCr and the CLR runtime, comgr, and the
AMDGPU code generator itself. That last one matters here, because the compiler
hiprtc JITs through is not stock LLVM, so what it selects for a given pattern is
the backport's behaviour rather than upstream's.

Three of its `patches/llvm/` change what kernel code has to be written at all:

- `gfx8-mad24-shared-sdwa-extract.patch` restores `v_mad_i32_i24` selection on
  gfx8 when the operand is a byte or halfword extract shared by several
  multiplies. Upstream commit `797fc5dde02d` prefers an SDWA multiply plus a
  separate add there, which is right only when the extract has one reader; in a
  quantized dot product every nibble feeds four column groups, so the switch
  gains one instruction per product, overruns the 128 VGPRs and spills.
- `gfx8-dynamic-lds-align.patch` aligns dynamic LDS to 16 bytes. Stock 10.2
  reads 5.96e-05 out of a fp16 kernel that stores scratch through a non-inlined
  function, which is the shape of a shared-memory GEMM.
- `gfx8-half-cast-cost.patch` prices 16-bit truncation and bitcast as the
  hardware runs them, so the cost model stops choosing a widening path.

`patches/llvm/check-codegen.sh` runs those probes without a card, which is how a
pattern can be checked for `v_mad_i32_i24` selection before writing asm for it.
The repository publishes container images; nothing is built locally unless a
patch changes.

Polaris has no integer dot product. `v_dot4_i32_i8` arrives with gfx906, so the
dp4a that makes q4/q5 quantized matmul cheap on later cards does not exist here.
What gfx803 does have is `v_mad_i32_i24` at full rate, and two int8 products fit
one 24-bit multiply: a weight pair packs as `(w0 << 0) | (w1 << 16)` and a single
`v_mad_i32_i24` accumulates both against the same activation. The low field holds
while 16 terms of `|w| <= 15` and `|x| <= 127` stay under 32767, so a chain flushes
every 16 terms. Both fields are biased by 16 first, because a negative byte would
otherwise sign-extend out of its 16-bit slot; the bias comes back out of each
field at the flush. `crates/hoshino-kernels/src/gcn.rs` wraps the instructions and
`examples/iq3s_asm_check.rs` proves the packing against an i64 oracle.

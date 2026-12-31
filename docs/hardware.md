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

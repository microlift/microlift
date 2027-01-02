# Optimization

Everything here is controlled through `LifterConfig`.

## Dead flag elimination

`eliminate_dead_flags` (off by default) removes flag computations nothing observes. Every handler still emits its flag math; frontends report each value they assign to a flag with `record_flag_value`, and once the function is sealed and synced, `core/flags.rs` deletes the pure computations feeding those values that no retained instruction reads. Loads, stores, calls and traps always stay. A frontend that forgets to record a value only loses optimization, never correctness.

The pass works on the IR actually emitted, so it needs no per-instruction flag table. `flag_live` always returns true, and `GuestArch::flag_effects` (with `arch/x86_64/flag_effects.rs` and `tools/derive-flag-free.py`) is metadata for callers inspecting instructions that elimination does not consult. See [dead-flag-elimination.md](dead-flag-elimination.md) for why it replaced the earlier decode-time liveness analysis.

## Always-on flag and branch shaping

These need no configuration and change no architectural result.

* **Condition fusion.** The last instruction to write every condition flag (`SUB`/`CMP`/`NEG`, `ADD`, `INC`/`DEC`, the logical ops, shifts with an immediate count) records what it computed them from. A `Jcc`, `SETcc` or `CMOVcc` in the same block then compares those operands directly (`cmp; jl` lowers to `cmp; b.lt`) instead of recombining flag bytes. The flags are still written; they die unless something else reads them.
* **Zeroing idioms.** `xor r, r`, `sub r, r`, `pxor`/`xorps`/`xorpd x, x` do not read their register.
* **Immediate shift counts.** The flag update is decided while lifting, so the old flags are not read.
* **Edge blocks.** Arguments on one edge of a conditional branch are computed on that edge, so a loop pays for flags only on the exit that syncs them.

## Register-context traffic

Regions load and store the whole register file at entry and exits. Two independent mechanisms cut that:

* **Alias regions.** Each context field gets its own alias region so Cranelift's alias analysis can forward exit stores to entry loads. Only active at `opt_level >= speed`.
* **Lazy register sync** (`lazy_register_sync`, on). A register never written in the region gets no sync stores and no entry load.

The lazy-sync contract: a fast import must not touch the `RegisterContext`. Use a bridge or slow import for that. `BridgeEffects { reads, writes }` narrows the sync around a bridge and is unrelated to the prune.

## Vectors

`use_vector_xmm` keeps XMM registers as native `I64X2` variables instead of scalar lo/hi pairs. It is a large performance switch and should be on for any SIMD-capable target. SSE fast paths in `sse_vec.rs` sit over the scalar expansion, which stays authoritative and is checked by `sse_vec_equiv_tests.rs`.

## Target settings

`LifterConfig` holds what every target shares. `LifterConfig::target` is a `TargetConfig` (`src/target/`) with what only one host architecture has:

| `TargetConfig` | Settings |
| --- | --- |
| `Generic` (default) | None: portable code. |
| `X86_64(X86_64Config)` | `specialization` |
| `Aarch64(Aarch64Config)` | `specialization`, and `tso`: how [`total_store_order`](#memory-ordering) is kept |

`TargetConfig::for_isa()` turns on everything an ISA is known to support, `::for_triple()` and `::host()` all that needs no ISA flag. A `Specialization` converts into the target it is for, with that target's other settings at their defaults.

## Target specialization

A `Specialization` is a `SpecTarget` plus a set of `Spec`s. It is part of [`LifterConfig::target`](#target-settings). Build it target-first with `Specialization::host()` or `::for_triple()`. The target gate is authoritative: unsupported specs stay inert.

* Vector specs need `use_vector_xmm`.
* `IntegerOverflowFlags` needs `eliminate_dead_flags`.
* `SpinLoopHint` needs nothing.
* `PackedSimd`, `HostNaN` and `LoadStorePair` are for the [AArch64 guest](aarch64.md#register-and-fp-options) on an AArch64 host. The last two do not need `use_vector_xmm`.

A specialization may not change a single result bit. `specialize_tests` and the Unicorn oracle enforce this.

## Atomic 128-bit operations

`LifterConfig::atomic128` applies to x86-64 CMPXCHG16B and AArch64 CASP with X registers.

| Mode | Behavior |
| --- | --- |
| `Emulated` (default) | Portable, not atomic. |
| `Native` | `lock cmpxchg16b` on x86-64, `caspal` on AArch64 with LSE or an exclusive loop without LSE. |
| `Interpret` | Portable and concurrency-safe, through the interpreter callback. |

## Memory ordering

`total_store_order` (off by default) orders guest memory accesses so a weakly ordered host keeps x86 total store order (`core/tso.rs`). A fence goes before an access whenever an earlier one since the last fence forms a pair x86 keeps ordered (load-load, load-store, store-store); a load after only stores gets none. Only accesses in the guest-memory alias region count. Multithreaded guests need it on AArch64; an x86-64 host is already TSO and would only pay for the fences.

Fences alone are what every target gets. `Aarch64Config::tso` adds cheaper forms (`target/aarch64/tso.rs`), all off in `TsoConfig::default()`:

| `TsoConfig` | Effect |
| --- | --- |
| `ordered_accesses` | Load-acquire and store-release where they cost less than barriers. Little-endian only. |
| `atomic_pairs` | Loops that copy 16-byte vectors store them with an `STP` when aligned, which FEAT_LSE2 makes single-copy atomic. |
| `host_orders_loads` | Pinned regions assume that no load is pending and leave none. **The host must run `DMB ISHLD` before every entry**; `for_isa()` never sets this. |

## NaN generation

`generated_nan`: `X86Exact` (default) emits the x86 indefinite-NaN fixup for NaNs the lifter generates. `HostDefault` skips it. With FEAT_AFP, or under `NativeMxcsr`, the host generates x86's NaNs, so there is no fixup to skip.

## Unsafe opt-ins

`LifterConfig::optimizations` holds explicit, off-by-default opt-ins. Each trades guest-visible exactness for speed and is only sound for guests that do not depend on the behavior removed.

| Optimization | Removes | Safe only if the guest |
| --- | --- | --- |
| `UnsafeImpreciseNaN` | The fixup giving *generated* SSE NaNs their guest bit pattern. | Never inspects the sign or payload of a NaN it just generated. |
| `UnsafeImpreciseDivisionExceptions` | `DIV`/`IDIV` #DE guards and fault blocks. | Never performs an invalid division. |

Two more act on the host rather than the guest, under a native [floating-point environment](floating-point.md) only. They are unsafe because code outside the guest runs in modes it did not ask for.

| Optimization | Leaves behind | Safe only if the host |
| --- | --- | --- |
| `UnsafeSkipMxcsrReset` | The guest's rounding mode, flush modes and exception flags, on exits and inline host calls. | Tolerates, or wants, the guest's rounding in its own arithmetic. |
| `UnsafeSkipAfpReset` | FEAT_AFP's `AH` and `NEP`. | Does not rely on scalar operations zeroing the upper elements of a vector register, or on AArch64's NaNs and minimum. |

## Measuring

`examples/opt_probe.rs` lifts hex-encoded x86-64 bytes with `AddressMode::Direct` and `use_vector_xmm`, compiles them for the host at `opt_level = speed`, and prints the host code size and the lift and compile times. A second argument repeats the bytes that many times, to measure how lift and compile time scale. `FP=1` lifts for the host's floating-point environment.

```sh
cargo run --release --example opt_probe -- 31c0c3       # xor eax, eax; ret
IR=1 ASM=1 cargo run --release --example opt_probe -- 85ff7402ffc0c3 2048
```

`IR=1` prints the Cranelift IR, `ASM=1` the host code, and `DFE=1` turns on `eliminate_dead_flags`. `examples/glue_dump.rs` prints the host code for a small function lifted with pinned block links (`CELLS=1` adds link cells, `TSO=1` turns on `total_store_order`).

`tests/lift_shape_tests.rs` pins the IR shapes the always-on shaping above produces, such as fused branch compares and no register loads for zeroing idioms.

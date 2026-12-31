# Floating-point environment

For an [AArch64 guest](aarch64.md#register-and-fp-options), use native mode with `afp: false` on an AArch64 host. The guest has separate FPCR and FPSR fields. Lifting it for any other native mode is refused, because x86's NaN rules are not its own. The MXCSR mappings below apply to x86-64 guests.

`LifterConfig::fp_environment` decides who provides `MXCSR`'s rounding mode, flush modes and exception flags for SSE.

| `FpEnvironment` | Guest arithmetic | `MXCSR` |
| --- | --- | --- |
| `Emulated` (default) | Runs in whatever environment the host has. | `RC` applies to conversions and `ROUND*` only; `FTZ`, `DAZ` and the flags do nothing. |
| `Native { afp: false }` | Runs with the guest's modes in `FPCR`. Any AArch64 host. | Honored, with the gaps below. |
| `Native { afp: true }` | Also sets `FPCR.AH` and `FPCR.NEP` (FEAT_AFP), which give the host x86's NaNs, `MINSD`/`MAXSD`, denormal handling and scalar merges. | Honored. |
| `NativeMxcsr` | Runs with the guest's modes in the host's own `MXCSR`. Any x86-64 host with SSE4.1. | Honored. |

Exceptions are recorded, never trapped, even when unmasked. x87 has its own control and status words and is unaffected.

## x87 software arithmetic

The x87 stack holds eight 80-bit registers. Each register has a 64-bit significand with an explicit integer bit and a 16-bit sign and exponent. When seeding a `RegisterContext`, put `ST(i)` in physical slot `(fpu_top + i) & 7` and set that slot's bit in `fpu_tag`. An unset bit means empty even when the register still holds data. `FXSAVE` can observe that data.

Microlift forwards stack values within a block, following the virtual stack approach in FEX's `x87StackOptimizationPass.cpp`. Physical writes stay visible in the context for exits, callbacks and fault recovery. A new block or a context reload discards the cached values.

`FADD`, `FSUB`, `FMUL`, `FDIV`, their reverse, integer and popping forms, and `FSQRT` use integer IR. The precision control field selects 24, 53 or 64 significand bits with the extended exponent range. The rounding control field selects nearest even, down, up or toward zero. Precision reduction and gradual underflow share a single rounding step. Division uses two base-2^32 quotient digits. Square root refines an integer estimate with Newton steps. Both correct the estimate against the full remainder before rounding.

The public `emit_f80_*` arithmetic builders use the reset control word and return the value alone. The lifted instruction supplies the live control word to the same implementation. Outlined arithmetic helpers use the `_cw` suffix and pack status above the 16-bit sign and exponent in the second return register. Rebuild previously compiled guest images to pick up these changes.

Floating-point stores round directly to binary32 or binary64. Integer stores check the rounded value against the signed destination range and return that width's integer indefinite on invalid conversion. `FISTTP` always truncates. `FRNDINT` keeps the sign of zero. The seven [constant loads](https://intel.github.io/SDM/instruction/FLD1-FLDL2T-FLDL2E-FLDPI-FLDLG2-FLDLN2-FLDZ.html) follow rounding control without raising the precision exception.

`FPREM` and `FPREM1` are exact and ignore precision control. They differ in rounding the quotient toward zero or to nearest even. A step finishes when the exponents differ by less than 64, and reports quotient bits 2, 1 and 0 in C0, C3 and C1. Otherwise it sets C2 alone and retires 32 plus the difference modulo 32 quotient bits, truncated in both. The architecture allows any count from 32 to 63.

`FSCALE` rounds only when the result leaves the exponent range. `FBLD` does not check its digits: a nibble above nine counts as its value, where the architecture leaves the result undefined.

`FNSAVE` and `FXSAVE` store the registers in stack order, and `FRSTOR` and `FXRSTOR` reload them against the restored `TOP`. `FXRSTOR` drops reserved `MXCSR` bits, as `LDMXCSR` does, instead of raising `#GP`.

### x87 accuracy boundaries

* Basic operations record sticky exception bits and report magnitude increments through C1. The implementation produces masked results. Unmasking exceptions does not suppress writeback or deliver deferred `#MF` on `WAIT`.
* `FSIN`, `FCOS`, `FSINCOS`, `FPTAN`, `FPATAN`, `FYL2X`, `FYL2XP1` and `F2XM1` use fixed-point approximations. They apply guest rounding to the final extended-precision result. Intermediate approximations can still affect low bits and exception status. Trigonometric range reduction uses more bits of pi than x87 hardware. Tangent divides a rounded sine by a rounded cosine, with a separate correction for tiny arguments.
* `FYL2XP1` is architecturally undefined unless `|x| <= 1 - sqrt(1/2)`. Outside that range it computes `y * log2(x + 1)` and treats `x + 1` as `FYL2X` treats its operand.
* Saved environments omit the last opcode and instruction and data pointers.

### Checking x87 changes

Run `cargo test --release --features testkit --test x87_precision_tests` for differential arithmetic and status tests. The testkit's Unicorn comparison does not cover the x87 register stack. The tests compare raw register pairs against APFloat and use integer square roots and remainders for `FSQRT`. For an independent check at reduced precision, FEX's bundled SoftFloat uses `roundingPrecision` values 32, 64 and 80 for 24, 53 and 64 significand bits respectively.

Run `cargo run --release --features testkit --example x87_probe` for JIT time, median warm time per repeated sequence and raw results. The exchange sequence contains two exchanges. The load/add/pop sequence is an 80-bit load followed by a popping add.

For a mixed workload, FEX revision `77f89219b` has a 32-bit sequence in `unittests/InstructionCountCI/FlagM/x87-HalfLife.json`. To run it in Microlift, take the instructions in `Block1` from the first `fld` through `fucomi`, widen the address registers to 64 bits and reserve 48 bytes of stack space around the sequence. Pass pointers to three arrays of three floats in RCX, RDX and RAX. Restore RSP before returning. Reset TOP, tags and status before each run and compare all three live 80-bit results and the status word across builds.

## Setting it up

The lift and the ISA must agree. Compiling refuses a mismatch.

```rust
let environment = FpEnvironment::host();              // or for_isa(isa)
environment.configure(&mut flags);                    // shared settings
isa_settings.extend(environment.isa_settings());      // ISA settings
config.fp_environment = environment;
```

Configure only the ISA that compiles guest regions. Host code Microlift compiles for you, such as a host-to-guest thunk, runs in the host's environment, so an ISA with `use_afp` is wrong for it and is refused.

`preserve_fp_environment` is what makes this sound. It stops Cranelift folding, merging, deleting or moving floating-point operations whose rounding or exceptions can be observed.

## Where the environment is switched

`FPCR` and `FPSR` below stand for the control bits and the flag bits of `MXCSR` on an x86-64 host.

* Entry and exit of guest code. The host's `FPCR` and `FPSR` are restored exactly.
* Around an inline host call. A fast import, or a bridge whose effects leave out `RegMask::fp_environment`, switches only the modes; an exception it raises becomes the guest's. Other bridges and callbacks also see and may change `mxcsr`.
* `LDMXCSR`. `FXRSTOR` is not lifted; the interpreter callback that runs it may change `mxcsr` like any other.

A link between regions switches nothing. A register is never written with the value it already holds, so without FEAT_AFP a guest that keeps the default modes pays only for reads.

## Signal handlers

A handler that interrupts guest code inherits the guest's modes, because the kernel need not reset `FPCR` (macOS does not). A host that takes signals during guest code must, in the handler:

1. Load `FPCR` from the context's `host_fp_control` before running host code.
2. Merge the interrupted `FPSR` into the guest's flags with `X86_64::fp_environment(environment)` and its `guest_flags(fpsr)` if it is going to show the guest's `mxcsr` to anyone.

Returning from the handler restores the interrupted registers.

## Skipping the resets

Both are opt-ins on `LifterConfig::optimizations`, and do nothing under `Emulated`.

* `UnsafeSkipMxcsrReset` leaves the guest's rounding mode, flush modes and flags in place on exits and host calls. A host `libm` then rounds as the guest asked, but so does everything else the host runs on that thread.
* `UnsafeSkipAfpReset` leaves `AH` and `NEP` in place. Host scalar operations then keep the upper elements of vector registers.

Each covers only its own modes, so an inline host call writes `FPCR` unless both are skipped or the other's modes already match the host's.

## Cost

Measured on an Apple M4, in nanoseconds per operation, with `UnsafeImpreciseNaN` off (and on, where it matters):

| | `Emulated` | `Native` | `Native` with FEAT_AFP | FEAT_AFP, both resets skipped |
| --- | --- | --- | --- | --- |
| Entry and exit | 8.3 | 13.4 | 38.2 | 10.5 |
| Inline host call | 0.9 | 1.4 | 17.9 | 0.9 |
| Dependent `ADDSD` | 4.3 (1.1) | 4.3 (1.1) | 0.5 (0.5) | 0.5 (0.5) |
| Dependent `ADDPS`, `MULPS` | 6.2 (1.4) | 6.2 (1.4) | 1.3 (1.3) | 1.4 (1.3) |
| Dependent `MINSD` | 0.9 | 3.9 | 0.5 | 0.5 |
| `STMXCSR` | 0.5 | 5.4 | 5.4 | 5.3 |

Changing `FPCR` costs about 8 ns. FEAT_AFP therefore pays off for guests that spend their time in SSE arithmetic, and can lose for one that calls small host functions constantly. Measure before choosing it.

## Accuracy

Compared with Rosetta 2 over 2.5 million cases of SSE arithmetic, comparison and conversion in every rounding and flush mode, FEAT_AFP gives the same values in all of them. The flags differ in one place: Rosetta raises `DE` for a scalar `CMPUNORD`/`CMPORD` of a denormal and a NaN, where the SDM ranks the NaN first.

`NativeMxcsr` runs the guest's own instructions, so values and flags are the processor's. `fp_environment_tests` compares the two on an x86-64 host. It has only been run under Rosetta 2.

On AArch64 without FEAT_AFP:

* `DE` is never raised.
* `FTZ` and `DAZ` share one mode, so setting either acts as both.
* `UE` is raised for a result that rounds up to the smallest normal number.
* Of a quiet and a signaling NaN, the signaling one is propagated.

On AArch64 without `Spec::FpToInt` (FEAT_FRINTTS), converting an out-of-range double that is not integral also raises `PE`. The exception of a `CMPPS`-family compare is lost when nothing reads its mask.

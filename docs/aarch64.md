# AArch64 guest

Use `lift_to_code::<Aarch64>` with little-endian A64 bytes and enter the translation with an
`Aarch64RegisterContext`. The [leaf-call example](../examples/aarch64_links.rs) builds two
regions and runs the same loop with host lookup, table probes and pinned links.

The guest context has grown. Rebuild hosts that allocate it across an FFI boundary and
regenerate cached translations when changing the context or link ABI. The existing X and V
register offsets are unchanged. Keep the code cache and per-thread link storage alive while
the context can enter linked code. All linked regions must agree on the guest, link ABI and
floating-point environment.

## Coverage

The frontend targets user-mode code. The following are supported families, with individual
encodings covered by the [integer](../tests/aarch64_decode_execution_tests.rs) and
[SIMD](../tests/aarch64_simd_tests.rs) tests.

| Area | Implemented operations |
| --- | --- |
| Integer and control | W/X arithmetic with carry, logical and bitfield operations, shifts, multiply and divide, conditional selects and compares, branches, calls, returns and SVC |
| Memory | Integer and SIMD loads and stores, pairs, literals, indexing and writeback, LD1 through LD4 and ST1 through ST4 including lane forms, replicate loads |
| Ordering | Acquire loads, release stores, LDAPUR and STLUR forms, scalar exclusives, CLREX, DMB and DSB fences, scalar and paired LSE compare-and-swap, exchange, add, bit operations and signed or unsigned min/max |
| Advanced SIMD | Moves, lane insertion and extraction, logical selects, integer arithmetic and comparison, widening and narrowing, multiply-accumulate, dot products, immediate and register shifts, reductions, permutes, reversals and TBL/TBX byte lookups |
| Saturation | Signed, unsigned and mixed adds, subtracts, absolute value, negate, shifts, narrowing conversions, doubling multiplies and multiply-accumulates, including indexed and rounded forms |
| Floating point | Single and double arithmetic, extended multiply including indexed forms, square root, min/max including the number forms, absolute difference, fused multiply-add, comparisons to flags and to masks, conditional select and compare, rounding to integral, integer and fixed-point conversions in every rounding direction, precision changes |
| Reciprocals | Scalar and vector single and double FRECPE, FRECPS, FRSQRTE and FRSQRTS, scalar FRECPX, unsigned word URECPE and URSQRTE |
| Cryptography | AES, SHA-1, SHA-256, SHA-512, SHA-3, 64-bit PMULL, CRC32 and CRC32C |
| Pointer authentication | Signing, authenticating, stripping and the combined branches, returns and loads, with every key disabled |
| State | NZCV, TPIDR_EL0, TPIDRRO_EL0, FPCR and FPSR, register snapshots for fault recovery |

Cranelift atomics use stronger sequentially consistent ordering on naturally aligned ordinary
memory. [CASP, CASPA, CASPL and CASPAL](https://www.scs.stanford.edu/~zyedidia/arm64/casp.html)
on W registers use a single 64-bit atomic operation. X pairs follow
[`LifterConfig::atomic128`](optimization.md#atomic-128-bit-operations). **The default
`Emulated` mode is not atomic.** For concurrent guests, use `Native` on a supported
target or `Interpret` with an interpreter callback that implements atomic pair CAS.

[LDXR](https://www.scs.stanford.edu/~zyedidia/arm64/ldxr.html) and LDAXR reserve the
address, width and value in the guest context. [STXR](https://www.scs.stanford.edu/~zyedidia/arm64/stxr.html)
and STLXR consume the reservation and write zero on success or one on failure. All four
support byte, halfword, word and doubleword accesses. The reservation survives region
changes. CLREX and SVC clear it. Hosts can clear it by setting `exclusive_size` to zero.

The store uses atomic compare-and-swap after checking the virtual address and width.
It cannot detect a same-value write or a change followed by restoration of the original
value (ABA). Code that depends on detecting those writes requires a full global monitor.

Paired exclusives, device memory and full system barrier semantics are outside this
implementation. There is no SVE or SME support, FP16 arithmetic, FJCVTZS, SM3,
SM4 or memory tagging, nor reads of the counter and ID registers.

Pointer authentication behaves as it does where the kernel leaves the keys off: signing
returns the pointer unchanged, authentication always succeeds, and the combined forms are
the plain branch, return or load. A guest and its host can so exchange unsigned pointers.
For unsupported instructions, configure the
interpreter callback and enable `interpreter_fallback` or handle the lift error.

## Calls and linking

* `BL` and `BLR` write the runtime return PC to X30 and leave SP alone. A
  [BLR through X30](https://www.scs.stanford.edu/~zyedidia/arm64/blr.html) takes its target
  from the original register. On an indirect miss the host gets that address in
  `imported_function_va`, with PC ready to resume after the call.
* Use `CallAbi::aapcs64()` for scalar and aggregate fast imports following the
  [base procedure call standard](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst).
  Use `CallAbi::apple_aapcs64()` for [Apple ARM64 guests](https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms).
  Both use independent X0-X7 and V0-V7 sequences. Base AAPCS64 rounds stack arguments
  to eight-byte slots. Apple packs spilled scalars at their natural alignment, including
  the members of homogeneous floating-point aggregates. Integer-class structs still
  use whole eight-byte words. Apple extends narrow integer results to 32 bits in W0.
  The host calling convention is selected independently. Bridge masks use GPR bit 31
  for SP and `segment_bases` for TPIDR_EL0.
* For a variadic Apple call, append the anonymous types after the `VariadicList` marker
  in a variadic `DynamicSymbol`, or put `Shape::Scalar(VariadicList)` before the anonymous
  shapes in `AggregateSignature::new`. For example, a call to `printf("%d %g", n, x)`
  can use `[SignedWord, Pointer, VariadicList, SignedByte, SinglePrecisionFp]`.
  The guest has already promoted the last two arguments to `int` and `double`. Read them
  from eight-byte stack slots following the fixed arguments, even with free registers.
  Only register a tail that matches every call to that import address. A bare ellipsis
  has no count or types and stays slow. Native variadic calls currently require a
  non-Windows AArch64 host. SysV x86-64 needs a vector count in AL that the fixed
  Cranelift signature cannot express.
* For [by-value C structs](../tests/aarch64_link_tests.rs), pass the return shape first
  to `AggregateSignature::new`, then register the checked plan with
  `FastImport::aggregate_with_abi(provider, name, address, plan.into(), abi)`
  and `LifterConfig::register_fast`. The shorter `FastImport::aggregate` selects SysV AMD64.
  Homogeneous aggregates of up to four floats or doubles use one V register per member.
  Other structs up to 16 bytes use X registers. Larger structs use a pointer argument
  and an independent X8 result buffer. A group that does not fit spills as a whole.
  For an Apple struct with 16-byte alignment, set `Aggregate::align` to 16 and include
  trailing padding in `size`. An integer pair can start in an odd X register. If it
  spills, it occupies a 16-byte-aligned slot. Larger indirect arguments get an aligned
  private copy. Base AAPCS64 still requires a slow import for these alignments.
  Use a slow import if the plan returns `None`, including unsupported host layouts.
* Set `block_link` on the lift and use the same configuration with
  `ThreadRuntime::with_context(Aarch64RegisterContext::new(), link, cache)`.
  Set `exit_trampoline_address` to a reserved guest address and initialize the outer
  return register to that address. A matching RET reports `Return`. Other external
  returns can link or report `UnknownJump` with `TransferKind::Return`. With both
  linking and the trampoline disabled, external returns retain the original `Return` exit.
* The [block-linking options](block-linking.md) include link cells, direct entries,
  return prediction, host call frames and the AArch64 host side stack. See the
  [link tests](../tests/aarch64_link_tests.rs) for their configuration and miss behavior.
  Zero is reserved for empty probe rows and return frames.

## Register and FP options

* Pin X0-X30 with `PinnedReg::gpr`, SP with `aarch64::pin::SP` and vectors with
  `PinnedReg::vector`. The target register budget still applies. To carry deferred
  arithmetic flags across links, include all three `aarch64::pin::LAZY_FLAGS` slots.
  Host-visible flags are always decoded. The frontend also records flag definitions for
  `eliminate_dead_flags`. A condition in the same block as the last instruction to write every
  flag (`ADDS`, `SUBS`, `ANDS`, `FCMP`, or a conditional compare after any of them) compares
  that instruction's operands instead of combining flags, and an `ADC` or `SBC` right after
  `ADDS` or `SUBS` takes its carry from a 128-bit operation.
* `use_vector_xmm` selects packed 128-bit V registers and enables vector pinning.
  Scalar floating-point values then stay in vector registers. Without the specializations below,
  most vector instructions are still lifted lane by lane, except some full-width operations.
  With `Spec::PairwiseMultiplyAdd`, full-width SDOT and UDOT widen the products and reduce in
  32-bit lanes. The split representation uses two 64-bit
  halves per V register and supports targets without vector lowering. Lazy vector links
  use V0-V15 in order on AArch64 PIC code. Keep host call frames disabled in that mode.
* An AArch64 host gets three more [specializations](optimization.md#target-specialization), so build
  the config with `Specialization::for_isa` or `::host`. `PackedSimd` lifts vector instructions,
  structure transfers included, on whole registers. A 64-bit form runs at full width and clears
  the upper half of its result. `HostNaN` leaves choosing and quieting NaNs to the host outside
  `FpEnvironment::Native`, which never needs it, and is what lets floating-point vectors run
  packed there. `LoadStorePair` moves two X registers in one access. Saturating
  arithmetic, shifts by register, `CLZ`, `CLS`, `RBIT`, `FRINTA`, `FRINTI`, `FRINTX` and the
  reciprocal steps remain lane by lane. On the host's floating-point environment, so does the
  64-bit form of `FDIV`, whose idle lanes would raise exceptions.
* An x86-64 host gets `PackedSimd` too, and `ArmNaN` if it has AVX and FMA. `ArmNaN` picks NaNs
  out of line with Cranelift's `arm_*` opcodes outside `FpEnvironment::Native`, and is what lets
  floating-point vectors run packed there. Conversions between doubles and 64-bit integers
  remain lane by lane.
* Integer saturation sets FPSR.QC (bit 27) in both FP modes. Any saturated lane sets
  the bit, and it stays set until explicitly cleared. [Long doubling multiply-add](https://www.scs.stanford.edu/~zyedidia/arm64/sqdmlal_advsimd_vec.html)
  can saturate the product and the sum separately. The [rounded high forms](https://www.scs.stanford.edu/~zyedidia/arm64/sqrdmlsh_advsimd_vec.html)
  saturate only the final result. Packed byte and halfword adds, subtracts and narrowing
  operations check saturation in vector IR. QC survives links and merges with native FP exceptions.
* [Reciprocal estimates](https://www.scs.stanford.edu/~zyedidia/arm64/shared_pseudocode.html)
  use Arm's eight-bit fraction tables. FRECPS and FRSQRTS round once per step, including
  the halving in FRSQRTS. For zero times infinity they return 2 and 1.5 respectively,
  while FMULX returns 2 with the sign of the product.
* Default FP arithmetic assumes the host's default modes. FPCR and FPSR writes are stored,
  but emulated FP arithmetic does not apply guest modes or accrue exceptions. On AArch64 hosts,
  configure `FpEnvironment::Native { afp: false }` on both the lift and the backend as in
  [floating-point.md](floating-point.md). This enables guest rounding, flush and default
  NaN modes and sticky exception flags. Exception traps and alternate handling are unsupported.

## Verification and references

```sh
cargo test --release --locked --features testkit,unicorn-oracle --test aarch64_basic_tests --test aarch64_decode_execution_tests --test aarch64_link_tests --test aarch64_simd_tests --test aarch64_packed_tests --test aarch64_fusion_tests
cargo run --release --locked --features testkit --example aarch64_links
```

The example checks the result and reports translation time separately from the median of
nine warm samples of 100,000 calls. It measures a two-region loop, so use a representative
application before choosing production defaults.

See Arm's [instruction set guide](https://support.arm.com/documentation/102374/0104) and
[A64 instruction reference](https://documentation-service.arm.com/static/68ffa09902789941c1920a53).
Useful indexed pseudocode includes [structure loads](https://www.scs.stanford.edu/~zyedidia/arm64/ld1_advsimd_mult.html),
[full-width shifts](https://www.scs.stanford.edu/~zyedidia/arm64/ushr_advsimd.html) and
[FPProcessNaNs](https://www.scs.stanford.edu/~zyedidia/arm64/shared_pseudocode.html).

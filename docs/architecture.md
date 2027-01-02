# Architecture

## Pipeline

`lift_to_code::<A>(bytes, ip, config)` returns a `LiftedCode`: one Cranelift function, plus its imports and any outlined helpers. A backend then compiles it:

* `CraneliftBackend` JIT-compiles into the current process.
* `ArtifactBackend` AOT-compiles to an object for any target triple.

Use the `compile_lifted*` variants. Each expects a fresh module. `lift_to_function` is the shorthand that errors if helpers were produced.

Lifting runs in three phases:

1. **Decode.** Instructions go into an address-keyed map while a worklist discovers leaders by following control flow. Keying by address is what makes overlapping and sub-encoded instructions work.
2. **Emit.** IR is generated block by block, creating blocks on demand.
3. **Dispatch.** The entry PC-dispatch `Switch` is emitted last, because phase 2 is what discovers its arms. Blocks that were never reached become VM-exit stubs.

## Guests

`LiftEngine<'a, A: GuestArch>` holds everything guest-independent. A guest implements `GuestArch`: decoding, control-flow classification, the SSA register file, context field offsets, and the lift of each instruction. `Lifter<'a>` is `LiftEngine<'a, X86_64>`.

## The register context

A region takes one `*mut RegisterContext`, which embeds a `#[repr(C)] ControlHeader`. State is loaded from the context into Cranelift variables at entry and stored back at exits (`load_state_from_context`, `sync_to_context`). Between those points registers and flags are SSA values, so they cost nothing when unused.

Segment bases (`fs_base`, `gs_base`) are SSA variables. The six segment selectors are plain `u16` context fields read and written in place.

## Exits

Every way out of a region is an `ExitReason` written into the control header. Representative reasons:

| Reason | Meaning |
| --- | --- |
| `Return` | A terminating block was reached. |
| `UnknownJump` | Control left to an address the region cannot resolve; `exit_code` carries a `TransferKind`. |
| `ImportedFunctionCall` | A call to a registered slow import. Resume point is the next instruction; SP is unchanged. |
| `IndirectCall` | An indirect call to an address that is not a registered import. |
| `Breakpoint`, `Ud2` | `INT3` and `UD2`; the PC is at the trapping instruction. |
| `Cpuid`, `Xgetbv`, `Interrupt` | Resumable instruction exits. |

Read the per-variant documentation in `src/core/exit.rs` before changing an exit path, because stack invariants differ. Discriminants 2 and 4 are retired and the others keep their numbers, since hosts read them over FFI.

The stored PC is ASLR-relative: `pc = image_base + (current_ip - lift_base)`.

## Address modes

* `ImageBaseRelative` (default): `image_base + (va - lift_base)`, with `image_base` read from the context.
* `Relocated`: the run-time lift base comes from a GOT entry patched once at definition or load; JIT definitions take `LifterConfig::guest_slide`. The slide is a multiple of `SLIDE_ALIGNMENT`, so `ADRP` needs no mask.
* `Direct`: virtual addresses are baked in, for JITs that re-lift each run. `image_base` is ignored and exit PCs are plain lift-time VAs.

Never form a guest address by hand. Use `runtime_addr` and `to_lift_va`.

## Resumption

A region can only be re-entered where it declared a resume point.

* `resumption: VmResumptionPoints` and `resume_points` choose the set; `strict_resume` restricts it to those declared.
* An arm per instruction makes register allocation superlinear, so hosts should declare only the addresses they actually re-enter.
* Adding a resumable VM exit is a two-part obligation: sync the PC out and call `resumes_at`.

## Region bounds

`block_ranges` marks which bytes are code, so data embedded in a section is not decoded. `region_tail_exit` turns a truncated instruction at a page cut into a `RegionTail` exit.

## Source locations

With `emit_source_locs` (on by default) every IR instruction carries its guest VA. The `*_with_map` backend variants return a `GuestCodeMap` from host offset to guest instruction, which is how faults and debuggers map generated code back to guest code.

## Position-independent code and images

Lifted code never bakes a host pointer. Fast imports, bridges and the guest slide are named host references (`core/symbol.rs`), and the `image` module compiles a region so that every such reference is loaded from a GOT entry. The runtime JIT (`runtime/jit.rs`) places a region beside its own entries in a shared `CodeArena`; an image file (`image/file.rs`) holds many regions and is mapped as it is, its entries filled in at load (`runtime/image.rs`). Both run the same code. `core/fingerprint.rs` hashes everything compiled code depends on, so a host can tell whether a cached region still matches its configuration.

## Fault states

With `fault_states` (off by default) the lift records which SSA value holds each context field before every host instruction that may fault (`core/fault.rs`). Once compiled, a host that catches a fault can rebuild the guest registers as they were before the faulting guest instruction. Values the code no longer holds are recomputed where their definition is pure, and reported as unknown otherwise.

## Patched code

`live_immediates` reads the 8-byte immediate of `MOV r64, imm64` from guest memory at run time and leaves it out of `LiftedCode::covered`, so a guest JIT that patches a call target held in such an immediate neither changes nor invalidates the translation.

## Determinism

Lifts are deterministic: all iterations are sorted by address, and link-cell indices follow emission order.

## Static analysis

* `cfg.rs`: linear-sweep control-flow graph.
* `vsa.rs`: value-set analysis for indirect targets.
* `jumptable.rs`: experimental Clang jump-table recovery. It only adds leaders, and dispatch stays on the runtime address, so it is safe by construction.
* `analysis_mode`: emits inspection IR with dispatch as direct jumps, no sync and bare-return exits. Never execute it.

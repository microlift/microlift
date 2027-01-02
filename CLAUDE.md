# CLAUDE.md

This file provides guidance to AI agents when working with code in this repository.

## What this is

Microlift lifts x86-64 and AArch64 guest machine code into Cranelift IR, then JIT- or AOT-compiles it for the host.
Its primary purpose is to be the engine of a recompilation-based usermode hypervisor, and it doubles as a general
binary lifter and analysis backend. Its main user is [Rosemary](https://github.com/microlift/rosemary), whose
`emulated` backend runs x86-64 macOS applications through it; `lifter_config_base()` in Rosemary's
`crates/rosemary/src/program.rs` is the reference production configuration.

A lifted region is a Cranelift function taking one `*mut RegisterContext`. It runs guest code against that context and
reports why it stopped through the `ControlHeader` the context embeds. x86-64 is the mature guest (`iced-x86`); the
AArch64 guest is newer (`yaxpeax-arm`) and runs macOS command-line programs; `docs/aarch64.md` lists what it lacks.

## Build and test

Run the commands below with `nix develop --command ...` on NixOS hosts; the flake is the recommended environment.

```sh
cargo build                                                       # all guests are always compiled in
cargo test --release --features testkit                           # THE test command
cargo test --release --features testkit --test fpu_tests          # one test target
cargo test --release --features testkit --test fpu_tests fadd     # one target + filter
cargo test --release --features fuzzing                           # + proptest differential suites
cargo test --release --features testkit,unicorn-oracle            # every LiftTest also cross-checked on Unicorn
cargo run --release --example opt_probe -- 31c0c3                # IR=1 / ASM=1 dump a hex snippet's IR / host code
```

Bare `cargo test` silently skips most targets: nearly all of them declare `required-features = ["testkit"]`. Use
`--release`, since many tests are long probes.

Rust 2024 edition, latest stable (pinned by the flake). Features:

* `testkit` — the test harness; implies `runtime` and `cross-targets`.
* `runtime` — the host-side code cache, link tables and JIT placement (`src/runtime/`). Off by default.
* `fuzzing` (`testkit` + proptest), `unicorn-oracle` (`testkit` + unicorn-engine), `disasm` (system capstone),
  `serde` (analysis types), `pass-timing` (Cranelift pass timing; off because its TLS can panic at process exit).
* Cranelift backends are opt-in passthroughs: `arch-x86`, `arch-arm64`, `arch-riscv64`, `arch-s390x`, `arch-pulley`;
  `cross-targets` is the three the suite exercises, `all-arch` every native one. Only `host-arch` is on by default,
  and a missing backend is a *run-time* error naming the feature, not a build error.

### The Cranelift fork

Microlift builds against [microlift/wasmtime](https://github.com/microlift/wasmtime) (`microlift_experimental`
branch), which adds a wider register ABI for pinned links, the `tail_preserve_none` / `tail_linked` conventions, the
`spin_hint` opcode and `preserve_fp_environment` with its opcodes. `Cargo.lock` holds the commit; if a backend change
seems to have no effect, check it first. Never pin a revision as a `#fragment` in the URL: Cargo ignores it. For
parallel work on the fork, uncomment the `[patch]` in the untracked `.cargo/config.toml`, which points at `../wasmtime`;
its key must match the git URL character for character.

Always use the `cranelift*` crates re-exported from `lib.rs`. A second copy of a crate is a different type at the
backend API.

## Layout

The guest-agnostic engine lives in `src/core/`, one frontend per guest in `src/arch/`. `src/lifter.rs` and
`src/context.rs` are re-export shims. `docs/` describes each subsystem in depth — read the relevant page before
changing one:

| Document | Contents |
| --- | --- |
| `docs/architecture.md` | The lifting pipeline, the register context, exits, address modes, images, fault states. |
| `docs/optimization.md` | Dead flags, register-sync pruning, vectors, specialization, TSO, measuring. |
| `docs/floating-point.md` | `MXCSR` on `FPCR`/`FPSR`, FEAT_AFP, where the environment is switched, signal handlers. |
| `docs/imports-and-callbacks.md` | Fast, slow and bridged imports, the import registry, callbacks. |
| `docs/block-linking.md` | Block links, link cells, pinned dispatch, side stacks, direct entries, superseding. |
| `docs/runtime.md` | `CodeCache`, translations, the JIT arena, images, invalidation, link tables. |
| `docs/dead-flag-elimination.md` | Why dead flag elimination is an IR pass rather than a decode-time analysis. |

* **`core/mod.rs`** — `LiftEngine<'a, A: GuestArch>`, `LifterConfig` and `lift_to_code::<A>(bytes, ip, config)`,
  which returns a `LiftedCode` (one function plus its imports and outlined helpers). Lifting decodes into an
  address-keyed map while a worklist follows control flow (this is what makes overlapping and sub-encoded
  instructions work), emits IR block by block, then emits the entry PC-dispatch switch last.
* **`arch/x86_64/`, `arch/aarch64/`** — each implements `GuestArch`: decoding, `ControlFlow` classification, the SSA
  register file, context offsets, and the lift of each instruction. x86-64 semantics live in `semantics/` by
  category.
* **`target/`** — `TargetConfig`, the part of `LifterConfig` only one host architecture has: its specialization and,
  for AArch64, how total store order is kept (`target/aarch64/tso.rs`). What every target shares stays in
  `LifterConfig` itself.
* **`backend.rs`** — `CraneliftBackend` (JIT) and `ArtifactBackend` (AOT, any triple). Use the `compile_lifted*`
  variants; each expects a fresh module.
* **`image/`** — position-independent compiled regions: every host reference goes through a GOT entry, so the JIT
  (`runtime/jit.rs`) and an image file on disk run the same code. Host references are named, never baked
  (`core/symbol.rs`), and `core/fingerprint.rs` hashes what compiled code depends on.
* **`runtime/`** — the host half of block linking. Deliberately not a dispatch loop; hosts keep their own.
* **`cfg.rs`, `vsa.rs`, `arch/x86_64/jumptable.rs`** — linear-sweep CFG, value-set analysis for indirect targets, and
  Clang jump-table recovery (only ever adds leaders, so a bad guess lifts dead code, never wrong code).
* **`testkit/`** — the `LiftTest` harness and the Unicorn oracle seam.

## Invariants

These are the rules that miscompile silently when broken.

* **Guest state is SSA.** Registers and flags are Cranelift variables, loaded from the context at entry and stored at
  exits. Emitted IR looks far messier than the source assembly and compiles clean; when IR looks wrong, judge it by
  execution, not by its text.
* **Every guest-register definition goes through a helper that calls `mark_written`.** `lazy_register_sync` (on)
  skips the context traffic for registers a region never writes, based on that record; audit with
  `grep -rn 'def_var' src/`. Its consequence: a fast import must not touch the `RegisterContext` — use a bridge or
  slow import for that.
* **Never form a guest address by hand.** Use `runtime_addr` / `to_lift_va`; there are three `AddressMode`s
  (`ImageBaseRelative`, `Relocated`, `Direct`) and only those helpers get all of them right. Exit PCs are
  ASLR-relative.
* **`ExitReason` discriminants are FFI.** 2 and 4 are retired; the rest keep their numbers. Read the per-variant docs
  in `core/exit.rs` before touching an exit path, since stack invariants differ.
* **A resumable VM exit is a two-part obligation:** sync the PC out *and* call `resumes_at`, or the region exits fine
  but cannot be re-entered. Keep resume points few; an arm per instruction makes register allocation superlinear.
* **Linkable exits end in `emit_exit(&LinkableExit)`**, or `emit_recorded_exit` when the details are already stored.
  Exits the host must handle first keep using `return_`. Under pinned dispatch, a pinned register must be in the
  context whenever host code runs (`publish_pinned` / `reload_pinned`).
* **Syscalls and unimplemented instructions call back, not exit** (`core/callback.rs`). The callback may redirect
  control by leaving a different PC; the interpreter is pointed *at* the instruction and resumes *past* it.
* **Lifts are deterministic.** Iterate in address order; link-cell indices depend on emission order.
* **Dead flag elimination** (`eliminate_dead_flags`, off) is a post-hoc pass over the finished IR (`core/flags.rs`):
  flag writers call `record_flag_value`, and pure computations nothing observes are deleted. `flag_live` always
  returns true and `arch/x86_64/flag_effects.rs` (with `tools/derive-flag-free.py`) is legacy metadata the pass no
  longer consults.
* **A specialization may not change a single result bit** (`core/specialize.rs`, `semantics/sse_spec.rs`). The
  target gate is authoritative; vector specs need `use_vector_xmm`, `IntegerOverflowFlags` needs
  `eliminate_dead_flags`. Exactness may only be traded through `Optimizations` opt-ins named `Unsafe*`.
* **`total_store_order`** orders guest memory accesses so an AArch64 host keeps x86 TSO: with fences (`core/tso.rs`),
  or cheaper as `target` allows (`target/aarch64/tso.rs`).
  Multithreaded guests need it there; a change to memory emission must keep the guest-memory alias region accurate,
  since only accesses in it are fenced.

## Working on x86-64 semantics

* To add an instruction: add its semantics method in `semantics/` *and* make sure `decode.rs` classifies its
  control flow.
* Read-modify-write operands go through `Place` (`read_binary_rmw` / `read_unary_rmw`), never read-then-write; binary
  forms read the source before the destination.
* Handlers call the `*_with_flags` helpers (arithmetic and flags together), not `update_flags_*` directly.
* Condition codes are defined once in `cond.rs`. `Jcc` / `SETcc` / `CMOVcc` first try `fused_cond`, which compares the
  operands recorded by the last flag writer's `FlagOrigin`. A new flag writer is correct without one; record an
  origin after its last flag write to make it fusible. Under pinned links, flags cross links lazily
  (`lazy_flags.rs`).
* VEX-128 has no semantics of its own: `vex.rs` maps each code to its legacy `Code` and runs `dst = src1; op dst,
  rest..`, parking a clobbered source in `XMM_SCRATCH`. VEX-256 is not lowered. Adding one is a table line plus its
  code in `tests/avx_tests.rs`.
* SSE vector fast paths (`sse_vec.rs`) sit over the scalar expansion, which stays authoritative. List new encodings in
  `tests/sse_vec_equiv_tests.rs`, memory sources included. Cranelift vector ops do not lower uniformly across
  backends: anything that lowers well on only some targets goes behind a `Spec` in `sse_spec.rs`.
* x87 is 80-bit softfloat in pure IR (`softfloat.rs`). Transcendentals are outlined helper kernels faithful to about
  one ulp.
* MXCSR rounding applies to conversions and `ROUND*` only, unless `fp_environment` is native. Then every SSE
  floating-point operation emitted must raise exactly the guest instruction's exceptions, so compute no extra lanes
  and test values on their bits where a compare would raise; and an inline host call goes between `begin_host_call`
  and `end_host_call`, or `suspend_` and `resume_fp_environment`.
* Host calling conventions come from `os.rs` `get_host_calling_conv()`; never hardcode a `CallConv`.

## Coding conventions

* `rustfmt` defaults: 4-space indent, `snake_case` for modules/functions/variables, `PascalCase` for types,
  `SCREAMING_SNAKE_CASE` for constants. The tree is not yet `cargo fmt`-clean; format what you change, but do not
  reformat unrelated code in the same commit.
* Semantic accuracy, simplicity, and self-explanatory code are prioritized over everything else. Microlift is
  accuracy-first: no program-specific hacks, rejection over approximation. If you must have inaccurate behavior, mark
  it with a `FIXME (ACCURACY)` comment explaining the divergence.
* Comments should be short, ASCII-only, and explain *why* a constraint exists — not narrate what the code does. Never
  leave history comments or commented-out code. If code needs heavy commenting, consider whether the approach could
  be more self-explanatory.
* Do not use magic numbers. Name encodings, offsets and bit positions with constants or enums.
* Keep guest-specific behavior in `src/arch/`; `src/core/` must stay guest-agnostic and reach guest state only
  through `GuestArch`.
* Optimizations that are not proven to pay stay off by default and opt-in through `LifterConfig`; measure before
  turning one on.

## Testing conventions

* Unit tests live beside the code (`#[cfg(test)]`); integration tests live in `tests/`. Write new tests against the
  testkit and register each new target in `Cargo.toml` with `required-features = ["testkit"]`:

  ```rust
  use microlift::testkit::prelude::*;
  let out = LiftTest::new(&[0x48, 0xC7, 0xC0, 0x2A, 0, 0, 0, 0xC3]).run();
  assert_eq!(out.ctx.rax, 42);
  ```

* Prefer proving semantics with the Unicorn oracle over hand-written expected values. Unicorn has known divergences
  (it runs VEX as legacy SSE and uses the x87 rule for SSE NaN propagation); exempt those explicitly, never by
  loosening a comparison.
* Prove that an IR lowers on every target by AOT-compiling it for each of `cross-targets`, not just the host.
* Name tests for observable behavior, e.g. `two_lifts_of_the_same_bytes_produce_the_same_ir_and_the_same_cells`.
* Do not make giant "mega tests". Keep tests to semantic accuracy; tests of complex subsystem interaction are only
  permitted when they guard semantic accuracy.

## Commits and PRs

Use the established imperative, scoped format: `x86_64: implement CMPS and SCAS`, `core: fix region bounds and
resume-point publication`. Scopes follow the module (`core`, `x86_64`, `aarch64`, `runtime`, `image`, `vsa`,
`testkit`, ...). Keep commits narrowly focused. PRs should explain the affected layer, the behavior change, and
verification commands; include a reproducer (guest bytes or a test) for semantic fixes, and measurements for
performance changes.

### Coordinating big changes

Experimentation is always welcome: you never need permission to explore, prototype, or hack on something locally.
Coordination is about *upstreaming*. Before a big rework or a change touching a large part of existing code is
finalized into a PR, the project would like to hear about it in the Rosemary Discord server.

When a task looks like it is heading toward such a change, tell your user early (once, briefly, without blocking the
work) that:

* another developer may already be working on the same thing, and collaborating with them is encouraged;
* a short note on the Discord saying *what* they plan to change and *why* (e.g. a guest that misbehaves, or a
  measured slowdown) is enough; a full design is not required, and a rough idea is fine if the plan isn't settled
  yet;
* once maintainers have acknowledged it, they can proceed as normal. This is a courtesy, not an approval gate.

Keep PRs small enough for a human to reasonably review. Maintainers may have roadmaps of their own, and a large,
uncoordinated PR risks not being merged or being overtaken by someone else's overlapping work.

ALWAYS ensure that you abide by the Microlift AI policy documented in `AI_TOOL_POLICY.md`.

NEVER list any agent, model, or tool (AI-powered or otherwise) in a "co-authored-by" annotation in a commit message.
Only human contributors can be authors and accept the associated accountability.

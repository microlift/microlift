# Block linking

By default every region exit returns to the host, which looks up the successor and re-enters. The block-linking family lets lifted code resolve its own successor instead. **All of it is off by default** and gated by `GuestArch::block_link_offsets`. Both x86-64 and [AArch64](aarch64.md) provide these offsets.

## Table probe: `block_link`

`BlockLinkConfig::new(entries)` makes linkable exits jump to a shared probe. The probe indexes a `BlockLinkEntry` table owned by the host thread by the target PC and, on a match, branches to the entry's code pointer.

* `entries` is a power of two; the host and the lifter use the same `slot` arithmetic. `shift` drops low PC bits before masking.
* `with_ways(n)` lets a PC occupy one of `n` rows of its 16-byte granule, newest first, so two hot PCs sharing a row stop evicting each other.
* The host is trusted absolutely past the address compare.
* Stale rows are the host's problem. Retract via `LiftedCode::covered` and `data_dependencies`.
* `inline_link_probes` gives each exit its own probe instead of one shared per region.

## Dispatch: `dispatch`

* `HostResume` (default): the probe returns the resolved successor to the host.
* `Pinned(PinnedAbi)`: the probe branches to the successor with part of the register file held in machine registers (`core/pin.rs`).

Pinned regions use the fork's `tail_preserve_none` convention: `(ctx, slots...) -> (ctx, slots...)`, saving no registers, so a link spills nothing. The entry thunk saves what the host keeps, once per entry. The host enters via `entry_thunk` and publishes `link_target` (not `entry`) in link rows.

With `pin::LAZY_FLAGS` in the ABI, x86-64 flags cross links as the operation that produced them rather than as six computed values (`arch/x86_64/lazy_flags.rs`); the context only ever holds decoded flags.

A pinned register must be in the context whenever host code runs. `publish_pinned` and `reload_pinned` maintain that around inline host calls. `RegisterBudget::for_arch` reports how many slots a host's tail convention carries.

## Link cells: `link_cells`

An exit whose destination is known at lift time gets its own `BlockLinkEntry`, installed by index in a zeroed data array. Until the target compiles the cell is empty and the exit falls back to the probe. Costs bytes; measured but not proven to shrink.

## Call-return stack: `call_return_stack`

`CallRetConfig::new(frames)` keeps a ring of `<return address, cell>` frames that predict `RET`. Imbalance costs a miss, never a wrong answer. Measured as not paying; kept as machinery.

## Host call frames: `host_call_frames`

`HostFrameConfig::new(depth)` turns a guest `CALL`/`RET` into a real host nested call, so the CPU's own return predictor works. The caller compares its resume address and unwinds on mismatch. Both halves are required: `emit_host_frame_call` and `returns_through_host_frames`. Measured to win on leaf-call loops and lose on recursion.

## Side stack: `side_stack`

`SideStackConfig::new(pairs)` predicts returns with the host's return predictor (`core/sidestack.rs`, AArch64 only). A linked `CALL` stores `{guest return address, pad}` and branches with `blr`. The matching `RET` pops the pair and uses `ret xN`. The pad tail-calls a small function that enters the return address through its link cell. No host frame outlives a guest call. It replaces the call-return stack and host call frames.

* Every call pushes and every `RET` pops, including inside a region. Calls that do not link push an empty pair. A host that makes a call or return for the guest must use `ThreadLinks::note_call` or `note_return`, or return `RESUME_CALLED` from a bridge.
* The top lives in Cranelift's pinned register, so the ISA needs `enable_pinned_reg`; the backends refuse to compile without it. Contexts need `ThreadLinks::resume_side_stack` before entry, as there is no null check.
* A region's return cells are cleared when it is retired, because its pads can outlive it.
* Needs the fork's `tail_linked`, `return_call_link` and `return_to`.

## Direct entries: `direct_entries`

`SplitConfig { max_shared }` compiles a region as one function per entry (`core/split.rs`), and `Translation::row` names that function. `max_shared` bounds what each copies; the rest is one shared base. Needs pinned dispatch and `ExitOnly`; inert under host call frames.

## Superseding: `supersedable`

A region lifted with `supersedable` checks, on every entry, a flag the host sets once it has replaced the region (`Translation::supersede`), and exits with `TransferKind::Superseded` if set. A thread that only ever links then still reaches the replacement. It takes link cell 0, so it needs `link_cells` and `block_link`, or it is inert.

## Interrupting loops: `interruptible_loops`

A null `ctx.link_table` ends a chain of probes, but not a loop inside a region or one closed by a link cell. With `interruptible_loops`, loop heads count turns in a register, load the table every `INTERRUPT_LOOP_EVERY` turns and exit with `TransferKind::Interrupted` if it is null, and a static jump backwards out of the region or a predicted return checks it before it is taken. The dispatches for computed jumps and returns inside a region count as loop heads. A host can then stop a guest from a signal handler by nulling the table. It must enter with a table set, or a loop never goes around.

## Rules

* `emit_exit(&LinkableExit)` terminates every linkable exit after `sync_registers`. Pinned, the exit details are stored only on paths that return to the host. An exit whose details are already stored uses `emit_recorded_exit`. Things the host must handle first keep using `return_`.
* `exit_trampoline_address` (default `None`) distinguishes "program done" `Return` from a linkable `UnknownJump` on out-of-region `RET`s. It costs a second exit block.
* Publishing: a host declares a translation linkable at its entry only, or at every resume point.

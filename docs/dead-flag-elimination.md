# Dead flag elimination

`eliminate_dead_flags` must preserve every observable register, flag, memory
operation, fault, callback and transfer. A well-formed SSA value holding an old
flag is not a valid substitute for the new flag: verification cannot detect that
semantic error, and a later condition can turn it into a bad address. This page
explains why the pass works on the emitted IR rather than on decoded guest
instructions.

## What the earlier pass assumed

The previous implementation ran backward liveness on decoded guest instructions
before generating IR. Its transfer was:

```
live_in = reads | (live_out - writes)
```

The x86 table mixed hand-audited flag producers and condition consumers with a
source-generated list of transparent mnemonics. Unknown instructions and unknown
successors were conservative. This was more careful than using architectural
flag metadata alone: logical operations then preserved AF in Microlift, multiplication
preserves several undefined flags, and zero-count shifts selected old flag sources.
Those details must agree with the handlers, including PF/AF source encodings.

However, the proof also required the decoded instruction to execute as predicted.
The engine can replace an instruction with a region-tail exit. The old analysis
made the successors conservative at that address but still subtracted its decoded
writes. That incorrectly killed flag definitions preceding an unexecuted producer.
The mnemonic table also required separate auditing whenever handlers, instruction
forms, callbacks, configuration choices or internal control flow changed. Guarding
`set_flag` itself made an incorrect prediction silently retain a stale flag.

## A reproduced failure

`an_overlapping_tail_exit_cannot_kill_the_incoming_carry` in
`tests/dead_flag_tests.rs` exercises both paths of this region:

```
stc
je overlapping_add
mov eax, 0xC0814800
clc
ret
```

The taken branch enters the MOV immediate, where the bytes decode as ADD RAX,
imm32. This overlapping ADD extends beyond the declared covered range. The
engine therefore publishes the state and exits at its address without executing
it. CF must still be one. The fallthrough arm executes CLC and returns with CF
zero.

The decode-time analysis treated both paths as overwriting CF, suppressed STC, and
published CF zero on the taken path. The regression fails against that analysis
with exactly that difference; the current implementation passes.

## The replacement and its safety argument

All flag definitions are emitted. After exit stubs, callbacks, link probes
and SSA sealing, the pass operates on values actually assigned to flags:

1. Trace their pure dependencies to identify removal candidates. Stop at loads,
   calls, stores, traps and other side effects. Missing frontend recordings only
   reduce optimization; they cannot suppress a write.
2. Treat every instruction outside that candidate set as a root. Trace its
   operands backward. For a block parameter, follow every incoming argument;
   resolve aliases and use a worklist so loops and joins converge.
3. Remove only candidate instructions with no live result. Shared arithmetic
   survives whenever a register result, condition, context store, callback or
   any other retained instruction consumes it.
4. If an overflow operation's arithmetic result survives but its condition does
   not, replace it with the corresponding ordinary add, subtract or multiply,
   preserving the arithmetic result's SSA identity.
5. Remove unused block parameters and their incoming branch arguments, including
   repeated destinations and loop-carried cycles.

The graph is the one actually emitted. A tail exit contains context stores, not
an imaginary ADD. Conditional faults contain stores on their fault edges.
Callbacks contain publication, a call and reloads. Instruction-local flag reads
and conditional flag preservation are ordinary value dependencies. The pass does
not need to predict any of these from a mnemonic or a second guest CFG.

Guest loads remain even when only dead flag math consumed their results, preserving
fault behavior. Stores, calls, branches, terminators and trapping arithmetic
remain. The pass never rewrites an observable store or a branch condition.

The switch is opt-in and off by default. `flag_live` and its x86 wrapper always
return true for compatibility with guarded handlers.
`GuestArch::flag_effects`, the x86 table and the legacy flag-set types remain
available as metadata but have no influence on elimination. Frontends participate
by calling `record_flag_value` when assigning a flag; x86 records both ordinary
flags and PF/AF source bytes.

## Cost and coverage

The pass pays the cost of emitting flag IR and removes the unused computations
before compiler optimization and lowering; it does not avoid constructing that IR
in the frontend. Its two SSA worklist traversals visit each dependency at most
once.

`tests/dead_flag_tests.rs` and `tests/overflow_flags_tests.rs` cover the
overlapping-tail case, callback publication and reloads, conditional divide
faults, zero and masked shift counts, partial flag writes, shared computations,
duplicate branch destinations, loop-carried flag cycles, native overflow output
rewrites, and preservation of loads, traps and calls. `tests/fuzz_cross_config.rs`
generates mixed sequences of carry chains, shifts, partial writes, flag consumers
and conditional joins, and compares runs with the pass on and off.

```sh
cargo test --release --features testkit --test dead_flag_tests --test overflow_flags_tests
cargo test --release --features fuzzing --test fuzz_cross_config
```

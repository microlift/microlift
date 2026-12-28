# Imports and callbacks

Guest code calls things the lifter should not follow into: libc, a host runtime, a shim. Microlift gives a host several ways to intercept them.

## Import kinds

An import is registered per virtual address on `LifterConfig`.

| Kind | Registration | What the lifted code does |
| --- | --- | --- |
| Fast | `register_fast_import(va, symbol, abi)` | An inline native call. Arguments and result are marshalled from the guest registers per a `CallAbi`. The callee must not touch the `RegisterContext`. |
| Slow | `register_slow_import(va)` | Always a VM exit (`ImportedFunctionCall`). The host runs the call and resumes at the next instruction. |
| Bridge | `register_bridge_import(va, bridge)` | Calls `extern "C" fn(*mut RegisterContext, extra: u64) -> u32`. `0` falls through; nonzero returns now; `RESUME_LINKED` returns through a linkable exit. |

Fast imports need a describable `CallAbi` (see `arch/x86_64/abi.rs` or [AArch64 scalar and aggregate calls](aarch64.md#calls-and-linking) with `CallAbi::aapcs64()` or `CallAbi::apple_aapcs64()`). Apple AAPCS64 accepts explicitly typed variadic tails on non-Windows AArch64 hosts. Unknown tails use slow imports.

`BridgeEffects { reads, writes }` narrows the register sync done around a bridge. Bridges are slated for removal; prefer a fast or slow import for new code.

`indirect_call_bridge` routes indirect calls to unregistered targets through a bridge of signature `extern "C" fn(*mut RegisterContext, target: u64) -> u32` instead of an `IndirectCall` exit: `0` means handled inline, nonzero is a real exit.

## Import registry

`set_import_registry` installs an `ImportRegistry` that is queried per call site at lift time, for addresses not in the static maps. That is what makes `dlopen` and lazily bound symbols work: sites that did not exist when the config was built still resolve.

## Callbacks

A syscall and an instruction with no semantics do not exit. They call a function pointer stored in the context (`callbacks`), and the region carries on inline.

`emit_syscall_callback` and `emit_interpreter_callback` do the full sequence:

1. Sync all state and publish pinned registers.
2. Make the indirect call.
3. Reload state and pinned registers.
4. Compare the PC the callback left to the expected resume address. Equal falls through inline; anything else leaves through an indirect jump.

So a callback can redirect control, which is how signals and `sigreturn` work.

* The syscall callback resumes after the `SYSCALL`.
* The interpreter callback is pointed *at* the instruction and resumes *past* it.
* The default callbacks abort rather than return.

Enable the interpreter path with `interpreter_fallback = true`. Without it an unimplemented instruction is a hard lift error.

## Indirect calls

An indirect `CALL` to an unregistered address either links through `emit_dynamic_link` (when block linking is on and the destination is in the table) or exits as `IndirectCall`. With linking, the push of the return address is committed only in the hit arm.

## Helpers

`outline_helpers` (on) moves large shared kernels, such as x87 transcendentals, into separate functions in the `LiftedCode`. That is why hosts must use `lift_to_code` and the `compile_lifted*` backend methods, which carry the helper set.

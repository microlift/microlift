# Host runtime (`runtime` feature)

The `runtime` feature provides the host half of block linking. It is deliberately not a dispatch loop; hosts keep their own and use these pieces.

Both guest contexts implement `LinkContext`. Use `ThreadRuntime::new` for the default x86-64 context or `ThreadRuntime::with_context(ctx, link, cache)` for an explicit context. Only publish translations compiled for that guest and ABI.

## Pieces

* **`CodeCache`** maps guest addresses to translations, with page-indexed invalidation and a reverse map from link cell to target.
* **`Translation`** is one compiled region: its entry points, resume points, covered ranges, data dependencies and link sites. `Translation::from_compiled` builds one from `CompiledRegion`; `Translation::compile` lifts and compiles in one step.
* **`LinkTable`** and **`CallRetStack`** are per-thread. **`ThreadLinks`** bundles them and hands the context the pointers it owes a region.
* **`ThreadRuntime`** is one guest thread with a simple dispatch loop: `step` returns `Step::Exit` for an exit the host must service, or `Step::NeedsTranslation(pc)` when nothing is compiled there yet. A host with its own loop uses `ThreadLinks` directly.
* **`runtime::jit`** compiles a lift position-independent into the shared `CodeArena`; **`runtime::image`** maps an image file and publishes its regions as they are first needed.
* **`enter` / `enter_with`** perform an entry: set the context fields the region expects, call it, and follow the chain of successors the region resolved itself. `Entered` reports the final `ExitReason` and the number of links followed.

## Cache behaviour

* Insert publishes the translation and fills every link cell whose target is already compiled, and every waiting cell elsewhere that was targeting one of the new resume points.
* Cell writes go through `cache::write_cell`: `code` is stored last with `Release`. Retraction writes only `code`.
* Invalidation retires a translation; `reclaim` unmaps it, and is only safe when all threads are outside lifted code.
* JIT code is packed into the shared `CodeArena`, which never frees: a translation may run for as long as the process does. A translation compiled through `Translation::compile` still owns a `CraneliftBackend` module of its own.
* Except on macOS and Windows, the arena's code is shared memory, which `fork` does not copy. A host whose guests fork takes `CodeArena::hold_for_fork` before the fork and releases it on both sides, so that the child compiles into memory of its own.
* `Translation::supersede` marks a replaced region so `supersedable` code exits to its replacement.

## Invalidation keys

* `LiftedCode::covered`: the guest bytes the region was derived from. It over-approximates deliberately.
* `LiftedCode::data_dependencies`: bytes the lift read and baked in, such as jump-table contents.

Self-modifying code or remapped images must invalidate by either range.

## Source maps

`GuestCodeMap` (from `compile_lifted_region`) lists host offset ranges per guest instruction. A fault handler uses it to report the guest address; a debugger integration uses it to build line tables.

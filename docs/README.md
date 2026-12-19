# Microlift documentation

| Document | Contents |
| --- | --- |
| [architecture.md](architecture.md) | Lifting pipeline, the register context, exits, address modes, images, fault states, resumption. |
| [optimization.md](optimization.md) | Dead flag elimination, register sync pruning, vectors, specialization, memory ordering, unsafe opt-ins, measuring. |
| [imports-and-callbacks.md](imports-and-callbacks.md) | Fast, slow and bridged imports, the import registry, syscall and interpreter callbacks. |
| [block-linking.md](block-linking.md) | Block links, link cells, pinned registers, call-return stack, host call frames. |
| [runtime.md](runtime.md) | `CodeCache`, translations, invalidation, per-thread link tables. |
| [dead-flag-elimination.md](dead-flag-elimination.md) | Why dead flag elimination works on the emitted IR, and its safety argument. |

use cranelift_codegen::ir::{Function, Opcode};
use cranelift_codegen::isa::CallConv;
use microlift::arch::x86_64::{X86_64, context::RegisterContext};
use microlift::backend::ArtifactBackend;
use microlift::core::link::BlockLinkConfig;
use microlift::core::pin::{PinnedAbi, PinnedReg};
use microlift::core::{LifterConfig, alias, lift_to_code, lift_to_function};
use microlift::target::TargetConfig;
use microlift::target::aarch64::{Aarch64Config, TsoConfig};
use microlift::testkit::prelude::*;

// mov rax, [rdi] ; mov rcx, [rdi+8] ; mov [rsi], rax ; mov [rsi+8], rcx ; ret
const CODE: [u8; 15] = [
    0x48, 0x8B, 0x07, 0x48, 0x8B, 0x4F, 0x08, 0x48, 0x89, 0x06, 0x48, 0x89, 0x4E, 0x08, 0xC3,
];

fn fences(tso: bool) -> usize {
    let config = LifterConfig {
        total_store_order: tso,
        outline_helpers: false,
        ..LifterConfig::default()
    };
    let func = lift_to_function::<X86_64>(&CODE, 0x1000, config).unwrap();
    func.display().to_string().matches("fence").count()
}

#[test]
fn tso_fences_ordered_guest_accesses() {
    assert_eq!(fences(false), 0);
    // Before each of the two loads after the first, and before each store.
    assert!(fences(true) >= 3, "only {} fences", fences(true));
}

mod across_blocks {
    use cranelift::prelude::*;
    use cranelift_codegen::ir::{Function, Opcode, UserFuncName};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use microlift::core::{alias, tso};

    /// A diamond whose arms either both store or leave a load pending, then a load.
    /// Returns how many fences the join block's load got.
    fn fences_before_join_load(second_arm_stores: bool) -> usize {
        let mut func = Function::with_name_signature(
            UserFuncName::user(0, 0),
            Signature::new(isa::CallConv::SystemV),
        );
        func.signature.params.push(AbiParam::new(types::I64));
        let guest = alias::guest_memory_flags(&mut func);
        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let [entry, left, right, join] = [(); 4].map(|_| b.create_block());
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let p = b.block_params(entry)[0];
        let v = b.ins().load(types::I64, guest, p, 0);
        b.ins().brif(v, left, &[], right, &[]);
        b.switch_to_block(left);
        b.ins().store(guest, v, p, 8);
        b.ins().jump(join, &[]);
        b.switch_to_block(right);
        if second_arm_stores {
            b.ins().store(guest, v, p, 16);
        }
        b.ins().jump(join, &[]);
        b.switch_to_block(join);
        b.ins().load(types::I64, guest, p, 24);
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(isa::TargetFrontendConfig {
            default_call_conv: isa::CallConv::SystemV,
            pointer_width: target_lexicon::PointerWidth::U64,
            page_size_align_log2: 12,
        });

        tso::insert_fences(&mut func, guest.alias_region());
        func.layout
            .block_insts(join)
            .filter(|&i| func.dfg.insts[i].opcode() == Opcode::Fence)
            .count()
    }

    #[test]
    fn a_load_after_stores_on_every_path_is_not_fenced() {
        assert_eq!(fences_before_join_load(true), 0);
    }

    #[test]
    fn a_load_reachable_from_an_unordered_load_is_fenced() {
        assert_eq!(fences_before_join_load(false), 1);
    }
}

fn aarch64(tso: TsoConfig) -> TargetConfig {
    TargetConfig::Aarch64(Aarch64Config {
        tso,
        ..Aarch64Config::default()
    })
}

const ORDERED: TsoConfig = TsoConfig {
    ordered_accesses: true,
    host_orders_loads: false,
    atomic_pairs: false,
};

fn config(target: TargetConfig) -> LifterConfig {
    LifterConfig {
        use_vector_xmm: true,
        total_store_order: true,
        target,
        ..LifterConfig::default()
    }
}

/// The guest memory accesses and fences of `func`, in layout order.
fn memory_operations(func: &Function) -> Vec<Opcode> {
    func.layout
        .blocks()
        .flat_map(|block| func.layout.block_insts(block))
        .filter(|&i| {
            let data = &func.dfg.insts[i];
            data.opcode() == Opcode::Fence
                || data
                    .alias_region(&func.dfg)
                    .is_some_and(|r| func.dfg.alias_regions[r].user_id == alias::GUEST_MEMORY_ID)
        })
        .map(|i| func.dfg.insts[i].opcode())
        .collect()
}

/// What orders `bytes`, a loop or a block that ends at a breakpoint, with ordered accesses.
fn ordered(bytes: &[u8]) -> Vec<Opcode> {
    let code = lift_to_code::<X86_64>(bytes, 0x1000, config(aarch64(ORDERED))).unwrap();
    memory_operations(&code.func)
}

/// Run `bytes` on this host, ordered with all it supports.
fn run(bytes: &[u8], init: impl FnOnce(&mut RegisterContext)) -> RegisterContext {
    let mut ctx = RegisterContext::new();
    init(&mut ctx);
    LiftTest::new(bytes)
        .config(config(TargetConfig::host()))
        .ctx(ctx)
        .run()
        .ctx
}

#[test]
fn the_guests_own_fence_orders_the_load_before_it() {
    let bytes = [
        0x48, 0x8b, 0x06, // mov rax,[rsi]
        0x0f, 0xae, 0xf0, // mfence
        0x48, 0x89, 0x07, // mov [rdi],rax
        0x48, 0xff, 0xc9, 0x75, 0xf2, 0xcc, // dec rcx; jnz; int3
    ];
    let operations = ordered(&bytes);
    assert!(
        operations.ends_with(&[Opcode::Load, Opcode::Fence, Opcode::StoreOrdered]),
        "{operations:?}"
    );
    let input: [u8; 16] = std::array::from_fn(|n| n as u8);
    for offset in 0..8 {
        let mut output = [0xff; 16];
        let mut expected = output;
        expected[offset..offset + 8].copy_from_slice(&input[offset..offset + 8]);
        run(&bytes, |ctx| {
            ctx.rsi = input[offset..].as_ptr() as u64;
            ctx.rdi = output[offset..].as_mut_ptr() as u64;
            ctx.rcx = 2;
        });
        assert_eq!(output, expected);
    }
}

#[test]
fn a_vector_copy_loop_moves_every_alignment() {
    let bytes = [
        0xf3, 0x0f, 0x6f, 0x06, // movdqu xmm0,[rsi]
        0xf3, 0x0f, 0x7f, 0x07, // movdqu [rdi],xmm0
        0x48, 0xff, 0xc9, 0x75, 0xf3, 0xcc, // dec rcx; jnz; int3
    ];
    let input = core::array::from_fn::<_, 32, _>(|i| i as u8);
    for offset in 0..16 {
        let mut output = [0xffu8; 32];
        let mut expected = output;
        let src = &input[15 - offset..31 - offset];
        expected[offset..offset + 16].copy_from_slice(src);
        let ctx = run(&bytes, |ctx| {
            ctx.rsi = src.as_ptr() as u64;
            ctx.rdi = output[offset..].as_mut_ptr() as u64;
            ctx.rcx = 2;
        });
        assert_eq!(output, expected);
        let halves = [&src[..8], &src[8..]].map(|h| u64::from_le_bytes(h.try_into().unwrap()));
        assert_eq!(ctx.xmm[0], halves);
    }
}

#[test]
fn a_repeated_string_store_waits_once_before_its_loop() {
    // mov [rdx],rax; rep movsb; int3
    let bytes = [0x48, 0x89, 0x02, 0xf3, 0xa4, 0xcc];
    let func = lift_to_code::<X86_64>(&bytes, 0x1000, config(aarch64(ORDERED)))
        .unwrap()
        .func;
    let mut loops = 0;
    for block in func.layout.blocks() {
        let insts = func.layout.block_insts(block);
        let opcodes: Vec<_> = insts.map(|i| func.dfg.insts[i].opcode()).collect();
        if opcodes.contains(&Opcode::LoadOrdered) {
            loops += 1;
            assert!(opcodes.contains(&Opcode::Store), "{}", func.display());
            assert!(!opcodes.contains(&Opcode::Fence), "{}", func.display());
        }
    }
    assert_eq!(loops, 2, "one by vectors, one by elements");
    // repne movsb; int3: no relaxation is documented for this prefix.
    let repne = ordered(&[0xf2, 0xa4, 0xcc]);
    assert!(repne.contains(&Opcode::StoreOrdered), "{repne:?}");
    // movsb; dec rcx; jnz; int3: stores of different instructions stay in order.
    let separate = ordered(&[0xa4, 0x48, 0xff, 0xc9, 0x75, 0xfa, 0xcc]);
    assert!(separate.contains(&Opcode::StoreOrdered), "{separate:?}");
}

#[test]
fn forward_rep_movsb_observes_overlapping_writes() {
    let mut data = [0u8; 68];
    data[0] = 1;
    let ctx = run(&[0xf3, 0xa4, 0xcc], |ctx| {
        ctx.rsi = data.as_mut_ptr() as u64;
        ctx.rdi = ctx.rsi + 1;
        ctx.rcx = (data.len() - 1) as u64;
    });
    assert_eq!(data, [1; 68]);
    assert_eq!(ctx.rcx, 0);
}

#[test]
fn a_pop_takes_the_value_just_pushed() {
    let bytes = [0x50, 0x5a, 0x48, 0xff, 0xc9, 0x75, 0xf9, 0xcc]; // push rax; pop rdx; dec rcx; jnz; int3
    assert_eq!(ordered(&bytes), [Opcode::StoreOrdered]);
    let mut stack = [0u64; 2];
    let ctx = run(&bytes, |ctx| {
        ctx.rsp = stack.as_mut_ptr_range().end as u64;
        ctx.rax = 0x1234;
        ctx.rcx = 3;
    });
    assert_eq!((ctx.rdx, stack), (0x1234, [0, 0x1234]));
}

#[test]
fn a_loop_counting_in_memory_keeps_ordinary_accesses() {
    // add dword [rsp],1; dec rcx; jnz; int3
    let operations = ordered(&[0x83, 0x04, 0x24, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xf7, 0xcc]);
    assert!(operations.contains(&Opcode::Load) && operations.contains(&Opcode::Store));
    // add dword [rsp],1; add rsp,4; dec rcx; jnz; int3: another counter every time.
    let operations = ordered(&[
        0x83, 0x04, 0x24, 0x01, 0x48, 0x83, 0xc4, 0x04, 0x48, 0xff, 0xc9, 0x75, 0xf3, 0xcc,
    ]);
    assert_eq!(
        operations,
        [Opcode::Fence, Opcode::LoadOrdered, Opcode::StoreOrdered]
    );
}

// mov rax,[rsi]; mov [rdi],rax; mov eax,[rsi+8]; movsd xmm0,[rsi+16]; movsd [rdi+16],xmm0; int3
const STRAIGHT_LINE: [u8; 20] = [
    0x48, 0x8b, 0x06, 0x48, 0x89, 0x07, 0x8b, 0x46, 0x08, 0xf2, 0x0f, 0x10, 0x46, 0x10, 0xf2, 0x0f,
    0x11, 0x47, 0x10, 0xcc,
];

#[test]
fn straight_line_accesses_need_no_barrier_between_them() {
    let operations = ordered(&STRAIGHT_LINE);
    // Nothing says what the host left pending.
    assert_eq!(operations[0], Opcode::Fence);
    assert!(!operations[1..].contains(&Opcode::Fence), "{operations:?}");
}

#[test]
fn only_a_pinned_region_relies_on_the_host_to_order_its_loads() {
    let fences = |host_orders_loads, pinned| {
        let mut config = config(aarch64(TsoConfig {
            host_orders_loads,
            ..ORDERED
        }));
        if pinned {
            let abi = PinnedAbi::new().with(PinnedReg::gpr(0));
            config.block_link = Some(BlockLinkConfig::new(1024).pinned(abi));
        }
        let code = lift_to_code::<X86_64>(&STRAIGHT_LINE, 0x1000, config).unwrap();
        assert_eq!(code.entry_thunk.is_some(), pinned);
        let operations = memory_operations(&code.func);
        operations.iter().filter(|&&o| o == Opcode::Fence).count()
    };
    assert_eq!(fences(true, true), 0);
    assert_eq!(fences(false, true), 1);
    assert_eq!(fences(true, false), 1);
}

#[test]
fn ordered_accesses_compile_for_every_aarch64_target() {
    // mov rax,[rsi]; mov [rdi],rax; movups xmm0,[rsi]; movups [rdi],xmm0; rep stosb; int3
    let bytes = [
        0x48, 0x8b, 0x06, 0x48, 0x89, 0x07, 0x0f, 0x10, 0x06, 0x0f, 0x11, 0x07, 0xf3, 0xaa, 0xcc,
    ];
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let target = TargetConfig::for_triple(&triple.parse().unwrap());
        let mut code = lift_to_code::<X86_64>(&bytes, 0x1000, config(target)).unwrap();
        assert!(memory_operations(&code.func).contains(&Opcode::StoreOrdered));
        code.func.signature.call_conv = CallConv::SystemV;
        ArtifactBackend::compile_lifted_to_raw(code, Some(triple), None).expect(triple);
    }
}

#[test]
fn loops_that_only_load_keep_barriers_where_an_acquire_costs_more() {
    // mov rax,[rax]; dec rcx; jnz; int3
    let chase = ordered(&[0x48, 0x8b, 0x00, 0x48, 0xff, 0xc9, 0x75, 0xf8, 0xcc]);
    assert!(!chase.contains(&Opcode::LoadOrdered), "{chase:?}");
    // movups xmm0,[rsi]; add rsi,16; dec rcx; jnz; int3
    let vector = ordered(&[
        0x0f, 0x10, 0x06, 0x48, 0x83, 0xc6, 0x10, 0x48, 0xff, 0xc9, 0x75, 0xf4, 0xcc,
    ]);
    assert!(!vector.contains(&Opcode::LoadOrdered), "{vector:?}");
    // mov rax,[rsi]; mov rdx,[rdi]; add rsi,8; add rdi,8; dec rcx; jnz; int3
    let streams = ordered(&[
        0x48, 0x8b, 0x06, 0x48, 0x8b, 0x17, 0x48, 0x83, 0xc6, 0x08, 0x48, 0x83, 0xc7, 0x08, 0x48,
        0xff, 0xc9, 0x75, 0xed, 0xcc,
    ]);
    assert!(!streams.contains(&Opcode::Load), "{streams:?}");
}

#[test]
fn a_locked_instruction_orders_the_load_before_it() {
    // mov rax,[rsi]; again: lock cmpxchg [rsi],rdx; jnz again; int3
    let operations = ordered(&[
        0x48, 0x8b, 0x06, 0xf0, 0x48, 0x0f, 0xb1, 0x16, 0x75, 0xf9, 0xcc,
    ]);
    assert_eq!(operations[..2], [Opcode::Fence, Opcode::Load]);
    assert!(!operations[1..].contains(&Opcode::Fence), "{operations:?}");
}

#[test]
fn a_vector_store_stays_whole_behind_a_barrier() {
    // movups xmm0,[rsi]; movups [rdi],xmm0; mov rax,[rdx]; int3
    let operations = ordered(&[0x0f, 0x10, 0x06, 0x0f, 0x11, 0x07, 0x48, 0x8b, 0x02, 0xcc]);
    use Opcode::{Fence, Load, Store};
    // The host takes over at the breakpoint, where nothing is assumed of the last load.
    assert_eq!(operations, [Fence, Load, Fence, Store, Load]);
}

#[test]
fn vector_copy_keeps_fences_and_stores_full_width_without_atomics() {
    use cranelift_codegen::ir::types;
    let bytes = [
        0xf3, 0x0f, 0x6f, 0x06, // movdqu xmm0, [rsi]
        0xf3, 0x0f, 0x7f, 0x07, // movdqu [rdi], xmm0
        0x48, 0xff, 0xc9, 0x75, 0xf3, 0xcc, // dec rcx; jnz; int3
    ];
    for interruptible_loops in [false, true] {
        let config = LifterConfig {
            total_store_order: true,
            use_vector_xmm: true,
            target: aarch64(TsoConfig {
                atomic_pairs: true,
                ..TsoConfig::default()
            }),
            interruptible_loops,
            ..LifterConfig::default()
        };
        let f = lift_to_function::<X86_64>(&bytes, 0x1000, config).unwrap();
        let mut stores = Vec::new();
        let mut fenced = false;
        for inst in f.layout.blocks().flat_map(|b| f.layout.block_insts(b)) {
            let op = f.dfg.insts[inst].opcode();
            fenced |= op == Opcode::Fence;
            if matches!(op, Opcode::Store | Opcode::AtomicStore)
                && f.dfg.insts[inst].alias_region(&f.dfg).is_some_and(|r| {
                    f.dfg.alias_regions[r].user_id == microlift::core::alias::GUEST_MEMORY_ID
                })
            {
                stores.push((op, f.dfg.value_type(f.dfg.inst_args(inst)[0])));
            }
        }
        assert!(fenced);
        assert_eq!(
            stores,
            [(Opcode::Store, types::I128), (Opcode::Store, types::I64X2)],
            "{}",
            f.display()
        );
    }
}

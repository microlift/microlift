//! Interruptible loops: once the host nulls the link table, no loop goes on for long.

use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, RwLock};

use microlift::arch::aarch64::Aarch64;
use microlift::arch::aarch64::context::Aarch64RegisterContext;
use microlift::arch::x86_64::context::RegisterContext;
use microlift::arch::x86_64::{X86_64, pin};
use microlift::core::abi::CallAbi;
use microlift::core::exit::{ExitReason, TransferKind};
use microlift::core::link::{BlockLinkConfig, INTERRUPT_LOOP_EVERY};
use microlift::core::pin::PinnedAbi;
use microlift::core::split::SplitConfig;
use microlift::core::{AddressMode, LifterConfig, lift_to_code};
use microlift::function_traits::{DynamicSymbol, trampoline_func};
use microlift::runtime::{CodeCache, Step, ThreadRuntime, Translation};
use microlift::testkit::EXIT_TRAMPOLINE;

const LOOP: u64 = 0x1000;
const REST: u64 = 0x2000;
const IMPORT: u64 = 0x3000;
const TURNS: u64 = 3 * INTERRUPT_LOOP_EVERY;
/// What is left to do when a loop first looks at the table, having begun a turn each time.
const LEFT: u64 = TURNS - (INTERRUPT_LOOP_EVERY - 1);

fn table() -> BlockLinkConfig {
    BlockLinkConfig::new(4096)
        .with_ways(2)
        .pinned(PinnedAbi::new().with(pin::RSP).with(pin::RCX))
}

/// Stands in for a signal handler that arrives in the loop's second turn.
static CONTEXT: AtomicPtr<RegisterContext> = AtomicPtr::new(std::ptr::null_mut());

unsafe extern "C" fn interrupt(left: u64) {
    if left == TURNS - 1 {
        // SAFETY: the context the test entered with.
        unsafe { (*CONTEXT.load(Ordering::Relaxed)).link_table = std::ptr::null_mut() };
    }
}

fn config(direct_entries: bool, supersedable: bool) -> LifterConfig {
    let mut config = LifterConfig {
        address_mode: AddressMode::Direct,
        block_link: Some(table()),
        link_cells: true,
        strict_resume: true,
        exit_trampoline_address: Some(EXIT_TRAMPOLINE),
        direct_entries: direct_entries.then_some(SplitConfig { max_shared: 16 }),
        supersedable,
        interruptible_loops: true,
        ..LifterConfig::default()
    };
    config.register_fast_import(
        IMPORT,
        DynamicSymbol::new("interrupt", trampoline_func!(interrupt, _)),
        CallAbi::sysv_amd64(),
    );
    config
}

fn translate(bytes: &[u8], at: u64, config: &LifterConfig) -> Translation {
    let code = lift_to_code::<X86_64>(bytes, at, config.clone()).expect("lift");
    Translation::compile(code, at).expect("compile")
}

/// Runs `regions` from `LOOP`, which `interrupt` stops once, and answers with the exit that
/// made and `rcx` there. Checks that the loop then ends as if it had not been stopped.
fn interrupted(regions: &[(&[u8], u64)], config: &LifterConfig) -> (TransferKind, u64, u64) {
    let cache = Arc::new(RwLock::new(CodeCache::new()));
    let mut runtime = ThreadRuntime::new(table(), Arc::clone(&cache));
    for &(bytes, at) in regions {
        let translation = cache.write().unwrap().insert(translate(bytes, at, config));
        runtime.publish(&translation);
    }
    let mut stack = vec![0u64; 256];
    *stack.last_mut().unwrap() = EXIT_TRAMPOLINE;
    runtime.ctx.rsp = stack.as_ptr() as u64 + 255 * 8;
    runtime.ctx.rip = LOOP;
    runtime.ctx.rcx = TURNS;
    runtime.ctx.rbx = LOOP;
    CONTEXT.store(&raw mut runtime.ctx, Ordering::Relaxed);

    // SAFETY: every translation was compiled by this test for this context and table.
    let step = unsafe { runtime.step() };
    assert!(
        matches!(step, Step::Exit(ExitReason::UnknownJump)),
        "{step:?}"
    );
    let kind = TransferKind::try_from(runtime.ctx.exit_code).unwrap();
    let stopped = (kind, runtime.ctx.rip, runtime.ctx.rcx);

    runtime.attach_table();
    let at = runtime.ctx.rip;
    if cache.read().unwrap().peek(at).is_none() {
        let (bytes, start) = regions.iter().rfind(|(_, start)| *start <= at).unwrap();
        let rest = translate(&bytes[(at - start) as usize..], at, config);
        let rest = cache.write().unwrap().insert(rest);
        runtime.publish(&rest);
    }
    // SAFETY: as above.
    let step = unsafe { runtime.step() };
    assert!(matches!(step, Step::Exit(ExitReason::Return)), "{step:?}");
    assert_eq!(runtime.ctx.rcx, 0);
    stopped
}

/// One test, as `CONTEXT` is one context.
#[test]
fn a_loop_stops_where_it_looks_at_the_table() {
    #[rustfmt::skip]
    let inside = [
        0x90,                          // nop
        0x48, 0xFF, 0xC9,              // again: dec rcx
        0x51,                          // push rcx
        0x48, 0x89, 0xCF,              // mov rdi, rcx
        0xE8, 0xF3, 0x1F, 0x00, 0x00,  // call IMPORT
        0x59,                          // pop rcx
        0x48, 0x85, 0xC9,              // test rcx, rcx
        0x75, 0xEE,                    // jnz again
        0xC3,                          // ret
    ];
    #[rustfmt::skip]
    let forward = [
        0x48, 0xFF, 0xC9,              // dec rcx
        0x51,                          // push rcx
        0x48, 0x89, 0xCF,              // mov rdi, rcx
        0xE8, 0xF4, 0x1F, 0x00, 0x00,  // call IMPORT
        0x59,                          // pop rcx
        0xE9, 0xEE, 0x0F, 0x00, 0x00,  // jmp REST
    ];
    #[rustfmt::skip]
    let back = [
        0x48, 0x85, 0xC9,                    // test rcx, rcx
        0x0F, 0x85, 0xF7, 0xEF, 0xFF, 0xFF,  // jnz LOOP
        0xC3,                                // ret
    ];
    #[rustfmt::skip]
    let computed = [
        0x48, 0xFF, 0xC9,              // dec rcx
        0x51,                          // push rcx
        0x48, 0x89, 0xCF,              // mov rdi, rcx
        0xE8, 0xF4, 0x1F, 0x00, 0x00,  // call IMPORT
        0x59,                          // pop rcx
        0x48, 0x85, 0xC9,              // test rcx, rcx
        0x74, 0x02,                    // jz out
        0xFF, 0xE3,                    // jmp rbx
        0xC3,                          // out: ret
    ];
    #[rustfmt::skip]
    let returning = [
        0x48, 0xFF, 0xC9,              // dec rcx
        0x51,                          // push rcx
        0x48, 0x89, 0xCF,              // mov rdi, rcx
        0xE8, 0xF4, 0x1F, 0x00, 0x00,  // call IMPORT
        0x59,                          // pop rcx
        0x48, 0x85, 0xC9,              // test rcx, rcx
        0x74, 0x01,                    // jz out
        0x53,                          // push rbx
        0xC3,                          // out: ret
    ];
    for direct_entries in [false, true] {
        for supersedable in [false, true] {
            let config = config(direct_entries, supersedable);
            // The first turn is not a jump back.
            assert_eq!(
                interrupted(&[(&computed, LOOP)], &config),
                (TransferKind::Interrupted, LOOP, LEFT - 1)
            );
            let (_, at, left) = interrupted(&[(&returning, LOOP)], &config);
            assert_eq!(at, LOOP);
            assert!(left >= LEFT - 1, "{left}");
            assert_eq!(
                interrupted(&[(&inside, LOOP)], &config),
                (TransferKind::Interrupted, LOOP + 1, LEFT)
            );
            let (kind, at, left) = interrupted(&[(&forward, LOOP), (&back, REST)], &config);
            assert_eq!((at, left), (LOOP, TURNS - 1), "{kind}");
        }
    }
}

/// `sub x0, x0, #1 ; cbnz x0, -4 ; ret`, without linking.
#[test]
fn a_loop_checks_the_table_without_linking() {
    let words: [u32; 3] = [0xD100_0400, 0xB5FF_FFE0, 0xD65F_03C0];
    let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let config = LifterConfig {
        exit_trampoline_address: Some(EXIT_TRAMPOLINE),
        interruptible_loops: true,
        ..LifterConfig::default()
    };
    let code = lift_to_code::<Aarch64>(&bytes, LOOP, config).unwrap();
    let region = Translation::compile(code, LOOP).unwrap();
    let mut links = microlift::runtime::ThreadLinks::new(BlockLinkConfig::new(16), None);
    let mut ctx = Aarch64RegisterContext::new();
    ctx.pc = LOOP;
    ctx.x[0] = TURNS;
    ctx.x[30] = EXIT_TRAMPOLINE;

    // SAFETY: compiled above for this context.
    let exit = unsafe { microlift::runtime::enter(&region, &mut ctx) }.exit;
    assert_eq!(exit, ExitReason::UnknownJump);
    assert_eq!(
        TransferKind::try_from(ctx.exit_code),
        Ok(TransferKind::Interrupted)
    );
    assert_eq!((ctx.pc, ctx.x[0]), (LOOP, LEFT));

    links.attach(&mut ctx);
    // SAFETY: as above.
    let exit = unsafe { microlift::runtime::enter(&region, &mut ctx) }.exit;
    assert_eq!((exit, ctx.x[0]), (ExitReason::Return, 0));
}

/// `BL` uses no stack, so nothing else ends a cycle of calls.
#[test]
fn a_cycle_of_aarch64_calls_checks_the_table() {
    // sub x0, x0, #1 ; cbnz x0, +8 ; str xzr, [x1] ; tbnz x0, #63, +8 ; bl REST ; brk #0
    let first: [u32; 6] = [
        0xD100_0400, 0xB500_0040, 0xF900_003F, 0xB7F8_0040, 0x9400_03FC, 0xD420_0000,
    ];
    // bl LOOP
    let second: [u32; 1] = [0x97FF_FC00];
    let table = BlockLinkConfig::new(16);
    let config = LifterConfig {
        address_mode: AddressMode::Direct,
        block_link: Some(table),
        link_cells: true,
        interruptible_loops: true,
        ..LifterConfig::default()
    };
    let cache = Arc::new(RwLock::new(CodeCache::new()));
    let ctx = Aarch64RegisterContext::new();
    let mut runtime = ThreadRuntime::with_context(ctx, table, Arc::clone(&cache));
    for (words, at) in [(&first[..], LOOP), (&second, REST)] {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let code = lift_to_code::<Aarch64>(&bytes, at, config.clone()).unwrap();
        let region = Translation::compile(code, at).unwrap();
        let region = cache.write().unwrap().insert(region);
        runtime.publish(&region);
    }
    runtime.ctx.pc = LOOP;
    runtime.ctx.x[0] = 3;
    runtime.ctx.x[1] = &raw mut runtime.ctx.link_table as u64;

    // SAFETY: every translation was compiled above for this context and table.
    let step = unsafe { runtime.step() };
    assert!(matches!(step, Step::Exit(ExitReason::UnknownJump)), "{step:?}");
    assert_eq!((runtime.ctx.pc, runtime.ctx.x[0]), (LOOP, 0));
}

#[test]
fn the_setting_changes_the_fingerprint() {
    let on = config(false, false);
    let off = LifterConfig {
        interruptible_loops: false,
        ..on.clone()
    };
    assert_ne!(on.codegen_fingerprint(), off.codegen_fingerprint());
}

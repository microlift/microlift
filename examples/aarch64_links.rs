//! A two-region A64 leaf-call loop. Report cold translation and warm dispatch separately.
//! cargo run --release --features testkit --example aarch64_links

use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context, pin};
use microlift::core::exit::ExitReason;
use microlift::core::link::BlockLinkConfig;
use microlift::core::pin::{PinnedAbi, PinnedReg};
use microlift::core::{AddressMode, LifterConfig, lift_to_code};
use microlift::runtime::{CodeCache, Step, ThreadRuntime, Translation};
use microlift::testkit::EXIT_TRAMPOLINE;
use std::sync::{Arc, RwLock};
use std::time::Instant;

const CALLER: u64 = 0x1000;
const CALLEE: u64 = 0x2000;
const CALLS: u64 = 100_000;

fn main() {
    let table = BlockLinkConfig::new(4096).with_ways(4);
    let abi = PinnedAbi::new().with_all([
        PinnedReg::gpr(0),
        PinnedReg::gpr(1),
        PinnedReg::gpr(9),
        pin::LR,
    ]);
    for (label, link, cells) in [
        ("host lookup", None, false),
        ("table", Some(table), false),
        ("pinned", Some(table.pinned(abi)), false),
        ("pinned cells", Some(table.pinned(abi)), true),
        (
            "pinned cells + lazy NZCV",
            Some(table.pinned(abi.with_all(pin::LAZY_FLAGS))),
            true,
        ),
    ] {
        let config = LifterConfig {
            address_mode: AddressMode::Direct,
            block_link: link,
            link_cells: cells,
            eliminate_dead_flags: true,
            strict_resume: true,
            exit_trampoline_address: Some(EXIT_TRAMPOLINE),
            ..Default::default()
        };
        let cache = Arc::new(RwLock::new(CodeCache::new()));
        let mut runtime =
            ThreadRuntime::with_context(Context::new(), link.unwrap_or(table), cache.clone());
        let start = Instant::now();
        // bl CALLEE; subs x1,x1,#1; b.ne CALLER; ret x9
        let caller = [0x9400_0400, 0xf100_0421, 0x54ff_ffc1, 0xd65f_0120];
        // add x0,x0,#1; ret
        let callee = [0x9100_0400, 0xd65f_03c0];
        for (at, words) in [(CALLER, &caller[..]), (CALLEE, &callee[..])] {
            let bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
            let code = lift_to_code::<Aarch64>(&bytes, at, config.clone()).unwrap();
            let translation = Translation::compile(code, at).unwrap();
            let translation = cache.write().unwrap().insert(translation);
            runtime.publish(&translation);
        }
        let cold = start.elapsed();
        let mut samples = [0.; 9];
        for sample in &mut samples {
            runtime.ctx.pc = CALLER;
            runtime.ctx.x[0] = 0;
            runtime.ctx.x[1] = CALLS;
            runtime.ctx.x[9] = EXIT_TRAMPOLINE;
            let start = Instant::now();
            // Both translations and all rows use this thread's context and ABI.
            let step = unsafe { runtime.run_until(|_, reason| reason != ExitReason::UnknownJump) };
            *sample = start.elapsed().as_nanos() as f64 / CALLS as f64;
            assert_eq!(step, Step::Exit(ExitReason::Return));
            assert_eq!(
                (runtime.ctx.x[0], runtime.ctx.x[1], runtime.ctx.pc),
                (CALLS, 0, EXIT_TRAMPOLINE)
            );
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{label:26} compile {cold:>10.2?}  median {:.2} ns/call",
            samples[samples.len() / 2]
        );
    }
}

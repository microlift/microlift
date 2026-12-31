//! Measure the JIT cost and warm throughput of short, dependent x87 sequences.
use microlift::testkit::prelude::*;
use std::time::Instant;

fn main() {
    const COPIES: usize = 16;
    const RUNS: usize = 20_000;
    let input = [0x9000_0000_0000_0001_u64, 0x3fff];
    for (name, body) in [
        ("exchange", &[0xd9, 0xc9, 0xd9, 0xc9][..]),
        ("add", &[0xd8, 0xc1]),
        ("multiply", &[0xd8, 0xc9]),
        ("divide", &[0xd8, 0xf1]),
        ("sqrt", &[0xd9, 0xfa]),
        ("load/add/pop", &[0xdb, 0x2f, 0xde, 0xc1]),
    ] {
        let mut code = vec![0xdb, 0x2f, 0xdb, 0x2f]; // fldt [rdi] twice
        code.extend(body.repeat(COPIES));
        code.extend([0xc3]);
        let start = Instant::now();
        let mut jit = LiftTest::new(&code)
            .opt(Opt::Speed)
            .reg(|ctx| ctx.rdi = input.as_ptr() as u64)
            .compile()
            .unwrap();
        let cold = start.elapsed();
        let mut samples = [0.0; 9];
        for time in &mut samples {
            let start = Instant::now();
            for _ in 0..RUNS {
                jit.ctx.rsp = jit.initial_rsp;
                jit.ctx.rip = microlift::testkit::DEFAULT_LIFT_BASE;
                jit.ctx.fpu_top = 0;
                jit.ctx.fpu_tag = 0;
                jit.enter();
            }
            *time = start.elapsed().as_secs_f64() * 1e9 / (COPIES * RUNS) as f64;
        }
        assert_eq!(jit.ctx.fpu_top, 6);
        samples.sort_by(f64::total_cmp);
        println!(
            "{name:14} {cold:10?} {:7.2} ns/body  {:x?}",
            samples[4], jit.ctx.fpr[6]
        );
    }
}

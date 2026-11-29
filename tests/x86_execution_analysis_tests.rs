#![cfg(feature = "testkit")]

use microlift::testkit::prelude::*;

#[test]
fn syscall_saves_pc_and_flags_before_the_callback() {
    unsafe extern "C" fn capture(ctx: *mut RegisterContext) {
        let ctx = unsafe { &mut *ctx };
        ctx.r8 = ctx.rcx;
        ctx.r9 = ctx.r11;
    }
    // STC; STD; SYSCALL; UD2
    let out = LiftTest::new(&[0xf9, 0xfd, 0x0f, 5, 0x0f, 0x0b])
        .at(0x1000)
        .reg(|ctx| ctx.callbacks.handle_syscall = capture)
        .run();
    assert_eq!(out.ctx.r8, 0x1004);
    assert_eq!(out.ctx.r9 & 0x403, 0x403);
}

#[test]
fn an_empty_repeated_port_transfer_never_reaches_the_host() {
    for op in [0x6c, 0x6e] {
        let out = LiftTest::new(&[0x67, 0xf3, op, 0x0f, 0x0b])
            .reg(|c| c.rcx = 1u64 << 32)
            .run();
        assert_eq!(out.exit, ExitReason::Ud2);
    }
}

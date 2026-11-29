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

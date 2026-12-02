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
fn bridge_effects_require_representable_argument_and_return_registers() {
    use iced_x86::Register;
    use microlift::{
        arch::x86_64::abi::abi_bridge_effects, core::abi::CallAbi,
        function_traits::FunctionArgumentType::*,
    };
    let mut abi = CallAbi::sysv_amd64();
    abi.int_arg_regs[0] = Register::FS.into();
    assert!(abi_bridge_effects(&abi, &[None, UnsignedWord]).is_none());
    abi.fp_ret_reg = 16;
    assert!(abi_bridge_effects(&abi, &[DoublePrecisionFp]).is_none());
}

#[test]
fn spill_placement_can_use_the_last_offset_without_wrapping_the_next_one() {
    use microlift::{
        core::abi::{ArgLocation, CallAbi, StackArgs},
        function_traits::FunctionArgumentType::*,
    };
    let mut abi = CallAbi::sysv_amd64().with_stack_args(StackArgs {
        reserved_bytes: u32::MAX - 7,
        slot_bytes: 8,
    });
    abi.int_arg_regs.clear();
    assert_eq!(
        abi.place_args(&[None, UnsignedWord]).unwrap()[0].1,
        ArgLocation::Stack(u32::MAX - 7)
    );
    assert!(
        abi.place_args(&[None, UnsignedWord, UnsignedWord])
            .is_none()
    );
}

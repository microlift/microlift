use microlift::arch::x86_64::context::X86_64Callbacks;
use microlift::testkit::prelude::*;

fn run_stack_test(bytes: &[u8], ctx: RegisterContext) -> RegisterContext {
    LiftTest::new(bytes).ctx(ctx).run().ctx
}

unsafe extern "C" fn test_syscall_handler(ctx: *mut RegisterContext) {
    unsafe {
        let ctx = &mut *ctx;
        ctx.rax = ctx.rax.wrapping_add(5);
    }
}

/// A syscall callback that redirects control, like `sigreturn` or a thread exit.
unsafe extern "C" fn diverting_syscall_handler(ctx: *mut RegisterContext) {
    unsafe {
        let ctx = &mut *ctx;
        ctx.rax = 0xD1;
        ctx.rip = 0x1234_0000;
    }
}

#[test]
fn test_push_pop_jit() {
    // mov rax, 0x123456789ABCDEF0; push rax; mov rax, 0; pop rbx; ret
    let bytes = [
        0x48, 0xB8, 0xF0, 0xDE, 0xBC, 0x9A, 0x78, 0x56, 0x34, 0x12, // mov rax, imm64
        0x50, // push rax
        0x48, 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x00, // mov rax, 0
        0x5B, // pop rbx
        0xC3, // ret
    ];
    let ctx = run_stack_test(&bytes, RegisterContext::default());
    assert_eq!(ctx.rbx, 0x123456789ABCDEF0);
    assert_eq!(ctx.exit_reason, ExitReason::Return as u32);
}

#[test]
fn test_call_ret_nested_jit() {
    // call sub; ret; sub: mov rax, 42; ret
    let bytes = [
        0xE8, 0x01, 0x00, 0x00, 0x00, // 0x1000: call 0x1006 (relative +1 from 0x1005)
        0xC3, // 0x1005: ret (final)
        0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, // 0x1006: mov rax, 42
        0xC3, // 0x100d: ret (returns to 0x1005)
    ];
    let ctx = run_stack_test(&bytes, RegisterContext::default());
    assert_eq!(ctx.rax, 42);
    assert_eq!(ctx.exit_reason, ExitReason::Return as u32);
}

#[test]
fn test_syscall_calls_back_and_runs_on() {
    // mov rax, 7; syscall; add rax, 3; ret
    let bytes = [
        0x48, 0xC7, 0xC0, 0x07, 0x00, 0x00, 0x00, // mov rax, 7
        0x0F, 0x05, // syscall
        0x48, 0x83, 0xC0, 0x03, // add rax, 3
        0xC3, // ret
    ];

    let ctx = run_stack_test(
        &bytes,
        RegisterContext {
            callbacks: X86_64Callbacks {
                handle_syscall: test_syscall_handler,
                ..X86_64Callbacks::default()
            },
            ..RegisterContext::default()
        },
    );

    assert_eq!(ctx.rax, 15, "7, +5 in the callback, +3 after it returned");
    assert_eq!(ctx.exit_reason, ExitReason::Return as u32);
}

/// The PC the callback leaves is where the guest resumes: redirecting leaves the region.
#[test]
fn test_syscall_callback_can_redirect_the_guest() {
    // mov rax, 0x60; syscall; add rax, 1; ret
    let bytes = [
        0x48, 0xC7, 0xC0, 0x60, 0x00, 0x00, 0x00, // mov rax, 0x60
        0x0F, 0x05, // syscall
        0x48, 0x83, 0xC0, 0x01, // add rax, 1
        0xC3, // ret
    ];

    let ctx = run_stack_test(
        &bytes,
        RegisterContext {
            callbacks: X86_64Callbacks {
                handle_syscall: diverting_syscall_handler,
                ..X86_64Callbacks::default()
            },
            ..RegisterContext::default()
        },
    );

    assert_eq!(ctx.exit_reason, ExitReason::UnknownJump as u32);
    assert_eq!(ctx.rip, 0x1234_0000);
    assert_eq!(ctx.rax, 0xD1, "the `add` after the syscall did not run");
}

#[test]
fn test_stack_data_integrity() {
    // Write more data to the stack and read it back.
    // push 1; push 2; push 3; pop rax; pop rbx; pop rcx; ret
    let bytes = [
        0x6A, 0x01, // push 1
        0x6A, 0x02, // push 2
        0x6A, 0x03, // push 3
        0x58, // pop rax
        0x5B, // pop rbx
        0x59, // pop rcx
        0xC3, // ret
    ];
    let ctx = run_stack_test(&bytes, RegisterContext::default());
    assert_eq!(ctx.rax, 3);
    assert_eq!(ctx.rbx, 2);
    assert_eq!(ctx.rcx, 1);
}

#[test]
fn word_pushf_popf_use_two_byte_stack_slots() {
    let ctx = RegisterContext {
        cf: 1,
        zf: 1,
        ..Default::default()
    };
    let ctx = run_stack_test(
        &[
            0x48, 0x89, 0xe1, // mov rcx, rsp
            0x66, 0x9c, // pushfw
            0x48, 0x89, 0xe2, // mov rdx, rsp
            0x66, 0x58, // pop ax
            0x66, 0x68, 0x12, 0x08, // pushw 0x812
            0x66, 0x9d, // popfw
            0x49, 0x89, 0xe0, // mov r8, rsp
            0xc3,
        ],
        ctx,
    );
    assert_eq!(ctx.rcx - ctx.rdx, 2);
    assert_eq!(ctx.r8, ctx.rcx);
    assert_eq!(ctx.rax & 0x43, 0x43);
    assert_eq!((ctx.cf, ctx.zf, ctx.af(), ctx.of), (0, 0, true, 1));
}

#[test]
fn mixed_width_stack_slots_remain_readable_after_pop() {
    let code = [
        0x50,                         // push rax
        0x66, 0x6a, 0x80,             // pushw -128
        0x66, 0x59,                   // pop cx
        0x5a,                         // pop rdx
        0x0f, 0xb7, 0x5c, 0x24, 0xf6, // movzx ebx, word [rsp-10]
        0x4c, 0x8b, 0x44, 0x24, 0xf8, // mov r8, [rsp-8]
        0xc3,
    ];
    let value = 0x0123_4567_89ab_cdef;
    let out = LiftTest::new(&code)
        .reg(|c| {
            c.rax = value;
            c.rcx = u64::MAX;
        })
        .run();
    assert_eq!((out.ctx.rcx, out.ctx.rdx), (u64::MAX - 127, value));
    assert_eq!((out.ctx.rbx, out.ctx.r8), (0xff80, value));
    assert_eq!(out.ctx.rsp, out.initial_rsp + 8);
}

#[test]
fn push_reads_the_current_rsp_and_pop_rsp_replaces_it() {
    let code = [
        0x6a, 0xff, // push -1
        0x54, 0x5a, // push rsp; pop rdx
        0x6a, 99,   // push 99
        0x52, 0x5c, // push rdx; pop rsp (skip the 99)
        0x58,       // pop rax
        0x0f, 0x0b, // ud2
    ];
    let out = LiftTest::new(&code).run();
    assert_eq!(out.exit, ExitReason::Ud2);
    assert_eq!(out.ctx.rdx, out.initial_rsp - 8);
    assert_eq!((out.ctx.rax, out.ctx.rsp), (u64::MAX, out.initial_rsp));
}

#[test]
fn rsp_relative_push_and_pop_use_the_correct_side_of_the_update() {
    let code = [
        0x6a, 11, 0x6a, 22,       // push 11; push 22
        0xff, 0x74, 0x24, 0x08,   // push [rsp+8] (11)
        0x8f, 0x04, 0x24,         // pop [rsp] (write over 22)
        0x58, 0x5b, 0xc3,         // pop rax; pop rbx; ret
    ];
    let out = LiftTest::new(&code).run();
    assert_eq!((out.ctx.rax, out.ctx.rbx), (11, 11));
    assert_eq!(out.ctx.rsp, out.initial_rsp + 8);
}

#[test]
fn syscall_observes_and_can_replace_rsp_between_stack_runs() {
    unsafe extern "C" fn skip_top_slot(ctx: *mut RegisterContext) {
        let ctx = unsafe { &mut *ctx };
        ctx.r9 = ctx.rsp;
        ctx.rsp += 8;
    }

    // push 11; push 22; syscall; pop rax; ud2
    let code = [0x6a, 11, 0x6a, 22, 0x0f, 0x05, 0x58, 0x0f, 0x0b];
    let out = LiftTest::new(&code)
        .reg(|c| c.callbacks.handle_syscall = skip_top_slot)
        .run();
    assert_eq!(out.exit, ExitReason::Ud2);
    assert_eq!(out.ctx.r9, out.initial_rsp - 16);
    assert_eq!((out.ctx.rax, out.ctx.rsp), (11, out.initial_rsp));
}

#[test]
fn resume_in_the_middle_of_a_stack_run_uses_the_entry_rsp() {
    // push 1; push 2; push 3; pop rdx; pop rcx; ud2
    let code = [0x6a, 1, 0x6a, 2, 0x6a, 3, 0x5a, 0x59, 0x0f, 0x0b];
    let entry = 0x1002;
    let out = LiftTest::new(&code)
        .at(0x1000)
        .with_config(|c| {
            c.resume_points = vec![entry];
            c.strict_resume = true;
        })
        .reg(|c| c.rip = entry)
        .run();
    assert_eq!(out.exit, ExitReason::Ud2);
    assert_eq!((out.ctx.rdx, out.ctx.rcx, out.ctx.rsp), (3, 2, out.initial_rsp));
}

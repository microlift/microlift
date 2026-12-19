//! Prints the host code of a small function lifted with pinned block links.
//! `CELLS=1` adds link cells, `TSO=1` enables total store order, `IR=1` prints the IR.
use microlift::arch::x86_64::{X86_64, pin};
use microlift::core::link::BlockLinkConfig;
use microlift::core::pin::PinnedAbi;
use microlift::core::{AddressMode, LifterConfig, lift_to_code};
use microlift::cranelift_codegen::{
    Context, control::ControlPlane, settings, settings::Configurable,
};

fn main() {
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x55,
        0x48, 0x89, 0xe5,
        0x41, 0x56,
        0x48, 0x83, 0xec, 0x10,
        0x4c, 0x8b, 0x37,
        0x49, 0xbb, 0x00, 0x10, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00,
        0x41, 0xff, 0xd3,
        0x85, 0xc0,
        0x74, 0x07,
        0x49, 0x8b, 0x06,
        0xff, 0x50, 0x40,
        0x90,
        0x48, 0x83, 0xc4, 0x10,
        0x41, 0x5e,
        0x5d,
        0xc3,
    ];
    let abi = PinnedAbi::new().with_all([
        pin::RSP,
        pin::RDI,
        pin::RAX,
        pin::RBP,
        pin::RSI,
        pin::RDX,
        pin::RCX,
        pin::RBX,
        pin::R8,
        pin::R9,
        pin::R10,
        pin::R11,
    ]);
    let mut config = LifterConfig::default();
    config.address_mode = AddressMode::Direct;
    config.block_link = Some(BlockLinkConfig::new(65536).with_ways(4).pinned(abi));
    config.link_cells = std::env::var("CELLS").is_ok();
    config.use_vector_xmm = true;
    config.total_store_order = std::env::var("TSO").is_ok();
    config.strict_resume = true;

    let lifted = lift_to_code::<X86_64>(code, 0x1_0000, config).expect("lift");
    if std::env::var("IR").is_ok() {
        println!("{}", lifted.func.display());
    }

    let mut flags = settings::builder();
    flags.set("opt_level", "speed").unwrap();
    flags.set("preserve_frame_pointers", "true").unwrap();
    let isa = microlift::cranelift_native::builder()
        .unwrap()
        .finish(settings::Flags::new(flags))
        .unwrap();
    let mut ctx = Context::for_function(lifted.func);
    ctx.set_disasm(true);
    let compiled = ctx
        .compile(&*isa, &mut ControlPlane::default())
        .expect("compile");
    println!("{}", compiled.vcode.as_ref().unwrap());
    println!("bytes: {}", compiled.code_buffer().len());
}

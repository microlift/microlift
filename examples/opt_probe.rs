//! Lifts hex-encoded x86-64 bytes and prints the host code size and lift/compile times.
//! `IR=1` prints the IR, `ASM=1` the host code, `DFE=1` enables dead flag elimination, `FP=1` runs
//! the guest under the host's floating-point environment (`FP=baseline` without FEAT_AFP).
use microlift::arch::x86_64::X86_64;
use microlift::core::fpenv::FpEnvironment;
use microlift::core::{AddressMode, LifterConfig, lift_to_code};
use microlift::cranelift_codegen::{
    Context, control::ControlPlane, settings, settings::Configurable,
};

fn main() {
    let hex = std::env::args().nth(1).expect("hex bytes");
    let copies: usize = std::env::args().nth(2).map_or(1, |n| n.parse().unwrap());
    let code: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect::<Vec<u8>>()
        .repeat(copies);
    let mut config = LifterConfig::default();
    config.address_mode = AddressMode::Direct;
    config.use_vector_xmm = true;
    config.eliminate_dead_flags = std::env::var("DFE").is_ok();
    let fp_environment = match std::env::var("FP").as_deref() {
        Ok("baseline") if FpEnvironment::host().uses_afp() => FpEnvironment::Native { afp: false },
        Ok(_) => FpEnvironment::host(),
        Err(_) => FpEnvironment::Emulated,
    };
    config.fp_environment = fp_environment;
    let start = std::time::Instant::now();
    let lifted = lift_to_code::<X86_64>(&code, 0x1_0000, config).expect("lift");
    let lift_time = start.elapsed();
    if std::env::var("IR").is_ok() {
        println!("{}", lifted.func.display());
    }
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").unwrap();
    fp_environment.configure(&mut flags);
    let mut isa = microlift::cranelift_native::builder().unwrap();
    for (name, value) in fp_environment.isa_settings() {
        isa.set(name, value).unwrap();
    }
    let isa = isa.finish(settings::Flags::new(flags)).unwrap();
    let mut ctx = Context::for_function(lifted.func);
    ctx.set_disasm(true);
    let start = std::time::Instant::now();
    let compiled = ctx
        .compile(&*isa, &mut ControlPlane::default())
        .expect("compile");
    if std::env::var("ASM").is_ok() {
        println!("{}", compiled.vcode.as_ref().unwrap());
    }
    let compile_time = start.elapsed();
    println!(
        "bytes: {} lift: {lift_time:?} compile: {compile_time:?}",
        compiled.code_buffer().len()
    );
}

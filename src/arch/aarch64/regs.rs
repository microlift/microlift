//! aarch64 register file: SSA-variable mapping, NZCV flags, dirty tracking, context offsets.

use crate::arch::aarch64::context::Aarch64RegisterContext;
use crate::core::LifterConfig;
use cranelift::prelude::*;
use cranelift_frontend::{FunctionBuilder, Variable};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Nzcv {
    N,
    Z,
    C,
    V,
}

/// X0-X30 in order; iterate this, not `Aarch64RegState::gprs`, for deterministic sync.
pub const GPR_ORDER: [u16; 31] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30,
];

/// Names of [`GPR_ORDER`], for alias-region descriptions.
pub const GPR_NAMES: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];

/// Names of [`FLAG_ORDER`].
pub const FLAG_NAMES: [&str; 4] = ["n", "z", "c", "v"];

/// Fixed order: `HashMap` iteration would change `.text` between lifts of identical bytes.
pub const FLAG_ORDER: [Nzcv; 4] = [Nzcv::N, Nzcv::Z, Nzcv::C, Nzcv::V];

/// XZR/WZR index; reads yield 0, writes are discarded.
pub const ZR: u16 = 31;

pub const V_COUNT: usize = 32;
pub const V_NAMES: [&str; V_COUNT] = [
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
];

/// What the last instruction to write every flag computed them from.
#[derive(Debug, Clone, Copy)]
pub(crate) enum FlagOrigin {
    Subtract {
        lhs: Value,
        rhs: Value,
        result: Value,
    },
    Add {
        lhs: Value,
        rhs: Value,
        result: Value,
    },
    /// C and V are clear.
    Logical { result: Value },
    /// Of floating-point values.
    Compare { lhs: Value, rhs: Value },
}

/// The condition of a conditional compare, and the flags it leaves where that fails.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlagGuard {
    pub holds: Value,
    pub fails: Value,
    pub nzcv: u8,
}

/// Only valid in the block that recorded it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlagSource {
    pub origin: FlagOrigin,
    pub guard: Option<FlagGuard>,
}

pub struct Aarch64RegState {
    /// Packed I64X2, or the low half when v_hi is present.
    pub v: [Variable; V_COUNT],
    pub v_hi: Option<[Variable; V_COUNT]>,
    pub(crate) lazy_flags: Option<[Variable; 3]>,
    pub(crate) flags_dirty: bool,
    pub(crate) flag_source: Option<FlagSource>,
    /// X0-X30; XZR is not stored.
    pub gprs: HashMap<u16, Variable>,
    pub sp: Variable,
    pub flags: HashMap<Nzcv, Variable>,
    pub tpidr_el0: Variable,
    pub context_ptr: Variable,
    pub image_base: Variable,
}

impl Aarch64RegState {
    pub fn new(builder: &mut FunctionBuilder) -> Self {
        Self::from_config(builder, &LifterConfig::default())
    }

    pub fn from_config(builder: &mut FunctionBuilder, config: &LifterConfig) -> Self {
        let mut gprs = HashMap::new();
        for i in 0u16..31 {
            gprs.insert(i, builder.declare_var(types::I64));
        }

        let sp = builder.declare_var(types::I64);

        let mut flags = HashMap::new();
        for &flag in &[Nzcv::N, Nzcv::Z, Nzcv::C, Nzcv::V] {
            flags.insert(flag, builder.declare_var(types::I8));
        }

        let tpidr_el0 = builder.declare_var(types::I64);
        let context_ptr = builder.declare_var(types::I64);
        let image_base = builder.declare_var(types::I64);

        Self {
            v: std::array::from_fn(|_| {
                builder.declare_var(if config.use_vector_xmm {
                    types::I64X2
                } else {
                    types::I64
                })
            }),
            v_hi: (!config.use_vector_xmm)
                .then(|| std::array::from_fn(|_| builder.declare_var(types::I64))),
            lazy_flags: crate::core::pinned_abi_for::<super::Aarch64>(config)
                .filter(|abi| abi.contains(super::pin::LAZY_FLAGS[0]))
                .map(|_| std::array::from_fn(|_| builder.declare_var(types::I64))),
            flags_dirty: false,
            flag_source: None,
            gprs,
            sp,
            flags,
            tpidr_el0,
            context_ptr,
            image_base,
        }
    }

    pub fn v_offset(reg: u16) -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, v) as i32
            + i32::from(reg) * size_of::<[u64; 2]>() as i32
    }

    pub fn get_gpr_offset(reg: u16) -> i32 {
        let base = std::mem::offset_of!(Aarch64RegisterContext, x) as i32;
        base + (reg as i32) * 8
    }

    pub fn get_sp_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, sp) as i32
    }

    pub fn get_flag_offset(flag: Nzcv) -> i32 {
        match flag {
            Nzcv::N => std::mem::offset_of!(Aarch64RegisterContext, n) as i32,
            Nzcv::Z => std::mem::offset_of!(Aarch64RegisterContext, z) as i32,
            Nzcv::C => std::mem::offset_of!(Aarch64RegisterContext, c) as i32,
            Nzcv::V => std::mem::offset_of!(Aarch64RegisterContext, vf) as i32,
        }
    }

    pub fn get_tpidr_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, tpidr_el0) as i32
    }
}

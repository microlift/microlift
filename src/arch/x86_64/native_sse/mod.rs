//! Bind floating-point arithmetic to the actual output ISA, which can differ from the
//! machine doing the lifting. The standalone CLIF function retains its portable path.
mod a64;
mod lift;
mod x64;

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::core::{HelperFunction, LiftedCode};
use cranelift::prelude::*;
use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{
    BlockArg, BlockCall, Endianness, ExtFuncData, ExternalName, FuncRef, Function, Inst,
    InstructionData, Opcode, UserExternalName, UserFuncName,
};
use cranelift_codegen::isa::CallConv;
use target_lexicon::{Aarch64Architecture, Architecture};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Ss,
    Sd,
    Ps,
    Pd,
}

impl Shape {
    fn ty(self) -> Type {
        match self {
            Self::Ss => types::F32,
            Self::Sd => types::F64,
            Self::Ps => types::F32X4,
            Self::Pd => types::F64X2,
        }
    }
}

// FunctionParameters travel with a bare Function and are excluded from the CLIF
// stencil cache key. An unreferenced name allocates no linker symbol or relocation.
const SITE_NAMESPACE: u32 = 0x5353_4500;

pub(crate) fn is_site(name: &UserExternalName) -> bool {
    name.namespace & !0x7f == SITE_NAMESPACE && (name.namespace & 0x7f) >> 4 <= Op::Sqrt as u32
}

const STAMP_LOW: u32 = SITE_NAMESPACE + 0x80;
const STAMP_HIGH: u32 = SITE_NAMESPACE + 0x81;

pub(crate) fn is_metadata(name: &UserExternalName) -> bool {
    is_site(name) || matches!(name.namespace, STAMP_LOW | STAMP_HIGH)
}

// Callers may edit a returned Function. Its actual IR takes precedence over an
// arithmetic site recorded before the edit. An ABI change alone keeps the sites valid.
fn body_fingerprint(func: &Function) -> u64 {
    let mut hash = DefaultHasher::new();
    func.layout.hash(&mut hash);
    func.dfg.hash(&mut hash);
    func.global_values.hash(&mut hash);
    hash.finish()
}

pub(crate) fn seal(func: &mut Function) {
    if func.params.user_named_funcs().values().any(is_site) {
        let fingerprint = body_fingerprint(func);
        for (namespace, index) in [
            (STAMP_LOW, fingerprint as u32),
            (STAMP_HIGH, (fingerprint >> 32) as u32),
        ] {
            func.declare_imported_user_function(UserExternalName { namespace, index });
        }
    }
}

fn mark(func: &mut Function, entry: Block, op: Op, shape: Shape, host_nan: bool, split: bool) {
    let tag = (op as u32) << 4 | (shape as u32) << 2 | (host_nan as u32) << 1 | split as u32;
    func.declare_imported_user_function(UserExternalName {
        namespace: SITE_NAMESPACE | tag,
        index: entry.as_u32(),
    });
}

// A PIC image deduplicates helpers by symbol across all of its regions.
macro_rules! shape_names {
    ($stem:literal, $mode:literal) => {
        [
            concat!("__microlift_hw_sse_", $stem, "ss", $mode),
            concat!("__microlift_hw_sse_", $stem, "sd", $mode),
            concat!("__microlift_hw_sse_", $stem, "ps", $mode),
            concat!("__microlift_hw_sse_", $stem, "pd", $mode),
        ]
    };
}
macro_rules! op_names {
    ($mode:literal) => {
        [
            shape_names!("add", $mode),
            shape_names!("sub", $mode),
            shape_names!("mul", $mode),
            shape_names!("div", $mode),
            shape_names!("sqrt", $mode),
        ]
    };
}
const NAMES: [[[&str; 4]; 5]; 2] = [op_names!(""), op_names!("_host_nan")];

/// Recover the native result edge while the marked portable branch is intact.
/// An embedder is free to run its own control-flow optimizations before binding.
fn result_edge(func: &Function, entry: Block) -> Option<(Inst, BlockCall)> {
    if !func.dfg.block_is_valid(entry) || !func.layout.is_block_inserted(entry) {
        return None;
    }
    let term = func.layout.last_inst(entry)?;
    let InstructionData::Brif { arg, blocks, .. } = func.dfg.insts[term] else {
        return None;
    };
    let condition = func.dfg.value_def(func.dfg.resolve_aliases(arg)).inst()?;
    if !matches!(func.dfg.insts[condition], InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } if imm.bits() == 0)
    {
        return None;
    }
    let mut success = blocks[0];
    // split_argument_edges can move the passthrough operands onto a dedicated jump.
    if success.len(&func.dfg.value_lists) == 0 {
        let edge = success.block(&func.dfg.value_lists);
        let jump = func.layout.first_inst(edge)?;
        if func.layout.last_inst(edge) != Some(jump) {
            return None;
        }
        let InstructionData::Jump { destination, .. } = func.dfg.insts[jump] else {
            return None;
        };
        success = destination;
    }
    Some((term, success))
}

pub(crate) type Bodies = HashMap<&'static str, Vec<u8>>;

pub(crate) fn bind(code: &mut LiftedCode, arch: Architecture, colocated: bool) -> Bodies {
    let mut bodies = Bodies::new();
    let arm = match arch {
        Architecture::X86_64 | Architecture::X86_64h => false,
        Architecture::Aarch64(Aarch64Architecture::Aarch64) => true,
        _ => return bodies,
    };
    let func = &mut code.func;
    let sites: Vec<_> = func
        .params
        .user_named_funcs()
        .values()
        .filter(|n| is_site(n))
        .cloned()
        .collect();
    if sites.is_empty() {
        return bodies;
    }
    let fingerprint = body_fingerprint(func);
    let has_stamp = |namespace, index| {
        func.params
            .user_named_funcs()
            .values()
            .any(|n| n.namespace == namespace && n.index == index)
    };
    if !has_stamp(STAMP_LOW, fingerprint as u32)
        || !has_stamp(STAMP_HIGH, (fingerprint >> 32) as u32)
    {
        return bodies;
    }
    let mut callees = HashMap::<&str, FuncRef>::new();
    let first = code.imports.len() + code.helpers.len();
    for site in sites {
        let tag = site.namespace & 0x7f;
        let op = [Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Sqrt][(tag >> 4) as usize];
        let shape = [Shape::Ss, Shape::Sd, Shape::Ps, Shape::Pd][((tag >> 2) & 3) as usize];
        let split = tag & 1 != 0;
        let host_nan = arm && tag & 2 != 0;
        let name = NAMES[host_nan as usize][op as usize][shape as usize];
        let entry = Block::from_u32(site.index);
        let Some((term, success)) = result_edge(func, entry) else {
            continue;
        };
        let dest = success.block(&func.dfg.value_lists);
        let mut args: Vec<_> = success.args(&func.dfg.value_lists).collect();
        let params = func.dfg.block_params(entry).to_vec();
        let inputs = if split { 4 } else { 2 };
        let outputs = if split { 2 } else { 1 };
        if params.len() <= inputs
            || args.len() < outputs
            || split && !shape.ty().is_vector()
            || func.dfg.value_type(params[inputs]) != types::I64
            || params[..inputs]
                .iter()
                .any(|v| func.dfg.value_type(*v) != if split { types::I64 } else { shape.ty() })
            || (0..outputs).any(|i| args[i] != BlockArg::Value(params[i]))
        {
            continue;
        }

        let callee = *callees.entry(name).or_insert_with(|| {
            let mut sig = Signature::new(CallConv::SystemV);
            sig.params
                .extend([shape.ty(), shape.ty(), types::I64].map(AbiParam::new));
            sig.returns.push(AbiParam::new(shape.ty()));
            let index = (code.imports.len() + code.helpers.len()) as u32;
            let signature = func.import_signature(sig.clone());
            let symbol = func.declare_imported_user_function(UserExternalName {
                namespace: 0,
                index,
            });
            code.helpers.push(HelperFunction {
                name,
                func: Function::with_name_signature(UserFuncName::user(0, index), sig),
            });
            bodies.insert(
                name,
                if arm {
                    a64::code(op, shape, host_nan)
                } else {
                    x64::code(op, shape)
                },
            );
            func.import_function(ExtFuncData {
                name: ExternalName::user(symbol),
                signature,
                colocated,
                patchable: false,
            })
        });
        let loc = func.srcloc(term);
        let mut pos = FuncCursor::new(func).at_inst(term);
        pos.set_srcloc(loc);
        let (a, b) = if split {
            let mut pack = |lo, hi| {
                let v = pos.ins().scalar_to_vector(types::I64X2, lo);
                let v = pos.ins().insertlane(v, hi, 1);
                pos.ins().bitcast(
                    shape.ty(),
                    MemFlagsData::new().with_endianness(Endianness::Little),
                    v,
                )
            };
            (pack(params[0], params[1]), pack(params[2], params[3]))
        } else {
            (params[0], params[1])
        };
        let call = pos.ins().call(callee, &[a, b, params[inputs]]);
        let result = pos.func.dfg.first_result(call);
        if split {
            let pair = pos.ins().bitcast(
                types::I64X2,
                MemFlagsData::new().with_endianness(Endianness::Little),
                result,
            );
            args[0] = pos.ins().extractlane(pair, 0).into();
            args[1] = pos.ins().extractlane(pair, 1).into();
        } else {
            args[0] = result.into();
        }
        func.replace(term).jump(dest, &args);
    }
    if !bodies.is_empty()
        && let Some(thunk) = &mut code.entry_thunk
    {
        // Native helpers are declared immediately before the body, moving the pinned thunk's target.
        let old = thunk
            .params
            .user_named_funcs()
            .iter()
            .find_map(|(r, n)| (n.namespace == 0 && n.index as usize == first).then_some(r));
        if let Some(r) = old {
            thunk.params.reset_user_func_name(
                r,
                UserExternalName {
                    namespace: 0,
                    index: (first + bodies.len()) as u32,
                },
            );
        }
    }
    bodies
}

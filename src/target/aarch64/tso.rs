//! x86 total store order from load-acquire and store-release, which cost a fraction of the
//! barriers they replace. Barriers ([`crate::core::tso`]) remain where an access has no such
//! form: 16-byte stores, which the guest may count on being atomic, and memory a loop stores
//! to and reads back.

use super::TsoConfig;
use crate::core::tso::{Entered, order_accesses};
use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::entity::EntitySet;
use cranelift_codegen::flowgraph::ControlFlowGraph;
use cranelift_codegen::ir::{
    AliasRegion, Block, Function, Inst, InstBuilder, InstructionData, Opcode, Type, Value,
    ValueDef, types,
};

/// A loop that accesses guest memory in one block only.
#[derive(Clone, Copy)]
struct Loop {
    /// Takes the loop's arguments: that block, or the interrupt check before it.
    head: Block,
    /// Goes back to `head`.
    back: Block,
}

fn loop_of(
    func: &Function,
    cfg: &ControlFlowGraph,
    guest: AliasRegion,
    block: Block,
) -> Option<Loop> {
    let find = |head| back_edge(func, cfg, block, head).map(|back| Loop { head, back });
    find(block).or_else(|| {
        cfg.pred_iter(block)
            .map(|pred| pred.block)
            .filter(|&head| {
                !func.layout.block_insts(head).any(|inst| {
                    func.dfg.insts[inst].alias_region(&func.dfg) == Some(guest)
                        || settles(func, inst)
                })
            })
            .find_map(find)
    })
}

/// The block that goes from `block` to `head`: itself, or the single jump that Microlift may
/// put there to carry block arguments.
fn back_edge(func: &Function, cfg: &ControlFlowGraph, block: Block, head: Block) -> Option<Block> {
    cfg.succ_iter(block).find_map(|succ| {
        if succ == head {
            return Some(block);
        }
        let mut insts = func.layout.block_insts(succ);
        (insts
            .next()
            .is_some_and(|i| func.dfg.insts[i].opcode() == Opcode::Jump)
            && insts.next().is_none()
            && cfg.succ_iter(succ).next() == Some(head)
            && cfg.pred_iter(succ).count() == 1)
            .then_some(succ)
    })
}

fn is_wide_store(func: &Function, inst: Inst) -> bool {
    func.dfg.insts[inst].opcode() == Opcode::Store
        && access_type(func, inst).bytes() > types::I64.bytes()
}

/// Is a barrier behind each load of a loop cheaper than an acquire? With no store to wait
/// for it costs little, while an acquire adds a second access, or two for a vector.
fn loads_prefer_barriers(func: &Function, block: Block, ops: &[Inst]) -> bool {
    let quiet = !func.layout.block_insts(block).any(|i| settles(func, i));
    let is_load = |&i: &Inst| func.dfg.insts[i].opcode() == Opcode::Load;
    quiet
        && ops.iter().all(is_load)
        && match *ops {
            // An aligned byte needs no check.
            [only] if access_type(func, only) == types::I8 => false,
            [_] => true,
            _ => {
                let vector = |&i: &Inst| access_type(func, i).bytes() > types::I64.bytes();
                ops.iter().any(vector) || dependent_loads(func, block, ops)
            }
        }
}

/// Does the address of one of `loads` come from another?
fn dependent_loads(func: &Function, block: Block, loads: &[Inst]) -> bool {
    let mut dependent = EntitySet::<Value>::new();
    let mut loads = loads.iter().peekable();
    for inst in func.layout.block_insts(block) {
        let args = func.dfg.inst_args(inst);
        let uses_load = (args.iter()).any(|&v| dependent.contains(func.dfg.resolve_aliases(v)));
        let load = loads.next_if_eq(&&inst).is_some();
        if load && uses_load {
            return true;
        }
        if load || uses_load {
            for &value in func.dfg.inst_results(inst) {
                dependent.insert(value);
            }
        }
    }
    false
}

/// Does `inst` order every guest access around it: a guest fence or locked instruction?
fn is_ordering(func: &Function, inst: Inst) -> bool {
    let opcode = func.dfg.insts[inst].opcode();
    opcode == Opcode::Fence
        || (opcode.can_load()
            && opcode.can_store()
            && !opcode.is_call()
            && !matches!(opcode, Opcode::LoadOrdered | Opcode::StoreOrdered))
}

/// Does `inst` order what came before it, or end what is known of it as a call does? A
/// tail call does neither: what it enters relies on the loads before it.
fn settles(func: &Function, inst: Inst) -> bool {
    let opcode = func.dfg.insts[inst].opcode();
    is_ordering(func, inst) || (opcode.is_call() && !opcode.is_return())
}

/// The blocks that settle a pending load before they access guest memory. A loop that
/// never does either is left out.
fn settling_blocks(
    func: &Function,
    cfg: &ControlFlowGraph,
    guest: AliasRegion,
    blocks: &[Block],
) -> EntitySet<Block> {
    let mut settling = EntitySet::new();
    for &block in blocks.iter().rev() {
        let first = func.layout.block_insts(block).find_map(|inst| {
            let data = &func.dfg.insts[inst];
            let accesses = data.alias_region(&func.dfg) == Some(guest);
            match settles(func, inst) {
                true => Some(true),
                false => (accesses || data.opcode().is_return()).then_some(false),
            }
        });
        let settled = first.unwrap_or_else(|| {
            let mut succs = cfg.succ_iter(block).peekable();
            succs.peek().is_some() && succs.all(|succ| settling.contains(succ))
        });
        if settled {
            settling.insert(block);
        }
    }
    settling
}

/// The loads of `block` that need no order of their own: something settles them before the
/// next access. `after` says whether what follows the block does.
fn settled_loads(func: &Function, block: Block, ops: &[Inst], after: bool) -> EntitySet<Inst> {
    let mut settled = EntitySet::new();
    let mut last = None;
    let mut ops = ops.iter().peekable();
    for inst in func.layout.block_insts(block) {
        if ops.next_if_eq(&&inst).is_some() {
            last = (func.dfg.insts[inst].opcode() == Opcode::Load).then_some(inst);
        } else if settles(func, inst) {
            settled.extend(last.take());
        }
    }
    if after {
        settled.extend(last);
    }
    settled
}

fn access_type(func: &Function, inst: Inst) -> Type {
    let dfg = &func.dfg;
    let value = if dfg.insts[inst].opcode().can_store() {
        dfg.inst_args(inst)[0]
    } else {
        dfg.first_result(inst)
    };
    dfg.value_type(value)
}

/// The address an ordinary load or store accesses.
fn address(func: &Function, inst: Inst) -> (Value, i64) {
    let base = *func.dfg.inst_args(inst).last().unwrap();
    let offset = func.dfg.insts[inst].load_store_offset().unwrap();
    (func.dfg.resolve_aliases(base), offset.into())
}

/// Order the accesses of `func` to `guest` as x86 does.
///
/// `string_stores` are the stores REP MOVS and REP STOS make, each in a loop of its own.
/// They can reorder within one instruction (Intel SDM vol. 3, "Fast-String Operation and
/// Out-of-Order Stores"); its loads still need acquire.
pub(crate) fn order_guest_memory(
    func: &mut Function,
    guest: AliasRegion,
    config: TsoConfig,
    pinned: bool,
    string_stores: &EntitySet<Inst>,
) {
    // A host that calls a region directly may come from anywhere, whatever it promises of thunks.
    let entered = match pinned && config.host_orders_loads {
        true => Entered::WithLoadsOrdered,
        false => Entered::Anywhere,
    };
    let cfg = ControlFlowGraph::with_function(func);
    if config.ordered_accesses {
        let unordered = use_ordered_accesses(func, &cfg, guest, string_stores);
        order_accesses(func, &cfg, guest, entered, &unordered);
    } else {
        order_accesses(func, &cfg, guest, entered, &EntitySet::new());
    }
    if config.atomic_pairs {
        order_vector_copies(func, &cfg, guest);
    }
}

/// Make each access that can order itself do so where that is cheaper than a barrier.
/// Returns the string stores that were left unordered, behind a barrier before their loop.
fn use_ordered_accesses(
    func: &mut Function,
    cfg: &ControlFlowGraph,
    guest: AliasRegion,
    string_stores: &EntitySet<Inst>,
) -> EntitySet<Inst> {
    let blocks: Vec<_> = func.layout.blocks().collect();
    let settling = settling_blocks(func, cfg, guest, &blocks);
    let mut unordered = EntitySet::new();
    for block in blocks {
        forward_stores(func, block, guest);
        let ops: Vec<Inst> = func
            .layout
            .block_insts(block)
            .filter(|&inst| {
                let data = &func.dfg.insts[inst];
                matches!(data.opcode(), Opcode::Load | Opcode::Store)
                    && data.alias_region(&func.dfg) == Some(guest)
            })
            .collect();
        let around = loop_of(func, cfg, guest, block);
        if let Some(Loop { head, back }) = around
            && head == block
            && let Some(&store) = ops.iter().find(|&&inst| string_stores.contains(inst))
        {
            unordered.insert(store);
            // Once before the loop, not every time around it.
            let mut cursor = FuncCursor::new(func);
            for pred in cfg.pred_iter(block).filter(|p| p.block != back) {
                cursor.goto_inst(pred.inst);
                cursor.ins().fence();
            }
        }
        if around.is_some_and(|around| {
            accumulates_in_memory(func, block, around, &ops)
                || loads_prefer_barriers(func, block, &ops)
        }) {
            continue;
        }
        let mut succs = cfg.succ_iter(block);
        let settled = settled_loads(func, block, &ops, succs.all(|s| settling.contains(s)));
        // A store-release of each half would let others see one without the other. Decided
        // before any store changes.
        let barrier: Vec<bool> = (ops.iter())
            .map(|&inst| is_wide_store(func, inst) && !unordered.contains(inst))
            .collect();
        for (n, &inst) in ops.iter().enumerate() {
            let before_barrier = barrier.get(n + 1).is_some_and(|&next| next);
            if settled.contains(inst)
                || unordered.contains(inst)
                || barrier[n]
                || !has_ordered_form(func, inst, before_barrier)
            {
                continue;
            }
            match &mut func.dfg.insts[inst] {
                InstructionData::Load { opcode, .. } => *opcode = Opcode::LoadOrdered,
                InstructionData::Store { opcode, .. } => *opcode = Opcode::StoreOrdered,
                _ => unreachable!(),
            }
        }
    }
    unordered
}

/// Can `inst` order itself, and is that cheaper than a barrier? `before_barrier` says
/// whether the next access needs one anyway, which orders a load for nothing.
fn has_ordered_form(func: &Function, inst: Inst, before_barrier: bool) -> bool {
    let ty = access_type(func, inst);
    ty.bytes() <= types::I64.bytes() || ty.is_vector() && !before_barrier
}

/// Does each turn of a loop load what the last one stored?
///
/// No core forwards from a store-release, so such a loop would wait for every store to
/// reach the cache. An ordinary store and load behind a barrier forward.
fn accumulates_in_memory(func: &Function, block: Block, around: Loop, ops: &[Inst]) -> bool {
    let stored: Vec<_> = ops
        .iter()
        .filter(|&&i| func.dfg.insts[i].opcode() == Opcode::Store)
        .map(|&i| address(func, i))
        .collect();
    ops.iter().any(|&i| {
        let at = address(func, i);
        func.dfg.insts[i].opcode() == Opcode::Load
            && stored.contains(&at)
            && is_loop_invariant(func, block, around, at.0)
    })
}

fn is_loop_invariant(func: &Function, block: Block, around: Loop, value: Value) -> bool {
    let Loop { head, back } = around;
    let params = func.dfg.block_params(head);
    if let Some(index) = params.iter().position(|&param| param == value) {
        let jump = func.layout.last_inst(back).unwrap();
        return func.dfg.insts[jump]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            .iter()
            .filter(|dest| dest.block(&func.dfg.value_lists) == head)
            .all(|dest| {
                dest.args(&func.dfg.value_lists)
                    .nth(index)
                    .and_then(|arg| arg.as_value())
                    .is_some_and(|arg| func.dfg.resolve_aliases(arg) == value)
            });
    }
    let defined_in = match func.dfg.value_def(value) {
        ValueDef::Result(def, _) => func.layout.inst_block(def),
        ValueDef::Param(def, _) => Some(def),
        ValueDef::Union(..) => return false,
    };
    defined_in != Some(block) && defined_in != Some(head)
}

/// Give a load the value an earlier store in its block put there, as a store buffer would.
fn forward_stores(func: &mut Function, block: Block, guest: AliasRegion) {
    // The stores since the last access that may have overwritten them, all from one base.
    let mut stores: Vec<(Value, i64, Value)> = Vec::new();
    let mut next = func.layout.first_inst(block);
    while let Some(inst) = next {
        next = func.layout.next_inst(inst);
        let data = &func.dfg.insts[inst];
        let opcode = data.opcode();
        if opcode.is_call() || opcode == Opcode::Fence {
            stores.clear();
        }
        if data.alias_region(&func.dfg) != Some(guest) || !(opcode.can_load() || opcode.can_store())
        {
            continue;
        }
        if !matches!(opcode, Opcode::Load | Opcode::Store) {
            stores.clear();
            continue;
        }
        let (base, offset) = address(func, inst);
        let ty = access_type(func, inst);
        if opcode == Opcode::Store {
            let bytes = |ty: Type| i64::from(ty.bytes());
            let end = offset + bytes(ty);
            stores.retain(|&(other, at, value)| {
                let size = bytes(func.dfg.value_type(value));
                other == base && (at + size <= offset || end <= at)
            });
            let value = func.dfg.resolve_aliases(func.dfg.inst_args(inst)[0]);
            stores.push((base, offset, value));
        } else if let Some(&(.., value)) = stores.iter().find(|&&(other, at, value)| {
            (other, at) == (base, offset) && func.dfg.value_type(value) == ty
        }) {
            replace_load(func, inst, value);
        }
    }
}

/// Use `value` for what `load` loads.
fn replace_load(func: &mut Function, load: Inst, value: Value) {
    let loaded = func.dfg.first_result(load);
    func.layout.remove_inst(load);
    func.dfg.clear_results(load);
    func.dfg.change_to_alias(loaded, value);
}

/// Store an aligned 16-byte vector a loop copies in one single-copy atomic access.
fn order_vector_copies(func: &mut Function, cfg: &ControlFlowGraph, guest: AliasRegion) {
    let quiet = |block: Block| {
        let mut insts = func.layout.block_insts(block);
        insts.all(|i| func.dfg.insts[i].alias_region(&func.dfg) != Some(guest))
    };
    let mut stores = Vec::new();
    for block in func.layout.blocks() {
        // The way back may pass a block that carries arguments and a check at the loop's head.
        let loops = cfg.succ_iter(block).any(|succ| {
            succ == block
                || quiet(succ)
                    && cfg.succ_iter(succ).any(|next| {
                        next == block || quiet(next) && cfg.succ_iter(next).any(|b| b == block)
                    })
        });
        if !loops {
            continue;
        }
        let mut load = None;
        for inst in func.layout.block_insts(block) {
            let data = &func.dfg.insts[inst];
            if data.alias_region(&func.dfg) != Some(guest) {
                continue;
            }
            if data.opcode() == Opcode::Load {
                load = Some(inst);
            } else if data.opcode() == Opcode::Store
                && let Some(src) = load.take()
            {
                let value = func.dfg.inst_args(inst)[0];
                // Leave a single instruction's internal loop (REP MOVS) alone.
                if value == func.dfg.first_result(src)
                    && func.dfg.value_type(value) == types::I64X2
                    && func.srcloc(inst) != func.srcloc(src)
                {
                    stores.push(inst);
                }
            } else {
                load = None;
            }
        }
    }

    // An aligned general-register STP is single-copy atomic under LSE2, as x86
    // makes aligned 16-byte stores when it reports AVX. Not an exclusive or an
    // atomic: Apple silicon faults on those in non-cacheable memory, such as a
    // write-combined GPU buffer. Keep every fence.
    let mut c = FuncCursor::new(func);
    for inst in stores.into_iter().rev() {
        c.goto_inst(inst);
        c.use_srcloc(inst);
        let dfg = &c.func.dfg;
        let flags = dfg.insts[inst].memflags_data(dfg).unwrap();
        let offset = dfg.insts[inst].load_store_offset().unwrap();
        let value = dfg.inst_args(inst)[0];
        let base = dfg.inst_args(inst)[1];
        let fast = c.func.dfg.make_block();
        let slow = c.func.dfg.make_block();
        let join = c.func.dfg.make_block();
        let addr = if offset == 0 {
            base
        } else {
            c.ins().iadd_imm_s(base, i64::from(offset))
        };
        let low = c.ins().band_imm_u(addr, i64::from(types::I128.bytes() - 1));
        c.ins().brif(low, slow, &[], fast, &[]);
        c.insert_block(fast);
        let lo = c.ins().extractlane(value, 0);
        let hi = c.ins().extractlane(value, 1);
        let wide = c.ins().iconcat(lo, hi);
        c.ins().store(flags, wide, addr, 0);
        c.ins().jump(join, &[]);
        c.insert_block(slow);
        c.func.layout.set_cold(slow);
        c.next_inst();
        c.ins().jump(join, &[]);
        c.insert_block(join);
    }
}

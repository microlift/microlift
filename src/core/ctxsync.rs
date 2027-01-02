//! Keeps context traffic off the paths that do not need it.
//!
//! A lift loads every register it writes anywhere at each entry and stores it at every exit.
//! This removes the stores of what the context already holds on the path they are on, and
//! moves the loads down to where their values are first needed, or removes them.
//!
//! A field holds what was last loaded from it or stored to it. Host code that is given the
//! context may change any field. Other host code leaves them alone: guest code it calls
//! back runs on a context of its own.

use std::ops::Range;

use cranelift_codegen::dominator_tree::DominatorTree;
use cranelift_codegen::entity::{EntityRef, SecondaryMap};
use cranelift_codegen::flowgraph::ControlFlowGraph;
use cranelift_codegen::ir::{Block, Function, Inst, InstructionData, Opcode, Value};
use cranelift_codegen::loop_analysis::LoopAnalysis;
use cranelift_codegen::packed_option::ReservedValue;
use cranelift_codegen::{FxHashMap, FxHashSet};

use crate::core::dce;

/// What a field holds at a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// No path to here has been looked at yet.
    Unvisited,
    Value(Value),
    /// Nothing that has a name here.
    Unknown,
}

enum Access {
    /// `inst` loads the value from the field or, if `store`, stores it there.
    Holds {
        field: usize,
        value: Value,
        inst: Inst,
        store: bool,
    },
    /// `inst` stores to part of the fields, or to more than one.
    Overlaps { fields: Range<usize>, inst: Inst },
    /// `inst` gives the context to host code.
    Call(Inst),
}

impl Access {
    fn inst(&self) -> Inst {
        match *self {
            Self::Holds { inst, .. } | Self::Overlaps { inst, .. } | Self::Call(inst) => inst,
        }
    }
}

/// What to take for granted where host code is given the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Calls {
    /// It may have written any field.
    WriteAny,
    /// A field that held what was loaded from it still does, unless it is loaded again: the
    /// lift reloads every register such code can change.
    AreReloadedAfter,
}

/// A context field, by offset and width in bytes.
pub(crate) type ByteField = (i32, i32);

/// The value that names what each field held when the region was entered.
pub(crate) type EntryValues = FxHashMap<ByteField, Value>;

/// What each context field holds at each point.
pub(crate) struct Fields {
    /// Ascending and disjoint.
    ranges: Vec<ByteField>,
    calls: Calls,
    /// The fields loaded from or stored to with more than one value.
    varying: Vec<bool>,
    /// What was loaded from some field.
    loaded: FxHashSet<Value>,
    /// Block by block, in order.
    accesses: Vec<Access>,
    /// Each block's part of `accesses`.
    by_block: SecondaryMap<Block, Range<usize>>,
    /// What each field holds where each block starts, by block and then by field.
    entering: Vec<Held>,
}

/// Removes and moves context accesses in `func`, whose context pointer is its first
/// parameter. `loads` are the loads of whole register state, which must be free of side
/// effects.
pub(crate) fn minimize(func: &mut Function, loads: &[Inst], entry: &EntryValues) {
    let fields = Fields::of_loads(func, loads, entry);
    if let Some(fields) = &fields {
        fields.remove_known_stores(func);
    }
    dce::remove_dead_params_and_loads(func, loads);
    if let Some(fields) = &fields {
        fields.sink_loads(func, loads);
    }
}

/// The fields `func` loads in its entry block before anything can have changed them.
pub(crate) fn entry_values(func: &Function) -> EntryValues {
    let mut values = EntryValues::default();
    let (Some(ctx), Some(entry)) = (context(func), func.layout.entry_block()) else {
        return values;
    };
    for inst in func.layout.block_insts(entry) {
        match access(func, ctx, inst) {
            Some((field, value, false)) => {
                values.entry(field).or_insert(value);
            }
            Some((_, _, true)) => break,
            None if uses(func, ctx, inst) => break,
            None => {}
        }
    }
    values
}

fn context(func: &Function) -> Option<Value> {
    let entry = func.layout.entry_block()?;
    func.dfg.block_params(entry).first().copied()
}

/// Whether `value` is an operand of `inst`, or passed to a block it branches to.
fn uses(func: &Function, value: Value, inst: Inst) -> bool {
    (func.dfg.inst_values(inst)).any(|used| func.dfg.resolve_aliases(used) == value)
}

/// The field `inst` loads or stores, the value, and whether it stores it.
fn access(func: &Function, ctx: Value, inst: Inst) -> Option<(ByteField, Value, bool)> {
    let (base, offset, value, store) = match func.dfg.insts[inst] {
        InstructionData::Load {
            opcode: Opcode::Load,
            arg,
            offset,
            ..
        } => (arg, offset, func.dfg.first_result(inst), false),
        InstructionData::Store {
            opcode: Opcode::Store,
            args: [value, base],
            offset,
            ..
        } => (base, offset, func.dfg.resolve_aliases(value), true),
        _ => return None,
    };
    let bytes = func.dfg.value_type(value).bytes() as i32;
    (func.dfg.resolve_aliases(base) == ctx).then_some(((offset.into(), bytes), value, store))
}

/// Whether anything but a load, a store, a call or a return uses the context's address.
fn escapes(func: &Function, ctx: Value) -> bool {
    (func.layout.blocks())
        .flat_map(|block| func.layout.block_insts(block))
        .any(|inst| {
            let opcode = func.dfg.insts[inst].opcode();
            !opcode.is_call()
                && !opcode.is_return()
                && uses(func, ctx, inst)
                && access(func, ctx, inst).is_none()
        })
}

impl Fields {
    /// The fields of `loads`. `None` if there are none, or if the context's address goes
    /// where accesses cannot be followed.
    fn of_loads(func: &Function, loads: &[Inst], entry: &EntryValues) -> Option<Self> {
        let ctx = context(func)?;
        let fields: Vec<ByteField> = (loads.iter())
            .filter(|&&load| func.layout.inst_block(load).is_some())
            .filter_map(|&load| access(func, ctx, load))
            .map(|(field, ..)| field)
            .collect();
        if fields.is_empty() || escapes(func, ctx) {
            return None;
        }
        Self::new(func, fields, entry, Calls::WriteAny)
    }

    /// What `ranges` hold throughout `func`, or `None` if they overlap.
    pub(crate) fn new(
        func: &Function,
        mut ranges: Vec<ByteField>,
        entry: &EntryValues,
        calls: Calls,
    ) -> Option<Self> {
        let ctx = context(func)?;
        ranges.sort_unstable();
        ranges.dedup();
        if ranges
            .windows(2)
            .any(|pair| pair[0].0 + pair[0].1 > pair[1].0)
        {
            return None;
        }
        let mut fields = Self {
            calls,
            varying: vec![false; ranges.len()],
            loaded: FxHashSet::default(),
            accesses: Vec::new(),
            by_block: SecondaryMap::new(),
            entering: Vec::new(),
            ranges,
        };
        let mut named: Vec<Option<Value>> = vec![None; fields.ranges.len()];
        for block in func.layout.blocks() {
            let first = fields.accesses.len();
            for inst in func.layout.block_insts(block) {
                if let Some((range, value, store)) = access(func, ctx, inst) {
                    fields.note(range, value, inst, store, &mut named);
                } else if func.dfg.insts[inst].opcode().is_call() && uses(func, ctx, inst) {
                    fields.accesses.push(Access::Call(inst));
                }
            }
            fields.by_block[block] = first..fields.accesses.len();
        }
        let at_entry = (fields.ranges.iter())
            .map(|range| {
                entry
                    .get(range)
                    .map_or(Held::Unknown, |&value| Held::Value(value))
            })
            .collect();
        fields.solve(func, at_entry);
        Some(fields)
    }

    /// Records a load or a store. `named` has the first value each field held.
    fn note(
        &mut self,
        range: ByteField,
        value: Value,
        inst: Inst,
        store: bool,
        named: &mut [Option<Value>],
    ) {
        if let Ok(field) = self.ranges.binary_search(&range) {
            self.varying[field] |= *named[field].get_or_insert(value) != value;
            if !store {
                self.loaded.insert(value);
            }
            self.accesses.push(Access::Holds {
                field,
                value,
                inst,
                store,
            });
        } else if store {
            let (offset, bytes) = range;
            let first = self.ranges.partition_point(|r| r.0 + r.1 <= offset);
            let end = self.ranges.partition_point(|r| r.0 < offset + bytes);
            if first < end {
                self.varying[first..end].fill(true);
                let fields = first..end;
                self.accesses.push(Access::Overlaps { fields, inst });
            }
        }
    }

    /// Whether `field` is loaded from or stored to with more than one value.
    pub(crate) fn varies(&self, field: usize) -> bool {
        self.varying[field]
    }

    pub(crate) fn index(&self, field: ByteField) -> Option<usize> {
        self.ranges.binary_search(&field).ok()
    }

    fn in_block(&self, block: Block) -> &[Access] {
        &self.accesses[self.by_block[block].clone()]
    }

    /// What every field holds where `block` starts.
    fn entering(&self, block: Block) -> &[Held] {
        let count = self.ranges.len();
        &self.entering[block.index() * count..][..count]
    }

    /// Whether `field` holds `value` in `block`, after the instructions `before` is true of.
    pub(crate) fn holds(
        &self,
        field: usize,
        value: Value,
        block: Block,
        before: impl Fn(Inst) -> bool,
    ) -> bool {
        let mut held = self.entering(block)[field];
        for access in (self.in_block(block).iter()).take_while(|access| before(access.inst())) {
            held = self.after(access, field, held);
        }
        held == Held::Value(value)
    }

    /// What `field` holds after `access`, if it held `held` before.
    fn after(&self, access: &Access, field: usize, held: Held) -> Held {
        match (access, held) {
            (
                &Access::Holds {
                    field: f, value, ..
                },
                _,
            ) if f == field => Held::Value(value),
            (Access::Overlaps { fields, .. }, _) if fields.contains(&field) => Held::Unknown,
            (Access::Call(_), Held::Value(value)) if !self.survives_calls(value) => Held::Unknown,
            _ => held,
        }
    }

    fn survives_calls(&self, value: Value) -> bool {
        self.calls == Calls::AreReloadedAfter && self.loaded.contains(&value)
    }

    fn apply(&self, access: &Access, held: &mut [Held]) {
        let touched = match access {
            &Access::Holds { field, .. } => field..field + 1,
            Access::Overlaps { fields, .. } => fields.clone(),
            Access::Call(_) => 0..held.len(),
        };
        for field in touched {
            held[field] = self.after(access, field, held[field]);
        }
    }

    fn solve(&mut self, func: &Function, at_entry: Vec<Held>) {
        let count = self.ranges.len();
        let blocks = func.dfg.num_blocks();
        self.entering = vec![Held::Unvisited; blocks * count];
        let Some(entry) = func.layout.entry_block() else {
            return;
        };
        self.entering[entry.index() * count..][..count].copy_from_slice(&at_entry);

        let cfg = ControlFlowGraph::with_function(func);
        let domtree = DominatorTree::with_function(func, &cfg);
        let edges = Edges::new(func);
        let mut leaving = vec![Held::Unvisited; blocks * count];
        // Fields no one parameter holds. Only ever added to, so the solution settles.
        let mut no_param = vec![false; blocks * count];
        let mut stale = vec![true; blocks];
        let mut held = Vec::with_capacity(count);
        loop {
            let mut changed = false;
            for &block in domtree.cfg_rpo() {
                if !std::mem::take(&mut stale[block.index()]) {
                    continue;
                }
                let row = block.index() * count..(block.index() + 1) * count;
                held.clear();
                held.extend_from_slice(&self.entering[row.clone()]);
                if block != entry {
                    let params = func.dfg.block_params(block);
                    for (field, held) in held.iter_mut().enumerate() {
                        if *held != Held::Unknown {
                            let no_param = &mut no_param[row.start + field];
                            let leaving = |from: Block| leaving[from.index() * count + field];
                            *held = edges.meet(block, params, leaving, no_param);
                        }
                    }
                    self.entering[row.clone()].copy_from_slice(&held);
                }
                for access in self.in_block(block) {
                    self.apply(access, &mut held);
                }
                if held != leaving[row.clone()] {
                    leaving[row].copy_from_slice(&held);
                    for next in cfg.succ_iter(block) {
                        stale[next.index()] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                return;
            }
        }
    }

    fn remove_known_stores(&self, func: &mut Function) {
        let blocks: Vec<Block> = func.layout.blocks().collect();
        for block in blocks {
            let mut held = self.entering(block).to_vec();
            for access in self.in_block(block) {
                if let &Access::Holds {
                    field,
                    value,
                    inst,
                    store: true,
                } = access
                    && held[field] == Held::Value(value)
                {
                    func.layout.remove_inst(inst);
                }
                self.apply(access, &mut held);
            }
        }
    }

    /// Moves each of `loads` to the last block that is on the way to all its uses, is in no loop
    /// the load is not in, and where the field still holds what the load read.
    fn sink_loads(&self, func: &mut Function, loads: &[Inst]) {
        let ctx = context(func).expect("it has fields");
        let cfg = ControlFlowGraph::with_function(func);
        let domtree = DominatorTree::with_function(func, &cfg);
        let mut loops = LoopAnalysis::new();
        loops.compute(func, &cfg, &domtree);

        let mut sinking: FxHashMap<Value, Option<Block>> = loads
            .iter()
            .filter(|&&load| func.layout.inst_block(load).is_some())
            .map(|&load| (func.dfg.first_result(load), None))
            .collect();
        for block in func
            .layout
            .blocks()
            .filter(|&block| domtree.is_reachable(block))
        {
            for inst in func.layout.block_insts(block) {
                for value in func.dfg.inst_values(inst) {
                    if let Some(target) = sinking.get_mut(&func.dfg.resolve_aliases(value)) {
                        *target = Some(match *target {
                            Some(before) => common_dominator(&domtree, before, block),
                            None => block,
                        });
                    }
                }
            }
        }

        for &load in loads {
            let Some(home) = func.layout.inst_block(load) else {
                continue;
            };
            let value = func.dfg.first_result(load);
            let (range, ..) = access(func, ctx, load).expect("it is a load of the context");
            let field = self.index(range).expect("it is a load of a field");
            let Some(mut target) = sinking[&value] else {
                continue;
            };
            let allowed = |block: Block| {
                let inner = loops.innermost_loop(block);
                inner.is_none_or(|inner| loops.is_in_loop(home, inner))
                    && self.entering(block)[field] == Held::Value(value)
            };
            while target != home && !allowed(target) {
                target = domtree
                    .idom(target)
                    .expect("the load's block dominates its uses");
            }
            if target != home {
                let first = func
                    .layout
                    .first_inst(target)
                    .expect("blocks have terminators");
                func.layout.remove_inst(load);
                func.layout.insert_inst(load, first);
            }
        }
    }
}

/// The branches to each block, with the values they pass.
struct Edges {
    /// Where each comes from, and its part of `args`.
    edges: SecondaryMap<Block, Vec<(Block, Range<usize>)>>,
    /// The reserved value where what is passed has no name.
    args: Vec<Value>,
}

impl Edges {
    fn new(func: &Function) -> Self {
        let mut this = Self {
            edges: SecondaryMap::new(),
            args: Vec::new(),
        };
        for from in func.layout.blocks() {
            let Some(inst) = func.layout.last_inst(from) else {
                continue;
            };
            let calls = func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables);
            for call in calls {
                let first = this.args.len();
                let args = call.args(&func.dfg.value_lists).map(|arg| {
                    (arg.as_value()).map_or(Value::reserved_value(), |value| {
                        func.dfg.resolve_aliases(value)
                    })
                });
                this.args.extend(args);
                let edge = (from, first..this.args.len());
                this.edges[call.block(&func.dfg.value_lists)].push(edge);
            }
        }
        this
    }

    /// What a field holds at the start of `block`: a parameter of it if one is passed what the
    /// field holds on every path, or the one value it holds on all of them. `leaving` is what
    /// it holds at the end of a block.
    fn meet(
        &self,
        block: Block,
        params: &[Value],
        leaving: impl Fn(Block) -> Held,
        no_param: &mut bool,
    ) -> Held {
        let mut same = Held::Unvisited;
        for &(from, _) in &self.edges[block] {
            same = match (same, leaving(from)) {
                (_, Held::Unknown) => return Held::Unknown,
                (held, Held::Unvisited) | (Held::Unvisited, held) => held,
                (Held::Value(a), Held::Value(b)) if a == b => same,
                (Held::Value(_) | Held::Unknown, Held::Value(_)) => Held::Unknown,
            };
        }
        if same == Held::Unvisited || *no_param {
            return same;
        }
        let passed = |index: usize| {
            self.edges[block].iter().all(|(from, args)| {
                let held = leaving(*from);
                held == Held::Unvisited || held == Held::Value(self.args[args.clone()][index])
            })
        };
        match (0..params.len()).find(|&index| passed(index)) {
            Some(index) => Held::Value(params[index]),
            None => {
                *no_param = true;
                same
            }
        }
    }
}

fn common_dominator(domtree: &DominatorTree, mut a: Block, b: Block) -> Block {
    while !domtree.block_dominates(a, b) {
        a = domtree.idom(a).expect("the entry dominates every block");
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift::prelude::*;
    use cranelift_codegen::ir::UserFuncName;
    use cranelift_codegen::isa::CallConv;

    const X0: i32 = 0;
    const X1: i32 = 8;

    /// Builds a function of the context and a condition, then minimizes it. `build` returns the
    /// loads of register state.
    fn minimized(build: impl FnOnce(&mut FunctionBuilder, Value, Value) -> Vec<Value>) -> Function {
        let mut signature = Signature::new(CallConv::SystemV);
        signature.params = vec![AbiParam::new(types::I64); 2];
        let mut func = Function::with_name_signature(UserFuncName::user(0, 0), signature);
        let mut context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut context);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let [ctx, cond] = *builder.block_params(entry) else {
            unreachable!("the signature has two parameters")
        };
        let loads = build(&mut builder, ctx, cond);
        let loads: Vec<Inst> = (loads.into_iter())
            .map(|load| builder.func.dfg.value_def(load).unwrap_inst())
            .collect();
        builder.seal_all_blocks();
        builder.finalize(cranelift_codegen::isa::TargetFrontendConfig {
            default_call_conv: CallConv::SystemV,
            pointer_width: target_lexicon::PointerWidth::U64,
            page_size_align_log2: 12,
        });
        let entry = entry_values(&func);
        minimize(&mut func, &loads, &entry);
        cranelift_codegen::verify_function(&func, &settings::Flags::new(settings::builder()))
            .expect("the pass keeps the function valid");
        func
    }

    fn load(builder: &mut FunctionBuilder, ctx: Value, offset: i32) -> Value {
        (builder.ins()).load(types::I64, MemFlagsData::trusted(), ctx, offset)
    }

    fn store(builder: &mut FunctionBuilder, value: Value, ctx: Value, offset: i32) {
        (builder.ins()).store(MemFlagsData::trusted(), value, ctx, offset);
    }

    /// Where the loads and the stores are, by block.
    fn traffic(func: &Function) -> (Vec<u32>, Vec<u32>) {
        let of = |opcode| {
            (func.layout.blocks())
                .flat_map(|block| {
                    func.layout
                        .block_insts(block)
                        .map(move |inst| (block, inst))
                })
                .filter(|&(_, inst)| func.dfg.insts[inst].opcode() == opcode)
                .map(|(block, _)| block.as_u32())
                .collect()
        };
        (of(Opcode::Load), of(Opcode::Store))
    }

    #[test]
    fn a_path_that_leaves_a_register_alone_neither_loads_nor_stores_it() {
        let func = minimized(|b, ctx, cond| {
            let x0 = load(b, ctx, X0);
            let (writes, leaves) = (b.create_block(), b.create_block());
            b.ins().brif(cond, writes, &[], leaves, &[]);
            b.switch_to_block(writes);
            let next = b.ins().iadd(x0, x0);
            store(b, next, ctx, X0);
            b.ins().return_(&[]);
            b.switch_to_block(leaves);
            store(b, x0, ctx, X0);
            b.ins().return_(&[]);
            vec![x0]
        });
        assert_eq!(traffic(&func), (vec![1], vec![1]));
    }

    #[test]
    fn a_register_written_on_one_way_to_an_exit_is_stored_there() {
        let func = minimized(|b, ctx, cond| {
            let x0 = load(b, ctx, X0);
            let (writes, exit) = (b.create_block(), b.create_block());
            let held = b.append_block_param(exit, types::I64);
            b.ins().brif(cond, writes, &[], exit, &[x0.into()]);
            b.switch_to_block(writes);
            b.ins().jump(exit, &[cond.into()]);
            b.switch_to_block(exit);
            store(b, held, ctx, X0);
            b.ins().return_(&[]);
            vec![x0]
        });
        assert_eq!(traffic(&func), (vec![0], vec![2]));
    }

    #[test]
    fn a_parameter_that_names_what_the_field_holds_is_not_stored() {
        let func = minimized(|b, ctx, cond| {
            let x0 = load(b, ctx, X0);
            let (writes, exit) = (b.create_block(), b.create_block());
            let held = b.append_block_param(exit, types::I64);
            b.ins().brif(cond, writes, &[], exit, &[x0.into()]);
            b.switch_to_block(writes);
            store(b, cond, ctx, X0);
            b.ins().jump(exit, &[cond.into()]);
            b.switch_to_block(exit);
            store(b, held, ctx, X0);
            b.ins().return_(&[]);
            vec![x0]
        });
        assert_eq!(traffic(&func), (vec![], vec![1]));
    }

    #[test]
    fn a_store_after_host_code_had_the_context_stays() {
        let func = minimized(|b, ctx, _| {
            let x0 = load(b, ctx, X0);
            let mut signature = Signature::new(CallConv::SystemV);
            signature.params.push(AbiParam::new(types::I64));
            let signature = b.import_signature(signature);
            b.ins().call_indirect(signature, x0, &[ctx]);
            store(b, x0, ctx, X0);
            b.ins().return_(&[]);
            vec![x0]
        });
        assert_eq!(traffic(&func), (vec![0], vec![0]));
    }

    #[test]
    fn a_load_moves_neither_into_a_loop_nor_past_a_store() {
        let func = minimized(|b, ctx, cond| {
            let (x0, x1) = (load(b, ctx, X0), load(b, ctx, X1));
            let (body, exit) = (b.create_block(), b.create_block());
            store(b, cond, ctx, X1);
            b.ins().jump(body, &[]);
            b.switch_to_block(body);
            let sum = b.ins().iadd(x0, cond);
            b.ins().brif(sum, body, &[], exit, &[]);
            b.switch_to_block(exit);
            store(b, x1, ctx, X0);
            b.ins().return_(&[]);
            vec![x0, x1]
        });
        assert_eq!(traffic(&func), (vec![0, 0], vec![0, 2]));
    }

    #[test]
    fn a_context_that_escapes_is_left_alone() {
        let func = minimized(|b, ctx, _| {
            let x0 = load(b, ctx, X0);
            let field = b.ins().iadd_imm_s(ctx, i64::from(X0));
            (b.ins()).store(MemFlagsData::trusted(), field, field, 0);
            store(b, x0, ctx, X0);
            b.ins().return_(&[]);
            vec![x0]
        });
        assert_eq!(traffic(&func), (vec![0], vec![0, 0]));
    }
}

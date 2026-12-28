//! Naturally aligned C aggregates, flattened to scalar leaves.
use super::fat_to_cl_type;
use crate::os::get_host_calling_conv;
use cranelift_codegen::ir::{AbiParam, ArgumentPurpose, Signature, types};

use crate::function_traits::FunctionArgumentType as T;

/// The eightbyte, which is SysV AMD64's unit of classification.
pub(crate) const EIGHTBYTE: usize = 8;
pub(crate) const QUADWORD: usize = 2 * EIGHTBYTE;
pub(crate) const AAPCS64_REGISTERS_PER_CLASS: usize = 8;

/// One scalar member of a flattened aggregate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf {
    pub ty: T,
    pub offset: usize,
}

/// A struct or array passed or returned by value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aggregate {
    pub size: usize,
    pub align: usize,
    pub leaves: Vec<Leaf>,
}

/// An argument or return type: one scalar, or one aggregate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shape {
    Scalar(T),
    Struct(Aggregate),
}

impl Shape {
    pub fn scalar(&self) -> Option<T> {
        match self {
            Shape::Scalar(t) => Some(*t),
            Shape::Struct(_) => None,
        }
    }
}

/// How SysV AMD64 passes one eightbyte of an aggregate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eightbyte {
    Integer,
    Sse,
}

/// How the *guest* passes or returns an aggregate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuestClass {
    Registers(Vec<Eightbyte>),
    Memory,
}

/// Native C register classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostClass {
    Hfa {
        ty: T,
        count: usize,
    },
    Integer {
        words: usize,
    },
    Eightbytes {
        first: Eightbyte,
        second: Option<Eightbyte>,
    },
    Indirect,
}

impl HostClass {
    pub fn slots(self) -> Vec<Eightbyte> {
        match self {
            HostClass::Eightbytes { first, second } => {
                std::iter::once(first).chain(second).collect()
            }
            _ => Vec::new(),
        }
    }
}

impl Aggregate {
    /// A flat C struct with natural alignment and trailing padding.
    pub fn from_fields(fields: &[T]) -> Self {
        let mut size: usize = 0;
        let mut align = 1;
        let leaves = fields
            .iter()
            .map(|&ty| {
                let width = width_of(ty);
                align = align.max(width);
                let offset = size.next_multiple_of(width);
                size = offset + width;
                Leaf { ty, offset }
            })
            .collect();
        Self {
            size: size.next_multiple_of(align),
            align,
            leaves,
        }
    }

    fn valid(&self) -> bool {
        if self.leaves.is_empty()
            || !self.align.is_power_of_two()
            || self.align > QUADWORD
            || !self.size.is_multiple_of(self.align)
            || self.size > i32::MAX as usize
        {
            return false;
        }
        let mut end: usize = 0;
        for leaf in &self.leaves {
            let width = width_of(leaf.ty);
            if super::fat_to_cl_type(leaf.ty).is_none()
                || width > self.align
                || leaf.offset < end
                || leaf.offset > end.next_multiple_of(self.align)
                || !leaf.offset.is_multiple_of(width)
                || leaf.offset >= self.size
            {
                return false;
            }
            end = leaf.offset + width;
        }
        end.next_multiple_of(self.align) == self.size
    }

    pub fn guest_class(&self) -> GuestClass {
        if self.size > 2 * EIGHTBYTE
            || self
                .leaves
                .iter()
                .any(|l| !l.offset.is_multiple_of(width_of(l.ty)))
        {
            return GuestClass::Memory;
        }
        let count = self.size.div_ceil(EIGHTBYTE);
        let mut classes = vec![Eightbyte::Sse; count];
        for leaf in &self.leaves {
            let which = leaf.offset / EIGHTBYTE;
            if which < count && !is_fp(leaf.ty) {
                classes[which] = Eightbyte::Integer;
            }
        }
        GuestClass::Registers(classes)
    }

    #[cfg(target_arch = "aarch64")]
    pub fn host_class(&self) -> Result<HostClass, &'static str> {
        self.aapcs64_class()
    }

    pub(crate) fn aapcs64_class(&self) -> Result<HostClass, &'static str> {
        if self.align > QUADWORD {
            return Err("unsupported AAPCS64 alignment");
        }
        if let Some(hfa) = self.hfa() {
            return Ok(hfa);
        }
        if self.size <= 2 * EIGHTBYTE {
            return Ok(HostClass::Integer {
                words: self.size.div_ceil(EIGHTBYTE),
            });
        }
        Ok(HostClass::Indirect)
    }

    /// Windows passes and returns what fits a register exactly in one, and anything
    /// else through a pointer.
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    pub fn host_class(&self) -> Result<HostClass, &'static str> {
        Ok(match self.size {
            1 | 2 | 4 | EIGHTBYTE => HostClass::Integer { words: 1 },
            _ => HostClass::Indirect,
        })
    }

    #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
    pub fn host_class(&self) -> Result<HostClass, &'static str> {
        // A padding-only eightbyte has no SysV register class.
        if self.align == QUADWORD
            && self.size == QUADWORD
            && self.leaves.iter().all(|l| l.offset < EIGHTBYTE)
        {
            return Err("unsupported trailing padding in an aligned SysV aggregate");
        }
        let classes = match self.guest_class() {
            GuestClass::Memory => return Ok(HostClass::Indirect),
            GuestClass::Registers(classes) => classes,
        };
        let Some(&first) = classes.first() else {
            return Err("an aggregate with no eightbytes");
        };
        Ok(HostClass::Eightbytes {
            first,
            second: classes.get(1).copied(),
        })
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    pub fn host_class(&self) -> Result<HostClass, &'static str> {
        Err("unsupported native aggregate calling convention")
    }

    fn hfa(&self) -> Option<HostClass> {
        let first = self.leaves.first()?.ty;
        if !is_fp(first) || self.leaves.len() > 4 {
            return None;
        }
        if !self
            .leaves
            .iter()
            .enumerate()
            .all(|(i, l)| l.ty == first && l.offset == i * width_of(first))
        {
            return None;
        }
        let width = width_of(first);
        if self.size != width * self.leaves.len() {
            return None;
        }
        Some(HostClass::Hfa {
            ty: first,
            count: self.leaves.len(),
        })
    }
}

/// C default argument promotions for the anonymous part of a prototype.
pub(crate) fn promoted(ty: T) -> Option<T> {
    Some(match ty {
        T::None | T::VariadicList => return None,
        T::SignedByte | T::UnsignedByte | T::SignedHalfword | T::UnsignedHalfword => T::SignedWord,
        T::SinglePrecisionFp => T::DoublePrecisionFp,
        _ => ty,
    })
}

pub fn is_fp(ty: T) -> bool {
    matches!(ty, T::SinglePrecisionFp | T::DoublePrecisionFp)
}

/// The size and alignment of a scalar, in bytes.
pub fn width_of(ty: T) -> usize {
    match ty {
        T::SignedByte | T::UnsignedByte => 1,
        T::SignedHalfword | T::UnsignedHalfword => 2,
        T::SignedWord | T::UnsignedWord | T::SinglePrecisionFp => 4,
        _ => 8,
    }
}

/// Where the guest left one argument, in SysV AMD64's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    Int(usize),
    Sse(usize),
    Stack(u64),
}

/// Where the guest left one whole argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    Scalar(Where),
    Parts(Vec<Where>),
    Memory { offset: u64, size: usize },
}

const SYSV_INT_REGS: usize = 6;
const SYSV_SSE_REGS: usize = 8;

fn place_shapes(shapes: &[Shape]) -> (Vec<Place>, Option<Where>) {
    let mut int = 0usize;
    let mut sse = 0usize;
    let mut stack = 0u64;

    let sret = match shapes.first() {
        Some(Shape::Struct(agg)) if agg.guest_class() == GuestClass::Memory => {
            int = 1;
            Some(Where::Int(0))
        }
        _ => None,
    };

    let mut places = Vec::with_capacity(shapes.len().saturating_sub(1));
    for shape in shapes.iter().skip(1) {
        places.push(match shape {
            Shape::Scalar(ty) if is_fp(*ty) => {
                let w = match sse < SYSV_SSE_REGS {
                    true => Where::Sse(sse),
                    false => Where::Stack(take_stack(&mut stack, 8)),
                };
                sse += usize::from(sse < SYSV_SSE_REGS);
                Place::Scalar(w)
            }
            Shape::Scalar(_) => {
                let w = match int < SYSV_INT_REGS {
                    true => Where::Int(int),
                    false => Where::Stack(take_stack(&mut stack, 8)),
                };
                int += usize::from(int < SYSV_INT_REGS);
                Place::Scalar(w)
            }
            Shape::Struct(agg) => match agg.guest_class() {
                GuestClass::Memory => Place::Memory {
                    offset: take_stack(&mut stack, agg.size),
                    size: agg.size,
                },
                GuestClass::Registers(classes) => {
                    let need_int = classes.iter().filter(|c| **c == Eightbyte::Integer).count();
                    let need_sse = classes.len() - need_int;
                    if int + need_int > SYSV_INT_REGS || sse + need_sse > SYSV_SSE_REGS {
                        Place::Memory {
                            offset: take_stack(&mut stack, agg.size),
                            size: agg.size,
                        }
                    } else {
                        let parts = classes
                            .iter()
                            .map(|c| match c {
                                Eightbyte::Integer => {
                                    int += 1;
                                    Where::Int(int - 1)
                                }
                                Eightbyte::Sse => {
                                    sse += 1;
                                    Where::Sse(sse - 1)
                                }
                            })
                            .collect();
                        Place::Parts(parts)
                    }
                }
            },
        });
    }
    (places, sret)
}

/// Reserve `size` bytes of the guest's outgoing stack area, eight-aligned.
fn take_stack(cursor: &mut u64, size: usize) -> u64 {
    let at = *cursor;
    *cursor += (size as u64).next_multiple_of(8);
    at
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub places: Vec<Place>,
    pub sret: Option<Where>,
}

impl Layout {
    pub fn of(shapes: &[Shape]) -> Self {
        let (places, sret) = place_shapes(shapes);
        Layout { places, sret }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Passing {
    Scalar(T),
    Registers(Vec<T>),
    Indirect,
    Stack,
    // Preserve the alignment and indivisibility of a native register pair.
    Pair128,
    // Bytes of an Apple anonymous argument, rounded up to words at the call.
    VariadicBytes(usize),
}

impl Passing {
    fn of(shape: &Shape, place: Option<&Place>) -> Option<Self> {
        let agg = match shape {
            Shape::Scalar(t) => return Some(Self::Scalar(*t)),
            Shape::Struct(agg) => agg,
        };
        if cfg!(target_arch = "x86_64") && matches!(place, Some(Place::Memory { .. })) {
            return Some(Self::Stack);
        }
        let class = agg.host_class().ok()?;
        if cfg!(target_arch = "aarch64")
            && place.is_some()
            && agg.align == QUADWORD
            && matches!(class, HostClass::Integer { .. })
        {
            return Some(Self::Pair128);
        }
        Some(Self::from_class(class))
    }

    pub(crate) fn from_class(class: HostClass) -> Self {
        match class {
            HostClass::Indirect => Self::Indirect,
            HostClass::Hfa { ty, count } => Self::Registers(vec![ty; count]),
            HostClass::Integer { words } => Self::Registers(vec![T::UnsignedDoubleword; words]),
            class @ HostClass::Eightbytes { .. } => Self::Registers(
                class
                    .slots()
                    .into_iter()
                    .map(|slot| match slot {
                        Eightbyte::Integer => T::UnsignedDoubleword,
                        Eightbyte::Sse => T::DoublePrecisionFp,
                    })
                    .collect(),
            ),
        }
    }
}

/// A checked signature and its native C lowering. The saved SysV placements also
/// determine which arguments an x86-64 host must receive on the stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AggregateSignature {
    shapes: Vec<Shape>,
    pub(crate) signature: Signature,
    pub(crate) args: Vec<(Place, Passing)>,
    pub(crate) result: Passing,
    pub(crate) variadic_start: Option<usize>,
    pub(crate) padding_registers: usize,
    pub(crate) guest_result: Option<GuestClass>,
}

impl AggregateSignature {
    pub fn shapes(&self) -> &[Shape] {
        &self.shapes
    }

    pub(crate) fn requires_apple(&self) -> bool {
        self.variadic_start.is_some()
            || self
                .shapes
                .iter()
                .any(|s| matches!(s, Shape::Struct(a) if a.align == QUADWORD))
    }

    /// Return shape first. Put `Scalar(VariadicList)` before a known anonymous tail.
    /// Unsupported conventions and layouts must use a slow import.
    pub fn new(shapes: &[Shape]) -> Option<Self> {
        if !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            return None;
        }
        // Windows passes most structs through a pointer, which only scalars avoid.
        if cfg!(target_os = "windows") && shapes.iter().any(|s| matches!(s, Shape::Struct(_))) {
            return None;
        }
        if shapes
            .iter()
            .any(|s| matches!(s, Shape::Struct(agg) if !agg.valid()))
        {
            return None;
        }
        let marker = shapes
            .iter()
            .position(|s| s.scalar() == Some(T::VariadicList));
        let mut normalized;
        let (prototype, variadic_start) = if let Some(marker) = marker {
            // Cranelift cannot set the SysV x86-64 variadic vector count in AL.
            if !cfg!(target_arch = "aarch64")
                || cfg!(target_os = "windows")
                || marker == 0
                || marker + 1 == shapes.len()
            {
                return None;
            }
            normalized = shapes.to_vec();
            normalized.remove(marker);
            for shape in &mut normalized[marker..] {
                if let Shape::Scalar(ty) = shape {
                    *ty = promoted(*ty)?;
                }
            }
            (normalized.as_slice(), Some(marker - 1))
        } else {
            (shapes, None)
        };
        let (ret, params) = prototype.split_first()?;
        let layout = Layout::of(prototype);
        let mut signature = Signature::new(get_host_calling_conv());
        let result = Passing::of(ret, None)?;
        match &result {
            Passing::Scalar(T::None) => (),
            Passing::Scalar(ty) => signature.returns.push(AbiParam::new(fat_to_cl_type(*ty)?)),
            Passing::Registers(regs) => {
                for &ty in regs {
                    signature.returns.push(AbiParam::new(fat_to_cl_type(ty)?));
                }
            }
            Passing::Indirect => signature
                .params
                .push(AbiParam::special(types::I64, ArgumentPurpose::StructReturn)),
            Passing::Stack | Passing::Pair128 | Passing::VariadicBytes(_) => return None,
        }
        let mut args = Vec::with_capacity(params.len());
        let mut used = [0usize; 2];
        let apple = signature.call_conv == cranelift_codegen::isa::CallConv::AppleAarch64;
        let mut padding_registers = 0;
        for (index, (shape, place)) in params.iter().zip(layout.places).enumerate() {
            let anonymous = apple && variadic_start.is_some_and(|start| index >= start);
            if apple && variadic_start == Some(index) {
                // Force the word-shaped tail onto the native stack.
                padding_registers = AAPCS64_REGISTERS_PER_CLASS.saturating_sub(used[0]);
                signature.params.extend(std::iter::repeat_n(
                    AbiParam::new(types::I64),
                    padding_registers,
                ));
            }
            let mut passing = Passing::of(shape, Some(&place))?;
            if anonymous {
                passing = match passing {
                    Passing::Scalar(ty) => Passing::VariadicBytes(width_of(ty)),
                    Passing::Registers(ref regs) => {
                        Passing::VariadicBytes(regs.len() * width_of(regs[0]))
                    }
                    other => other,
                };
            }
            match &passing {
                Passing::Pair128 => {
                    used[0] += 2;
                    signature.params.push(AbiParam::new(types::I128));
                }
                Passing::VariadicBytes(bytes) => {
                    signature.params.extend(std::iter::repeat_n(
                        AbiParam::new(types::I64),
                        bytes.div_ceil(EIGHTBYTE),
                    ));
                }
                Passing::Scalar(ty) => {
                    used[usize::from(is_fp(*ty))] += 1;
                    signature.params.push(super::extended_param(*ty)?);
                }
                Passing::Registers(regs) => {
                    // AAPCS64 spills the whole group if its register bank is full.
                    if cfg!(target_arch = "aarch64") {
                        let bank = &mut used[usize::from(is_fp(regs[0]))];
                        let limit = AAPCS64_REGISTERS_PER_CLASS;
                        if *bank + regs.len() > limit {
                            // Apple packs spilled HFA members just like scalar FP arguments.
                            // Base AAPCS64 gives each spilled scalar a full eightbyte.
                            let Shape::Struct(agg) = shape else {
                                unreachable!()
                            };
                            let words =
                                agg.size == regs.len() * EIGHTBYTE && agg.align == EIGHTBYTE;
                            if *bank < limit || !(apple || words) {
                                return None;
                            }
                        }
                        *bank += regs.len();
                    }
                    for &ty in regs {
                        signature.params.push(AbiParam::new(fat_to_cl_type(ty)?));
                    }
                }
                Passing::Indirect => {
                    used[0] += 1;
                    signature.params.push(AbiParam::new(types::I64));
                }
                Passing::Stack => {
                    let Place::Memory { size, offset } = place else {
                        return None;
                    };
                    if matches!(shape, Shape::Struct(agg) if !offset.is_multiple_of(agg.align as u64))
                    {
                        return None;
                    }
                    signature.params.push(AbiParam::special(
                        types::I64,
                        ArgumentPurpose::StructArgument(size.next_multiple_of(EIGHTBYTE) as u32),
                    ));
                }
            }
            let end = match place {
                Place::Memory { offset, size } => offset + size.next_multiple_of(EIGHTBYTE) as u64,
                Place::Scalar(Where::Stack(offset)) => offset + EIGHTBYTE as u64,
                _ => 0,
            };
            if end > i32::MAX as u64 {
                return None;
            }
            args.push((place, passing));
        }
        Some(Self {
            shapes: shapes.to_vec(),
            variadic_start,
            padding_registers,
            signature,
            args,
            result,
            guest_result: match ret {
                Shape::Struct(agg) => Some(agg.guest_class()),
                Shape::Scalar(_) => None,
            },
        })
    }
}

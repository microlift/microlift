use crate::{MicroliftError, Result};
use object::{
    Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationTarget, SectionKind,
};

/// Bind direct calls to native SSE helpers before discarding the object symbol table.
/// The region and its helpers share a text section, so no bytes or map entries move.
/// Other references retain the existing raw API's relocation requirements.
pub(super) fn text(obj: &object::File<'_>) -> Result<Vec<u8>> {
    let error = |message: &str| MicroliftError::CraneliftError(message.into());
    let section = obj
        .sections()
        .find(|section| section.kind() == SectionKind::Text)
        .ok_or_else(|| error("failed to find text section"))?;
    let mut bytes = section.data().map_err(|e| error(&e.to_string()))?.to_vec();
    for (offset, relocation) in section.relocations() {
        let RelocationTarget::Symbol(index) = relocation.target() else {
            continue;
        };
        let symbol = obj
            .symbol_by_index(index)
            .map_err(|e| error(&e.to_string()))?;
        let name = symbol.name().unwrap_or_default();
        // Mach-O puts an additional underscore in front of C symbol names.
        let name = if obj.format() == BinaryFormat::MachO {
            name.strip_prefix('_').unwrap_or(name)
        } else {
            name
        };
        if symbol.section_index() != Some(section.index())
            || !name.starts_with("__microlift_hw_sse_")
        {
            continue;
        }

        // The lifter emits direct calls to the start of each helper. Decode the branch
        // form here since object formats use different relocation kinds for the same call.
        let place = usize::try_from(offset).map_err(|_| error("SSE call offset out of bounds"))?;
        let delta =
            i128::from(symbol.address()) - i128::from(section.address()) - i128::from(offset);
        let x86_call = place > 0 && bytes.get(place - 1) == Some(&0xe8);
        let field = bytes
            .get_mut(place..)
            .and_then(|tail| tail.get_mut(..4))
            .ok_or_else(|| error("SSE call offset out of bounds"))?;
        let bits = match obj.architecture() {
            Architecture::X86_64 if x86_call => {
                i32::try_from(delta - 4).map_err(|_| error("SSE call exceeds rel32 range"))? as u32
            }
            Architecture::Aarch64
                if field[3] & 0xfc == 0x94
                    && delta % 4 == 0
                    && (-(1 << 27)..(1 << 27)).contains(&delta) =>
            {
                0x9400_0000 | ((delta >> 2) as u32 & 0x03ff_ffff)
            }
            _ => return Err(error("unsupported relocation for native SSE call")),
        };
        field.copy_from_slice(&bits.to_le_bytes());
    }
    Ok(bytes)
}

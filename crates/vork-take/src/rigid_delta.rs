//! Each patch updates changed rows of the preceding column.
//! Component residuals are in units of one binary32 bit-pattern increment.
use anyhow::{Context, Result};

pub(super) fn encode(base: &[u8], current: &[u8], stride: usize) -> Vec<u8> {
    let mut patch = Vec::new();
    for (row, (old, new)) in base
        .chunks_exact(stride)
        .zip(current.chunks_exact(stride))
        .enumerate()
    {
        if old == new {
            continue;
        }
        patch.extend_from_slice(&(row as u32).to_le_bytes());
        for (old, new) in old.chunks_exact(4).zip(new.chunks_exact(4)) {
            let before = u32::from_le_bytes(old.try_into().unwrap());
            let after = u32::from_le_bytes(new.try_into().unwrap());
            let difference = after.wrapping_sub(before) as i32;
            let small = i16::try_from(difference).unwrap_or(i16::MIN);
            patch.extend_from_slice(&small.to_le_bytes());
            if small == i16::MIN {
                patch.extend_from_slice(new);
            }
        }
        if patch.len() >= current.len() {
            break;
        }
    }
    patch
}

pub(super) fn apply(data: &mut [u8], mut patch: &[u8], stride: usize) -> Result<()> {
    while !patch.is_empty() {
        let row = u32::from_le_bytes(
            patch
                .split_off(..4)
                .context("truncated delta row")?
                .try_into()?,
        );
        let target = data
            .chunks_exact_mut(stride)
            .nth(row as usize)
            .context("invalid delta row")?;
        for word in target.chunks_exact_mut(4) {
            let delta = i16::from_le_bytes(
                patch
                    .split_off(..2)
                    .context("truncated component delta")?
                    .try_into()?,
            );
            if delta == i16::MIN {
                word.copy_from_slice(patch.split_off(..4).context("truncated full component")?);
            } else {
                let value = u32::from_le_bytes((&*word).try_into()?);
                word.copy_from_slice(&value.wrapping_add_signed(i32::from(delta)).to_le_bytes());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_differences_preserve_f32_bits_at_escape_boundaries() -> Result<()> {
        let mut base = vec![0u8; 128];
        let mut current = base.clone();
        for (i, residual) in [-32769i32, -32768, -32767, 32767, 32768]
            .into_iter()
            .enumerate()
        {
            let word = 0x3f800000u32;
            base[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
            current[i * 4..i * 4 + 4]
                .copy_from_slice(&word.wrapping_add_signed(residual).to_le_bytes());
        }
        let patch = encode(&base, &current, 4);
        assert!(patch.len() < current.len());
        assert!(apply(&mut base.clone(), &patch[..patch.len() - 1], 4).is_err());
        apply(&mut base, &patch, 4)?;
        assert_eq!(base, current);
        Ok(())
    }
}

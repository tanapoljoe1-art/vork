//! Compact binary encoding for degraded rigid-interval diagnostics.
//! Sorted body ID lists are run-length encoded as (start, len) pairs so a
//! 10,000-body island takes 12 bytes instead of ~50 KB of JSON integers.
use super::{RigidInterval, RigidIsland, RigidNotice};
use anyhow::{Context, Result, ensure};

const VERSION: u8 = 1;
const FLAG_UNCERTIFIED_SECONDS: u8 = 1;
const NOTICE_SWEEPS_EXHAUSTED: u8 = 0;

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, text: &str) -> Result<()> {
    push_u32(out, u32::try_from(text.len()).context("rigid interval string too long")?);
    out.extend_from_slice(text.as_bytes());
    Ok(())
}

fn encode_runs(bodies: &[u32], out: &mut Vec<u8>) -> Result<()> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &id in bodies {
        if let Some((start, len)) = runs.last_mut()
            && start.checked_add(*len) == Some(id)
        {
            *len += 1;
            continue;
        }
        runs.push((id, 1));
    }
    push_u32(out, u32::try_from(runs.len()).context("too many body runs")?);
    for (start, len) in runs {
        push_u32(out, start);
        push_u32(out, len);
    }
    Ok(())
}

pub(super) fn encode(intervals: &[RigidInterval]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.push(VERSION);
    push_u32(&mut out, u32::try_from(intervals.len()).context("too many rigid intervals")?);
    for interval in intervals {
        push_u32(&mut out, interval.tick);
        push_u32(&mut out, interval.sweeps);
        push_str(&mut out, &interval.solver)?;
        push_u32(&mut out, u32::try_from(interval.outputs.len()).context("too many outputs")?);
        for output in &interval.outputs {
            push_str(&mut out, output)?;
        }
        push_u32(&mut out, u32::try_from(interval.islands.len()).context("too many islands")?);
        for island in &interval.islands {
            push_u32(&mut out, island.id);
            push_u32(&mut out, island.sweeps);
            if let Some(seconds) = island.uncertified_seconds {
                out.push(FLAG_UNCERTIFIED_SECONDS);
                out.extend_from_slice(&seconds.to_le_bytes());
            } else {
                out.push(0);
            }
            push_u32(
                &mut out,
                u32::try_from(island.limiting_elements.len()).context("too many limiting elements")?,
            );
            for &elem in &island.limiting_elements {
                push_u32(&mut out, elem);
            }
            encode_runs(&island.bodies, &mut out)?;
        }
        push_u32(&mut out, u32::try_from(interval.notices.len()).context("too many notices")?);
        for notice in &interval.notices {
            match *notice {
                RigidNotice::RigidSweepsExhausted { island } => {
                    out.push(NOTICE_SWEEPS_EXHAUSTED);
                    push_u32(&mut out, island);
                }
            }
        }
    }
    Ok(out)
}

fn read_u8(input: &mut &[u8]) -> Result<u8> {
    let bytes = input.split_off(..1).context("truncated rigid interval batch")?;
    Ok(bytes[0])
}

fn read_u32(input: &mut &[u8]) -> Result<u32> {
    let bytes = input.split_off(..4).context("truncated rigid interval batch")?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

fn read_f32(input: &mut &[u8]) -> Result<f32> {
    Ok(f32::from_bits(read_u32(input)?))
}

fn read_str(input: &mut &[u8]) -> Result<String> {
    let len = usize::try_from(read_u32(input)?)?;
    let bytes = input.split_off(..len).context("truncated rigid interval string")?;
    String::from_utf8(bytes.to_vec()).context("invalid UTF-8 in rigid interval batch")
}

pub(super) fn decode(mut input: &[u8]) -> Result<Vec<RigidInterval>> {
    let version = read_u8(&mut input)?;
    ensure!(version == VERSION, "unsupported rigid interval batch version {version}");
    let count = usize::try_from(read_u32(&mut input)?)?;
    let mut intervals = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let tick = read_u32(&mut input)?;
        let sweeps = read_u32(&mut input)?;
        let solver = read_str(&mut input)?;
        let out_count = usize::try_from(read_u32(&mut input)?)?;
        let mut outputs = Vec::with_capacity(out_count.min(64));
        for _ in 0..out_count {
            outputs.push(read_str(&mut input)?);
        }
        let island_count = usize::try_from(read_u32(&mut input)?)?;
        let mut islands = Vec::with_capacity(island_count.min(256));
        for _ in 0..island_count {
            let id = read_u32(&mut input)?;
            let island_sweeps = read_u32(&mut input)?;
            let flags = read_u8(&mut input)?;
            ensure!(flags & !FLAG_UNCERTIFIED_SECONDS == 0, "unknown rigid island flags {flags}");
            let uncertified_seconds = if flags & FLAG_UNCERTIFIED_SECONDS != 0 {
                Some(read_f32(&mut input)?)
            } else {
                None
            };
            let lim_count = usize::try_from(read_u32(&mut input)?)?;
            let mut limiting_elements = Vec::with_capacity(lim_count.min(64));
            for _ in 0..lim_count {
                limiting_elements.push(read_u32(&mut input)?);
            }
            let run_count = usize::try_from(read_u32(&mut input)?)?;
            let mut bodies = Vec::new();
            for _ in 0..run_count {
                let start = read_u32(&mut input)?;
                let len = read_u32(&mut input)?;
                ensure!(len > 0, "empty body run in rigid interval batch");
                let end = start.checked_add(len).context("body run overflow in rigid interval batch")?;
                bodies.reserve(usize::try_from(len)?);
                bodies.extend(start..end);
            }
            islands.push(RigidIsland {
                bodies,
                id,
                limiting_elements,
                sweeps: island_sweeps,
                uncertified_seconds,
            });
        }
        let notice_count = usize::try_from(read_u32(&mut input)?)?;
        let mut notices = Vec::with_capacity(notice_count.min(256));
        for _ in 0..notice_count {
            let tag = read_u8(&mut input)?;
            ensure!(tag == NOTICE_SWEEPS_EXHAUSTED, "unknown rigid notice tag {tag}");
            let island = read_u32(&mut input)?;
            notices.push(RigidNotice::RigidSweepsExhausted { island });
        }
        intervals.push(RigidInterval {
            islands,
            notices,
            outputs,
            solver,
            sweeps,
            tick,
        });
    }
    ensure!(input.is_empty(), "trailing bytes in rigid interval batch");
    Ok(intervals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_binary_batch_roundtrips_and_compresses_contiguous_islands() -> Result<()> {
        let interval = RigidInterval {
            tick: 190,
            sweeps: 32,
            solver: "pile".into(),
            outputs: vec!["pile_pieces_0".into()],
            islands: vec![RigidIsland {
                id: 0,
                bodies: (0..10_000).collect(),
                sweeps: 32,
                uncertified_seconds: Some(0.002),
                limiting_elements: vec![42, 99],
            }],
            notices: vec![RigidNotice::RigidSweepsExhausted { island: 0 }],
        };
        let encoded = encode(std::slice::from_ref(&interval))?;
        assert!(encoded.len() < 128, "expected compact RLE encoding, got {} bytes", encoded.len());
        let decoded = decode(&encoded)?;
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].tick, 190);
        assert_eq!(decoded[0].islands[0].bodies.len(), 10_000);
        assert_eq!(decoded[0].islands[0].bodies[9999], 9999);
        assert_eq!(decoded[0].islands[0].limiting_elements, [42, 99]);
        Ok(())
    }
}

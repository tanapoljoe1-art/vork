//! Repartition a sequence's existing completion records before replacing frames.
use super::*;
use serde_json::Value;

pub(super) fn frame_of(path: &Path, file_name: &Value) -> Option<u32> {
    let name = stored_bytes(file_name)?;
    let digits = if frame_directory(path) {
        name.split(|byte| *byte == b'.').next()?
    } else {
        let pattern = path.file_name()?.as_encoded_bytes();
        let start = field_index(pattern)?;
        let tail = name.strip_prefix(&pattern[..start])?;
        // The suffix may itself start with a digit.
        return (OUTPUT_FRAME_DIGITS..=tail.iter().take_while(|b| b.is_ascii_digit()).count())
            .find_map(|n| {
                let index = std::str::from_utf8(&tail[..n]).ok()?.parse().ok()?;
                (exr_frame_path(path, index).file_name()?.as_encoded_bytes() == name)
                    .then(|| u32::try_from(index).ok())
                    .flatten()
            });
    };
    (digits.len() >= OUTPUT_FRAME_DIGITS)
        .then(|| std::str::from_utf8(digits).ok()?.parse().ok())
        .flatten()
}

pub(super) fn row_index(row: &Value) -> Option<u32> {
    u32::try_from(row["index"].as_u64()?).ok()
}

/// Split by the recorded file indices, also accepting older records without frame rows.
pub(super) fn retire(
    run: &Run,
    progress: &mut Progress,
    replaced: &std::collections::BTreeSet<u32>,
) -> Result<()> {
    let _gate = claim::Gate::open(&run.dir)?;
    let names = fs::read_dir(&run.dir)?
        .map(|e| e.map(|e| e.file_name()))
        .collect::<std::io::Result<Vec<_>>>()?;
    let entries: std::collections::HashMap<_, _> =
        names.iter().map(|n| (n.as_encoded_bytes(), n)).collect();
    for source in receipt_names(&run.path, &names) {
        let Some(opened) = open_regular(&source) else {
            continue;
        };
        let Ok(record) = read_record::<Value>(opened) else {
            continue;
        };
        let Ok(head) = serde_json::from_value::<Head>(record.clone()) else {
            continue;
        };
        if !head.for_destination(&run.path) {
            continue;
        }
        let Some(files) = record["files"].as_array() else {
            continue;
        };
        let mut indices = std::collections::BTreeSet::new();
        indices.extend(files.iter().filter_map(|f| frame_of(&run.path, &f["name"])));
        if let Some(rows) = record["frames"].as_array() {
            indices.extend(rows.iter().filter_map(row_index));
        }
        if indices.is_disjoint(replaced) && source != run.receipt {
            continue;
        }
        run.inputs.refuse(std::iter::once(&source))?;
        // Only frames whose recorded files remain intact on disk survive into
        // split completion receipts. Deleted or externally modified frames are
        // already incomplete; any untouched sibling channels stay vouched for
        // via `progress.retired` below.
        let mut by_frame: BTreeMap<u32, Vec<&Value>> = BTreeMap::new();
        for file in files {
            if let Some(i) = frame_of(&run.path, &file["name"])
                && !replaced.contains(&i)
            {
                by_frame.entry(i).or_default().push(file);
            }
        }
        let mut groups: Vec<RangeInclusive<u32>> = Vec::new();
        let mut surviving = HashSet::new();
        for (i, frame_files) in by_frame {
            let mut verified = Vec::with_capacity(frame_files.len());
            for file in frame_files {
                let Some(name) = stored_bytes(&file["name"]) else {
                    verified.clear();
                    break;
                };
                let Some(entry) = entries.get(name.as_slice()) else {
                    verified.clear();
                    break;
                };
                if payload_digest(&run.dir.join(entry))
                    .is_none_or(|digest| file["sha256"] != digest)
                {
                    verified.clear();
                    break;
                }
                verified.push(name);
            }
            if verified.is_empty() {
                continue;
            }
            surviving.extend(verified);
            if let Some(last) = groups.last_mut()
                && last.end().checked_add(1) == Some(i)
            {
                *last = *last.start()..=i;
            } else {
                groups.push(i..=i);
            }
        }
        let mut fragments = Vec::new();
        for group in groups {
            let target = sidecar(&run.path, "meta.json", Some(&group));
            let mut part = record.clone();
            part["files"] = files
                .iter()
                .filter(|file| {
                    frame_of(&run.path, &file["name"]).is_some_and(|i| group.contains(&i))
                })
                .cloned()
                .collect();
            if let Some(rows) = part["frames"].as_array_mut() {
                rows.retain(|row| row_index(row).is_some_and(|i| group.contains(&i)));
            }
            part["kept"] = serde_json::json!([]);
            if part.as_object_mut().unwrap().remove("exposure").is_some() {
                let mut exposures = Vec::new();
                for row in part["frames"].as_array().into_iter().flatten() {
                    if let Some(i) = row_index(row)
                        && !row["exposure"].is_null()
                    {
                        exposures
                            .push((i as usize, serde_json::from_value(row["exposure"].clone())?));
                    }
                }
                if let Some(summary) = crate::shot::exposure_summary(&exposures) {
                    part["exposure"] = summary;
                }
            }
            if open_regular(&target)
                .and_then(|f| read_record::<Value>(f).ok())
                .as_ref()
                == Some(&part)
            {
                continue;
            }
            anyhow::ensure!(
                present(&target)?.is_none(),
                "cannot split {}: {} is occupied",
                source.display(),
                target.display()
            );
            let temp = stage(&run.work(progress)?, &target, |file| {
                Ok(serde_json::to_writer_pretty(file, &part)?)
            })?;
            fragments.push((target, temp));
        }
        // Journal before retirement, including channels and timing files which are no
        // longer part of any frame's completion. A retry can still recognize them.
        for (name, digest) in head.entries() {
            writeln!(
                progress.journal.as_mut().unwrap(),
                "{} {digest}",
                hex(&name)
            )?;
            if !surviving.contains(&name) {
                progress.retired.push((name, digest));
            }
        }
        progress.needed = true;
        // Install the surviving records first. A stopped writer cannot remove the
        // last receipt for either surviving range.
        for (target, temp) in fragments {
            temp.persist_noclobber(&target)
                .with_context(|| format!("publish {}", target.display()))?;
            crash_point("fragment", &target);
        }
        progress.moves += 1;
        let aside = run
            .work(progress)?
            .join(format!("displaced-{}", progress.moves));
        move_noclobber(&source, &aside)?;
        crash_point("retire", &source);
        if open_regular(&aside)
            .and_then(|f| read_record::<Value>(f).ok())
            .as_ref()
            != Some(&record)
        {
            move_noclobber(&aside, &source)
                .with_context(|| format!("changed receipt kept at {}", aside.display()))?;
            anyhow::bail!("{} changed during publication", source.display());
        }
        progress.displaced.push(aside);
    }
    Ok(())
}

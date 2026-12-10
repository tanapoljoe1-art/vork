//! Shared live-row correspondence for previous-pose sampling.
pub(crate) const HASH: &str = "fn row_hash(value:u32)->u32 {var x=value;x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;return x^(x>>16u);}\n";

// Entries store row + 1. The word after the table marks an incomplete index.
// A spurious weak exchange leaves the immutable source available to both
// duplicate validation and lookup. No invocation has to wait for the writer.
pub(crate) fn claim(table: &str, base: u64, slots: u64, live: &str, existing_id: &str, duplicate: &str) -> String {
    claim_at(table, &format!("{base}u"), &format!("{slots}u"), live, existing_id, duplicate)
}

pub(crate) fn claim_at(table: &str, base: &str, slots: &str, live: &str, existing_id: &str, duplicate: &str) -> String {
    let mask = format!("({slots}-1u)");
    let incomplete = format!("({base}+{slots})");
    format!("var slot=row_hash(id)&{mask};
        for(var probe=0u;probe<{slots};probe++) {{
            let claim=atomicCompareExchangeWeak(&{table}[{base}+slot],0u,row+1u);
            if(claim.exchanged) {{break;}}
            let entry=claim.old_value;
            if(entry==0u) {{
                atomicOr(&{table}[{incomplete}],1u);
                for(var other=0u;other<{live};other++) {{
                    let entry=other+1u;
                    if(other!=row && {existing_id}==id) {{{duplicate} break;}}
                }}
                break;
            }}
            if({existing_id}==id) {{{duplicate} break;}}
            slot=(slot+1u)&{mask};
        }}")
}

pub(crate) fn lookup(table: &str, base: u64, slots: u64, live: &str, existing_id: &str, found: &str) -> String {
    lookup_at(table, &format!("{base}u"), &format!("{slots}u"), live, existing_id, found)
}

pub(crate) fn lookup_at(table: &str, base: &str, slots: &str, live: &str, existing_id: &str, found: &str) -> String {
    let mask = format!("({slots}-1u)");
    let incomplete = format!("({base}+{slots})");
    format!("var slot=row_hash(id)&{mask};
        var entry=0u;
        for(var probe=0u;probe<{slots};probe++) {{
            entry=atomicLoad(&{table}[{base}+slot]);
            if(entry==0u || {existing_id}==id) {{break;}}
            slot=(slot+1u)&{mask};
        }}
        if(entry==0u && atomicLoad(&{table}[{incomplete}])!=0u) {{
            for(var other=0u;other<{live};other++) {{
                entry=other+1u;
                if({existing_id}==id) {{break;}}
                entry=0u;
            }}
        }}
        if(entry!=0u) {{{found}}}")
}

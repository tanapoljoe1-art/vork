//! Data-URI decoding for inline canvas raster sources.

use anyhow::{anyhow, Context, Result};
use base64::Engine as _;

/// Decode a `data:` URI to (mime, bytes). Supports `;base64` and
/// percent-encoded text payloads (the two forms browsers accept).
pub fn decode_data_uri(src: &str) -> Result<(String, Vec<u8>)> {
    let rest = src
        .strip_prefix("data:")
        .ok_or_else(|| anyhow!("not a data URI"))?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| anyhow!("malformed data URI (no comma)"))?;
    let mut mime = "text/plain";
    let mut is_base64 = false;
    for (i, part) in meta.split(';').enumerate() {
        if i == 0 && !part.is_empty() {
            mime = part;
        } else if part.eq_ignore_ascii_case("base64") {
            is_base64 = true;
        }
    }
    let bytes = if is_base64 {
        base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .context("data URI base64 decode")?
    } else {
        percent_decode(payload)
    };
    Ok((mime.to_string(), bytes))
}

fn percent_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) =
                u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or(""), 16)
            {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_uri_base64_and_percent() {
        let (mime, bytes) = decode_data_uri("data:image/png;base64,AQID").unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(bytes, vec![1, 2, 3]);
        let (mime, bytes) = decode_data_uri("data:image/svg+xml,%3Csvg%3E").unwrap();
        assert_eq!(mime, "image/svg+xml");
        assert_eq!(bytes, b"<svg>");
    }
}

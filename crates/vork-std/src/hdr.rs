//! Radiance HDR (`#?RADIANCE` and `#?RGBE`) stream support.
//!
//! `image::codecs::hdr::HdrDecoder` and `image::guess_format` only accept the
//! `#?RADIANCE` signature, rejecting valid Radiance HDR files whose header
//! begins with `#?RGBE`. This module normalizes `#?RGBE` prefixes to
//! `#?RADIANCE` without copying the pixel payload.

use std::io::{self, Read};

const RADIANCE_MAGIC: &[u8] = b"#?RADIANCE";
const RGBE_MAGIC: &[u8] = b"#?RGBE";

/// Whether `bytes` begins with the standard `#?RGBE` Radiance HDR magic line.
pub fn is_rgbe_hdr(bytes: &[u8]) -> bool {
    bytes
        .strip_prefix(RGBE_MAGIC)
        .is_some_and(|rest| rest.first().is_some_and(|b| matches!(b, b'\n' | b'\r' | b' ' | b'\t')))
}

/// Zero-copy `Read` adapter that replaces a leading `#?RGBE` magic prefix with
/// `#?RADIANCE` so `image::codecs::hdr::HdrDecoder` accepts both standard
/// Radiance signatures without duplicating the image bytes.
pub struct HdrBytes<'a> {
    prefix: &'static [u8],
    rest: &'a [u8],
}

impl<'a> HdrBytes<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        if is_rgbe_hdr(bytes) {
            Self { prefix: RADIANCE_MAGIC, rest: &bytes[RGBE_MAGIC.len()..] }
        } else {
            Self { prefix: b"", rest: bytes }
        }
    }
}

impl Read for HdrBytes<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.prefix.is_empty() {
            let n = self.prefix.len().min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[..n]);
            self.prefix = &self.prefix[n..];
            return Ok(n);
        }
        self.rest.read(buf)
    }
}

/// Content-based format detection matching `image::guess_format`, plus `#?RGBE`
/// Radiance HDR streams.
pub fn guess_format(bytes: &[u8]) -> image::ImageResult<image::ImageFormat> {
    if is_rgbe_hdr(bytes) {
        return Ok(image::ImageFormat::Hdr);
    }
    image::guess_format(bytes)
}

/// Open an `image::ImageDecoder` for `bytes` with `format` and `limits`,
/// accepting both `#?RADIANCE` and `#?RGBE` signatures for Radiance HDR.
pub fn open_decoder<'a>(
    format: image::ImageFormat,
    bytes: &'a [u8],
    limits: image::Limits,
) -> image::ImageResult<Box<dyn image::ImageDecoder + 'a>> {
    use image::ImageDecoder;
    if format == image::ImageFormat::Hdr {
        let mut decoder = image::codecs::hdr::HdrDecoder::new(HdrBytes::new(bytes))?;
        decoder.set_limits(limits)?;
        return Ok(Box::new(decoder));
    }
    let mut reader = image::ImageReader::with_format(io::Cursor::new(bytes), format);
    reader.limits(limits);
    Ok(Box::new(reader.into_decoder()?))
}

/// Decode an image from memory with `format`, matching
/// `image::load_from_memory_with_format` while also accepting `#?RGBE` HDR.
pub fn load_from_memory_with_format(
    bytes: &[u8],
    format: image::ImageFormat,
) -> image::ImageResult<image::DynamicImage> {
    use image::ImageDecoder;
    if format == image::ImageFormat::Hdr {
        let mut limits = image::Limits::default();
        let mut decoder = image::codecs::hdr::HdrDecoder::new(HdrBytes::new(bytes))?;
        limits.reserve(decoder.total_bytes())?;
        decoder.set_limits(limits)?;
        return image::DynamicImage::from_decoder(decoder);
    }
    image::load_from_memory_with_format(bytes, format)
}

/// Read Radiance HDR dimensions from bytes without decoding scanlines.
pub fn dimensions_from_bytes(bytes: &[u8]) -> image::ImageResult<(u32, u32)> {
    use image::ImageDecoder;
    Ok(image::codecs::hdr::HdrDecoder::new(HdrBytes::new(bytes))?.dimensions())
}

/// Read Radiance HDR dimensions from a stream without reading past the header.
pub fn dimensions_from_read<R: Read>(mut reader: R) -> image::ImageResult<(u32, u32)> {
    use image::ImageDecoder;
    let mut head = [0u8; RGBE_MAGIC.len() + 1];
    let mut read = 0;
    while read < head.len() {
        match reader.read(&mut head[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
    let decoder = image::codecs::hdr::HdrDecoder::new(HdrBytes::new(&head[..read]).chain(reader))?;
    Ok(decoder.dimensions())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_radiance_hdr() -> Vec<u8> {
        let pixels = [
            image::Rgb([0.25f32, 0.5, 4.0]),
            image::Rgb([1.0, 2.0, 0.125]),
            image::Rgb([0.0, 8.0, 0.5]),
            image::Rgb([3.5, 0.25, 1.5]),
            image::Rgb([0.5, 0.5, 0.5]),
            image::Rgb([16.0, 0.0, 2.0]),
        ];
        let mut bytes = Vec::new();
        image::codecs::hdr::HdrEncoder::new(&mut bytes)
            .encode(&pixels, 3, 2)
            .expect("encode sample HDR");
        assert!(bytes.starts_with(b"#?RADIANCE\n"));
        bytes
    }

    fn rewrite_magic(radiance: &[u8], magic_line: &[u8]) -> Vec<u8> {
        let rest = radiance.strip_prefix(b"#?RADIANCE\n").expect("RADIANCE header");
        let mut out = Vec::with_capacity(magic_line.len() + rest.len());
        out.extend_from_slice(magic_line);
        out.extend_from_slice(rest);
        out
    }

    #[test]
    fn rgbe_magic_variants_decode_identically_to_radiance() {
        let radiance = sample_radiance_hdr();
        let expected =
            load_from_memory_with_format(&radiance, image::ImageFormat::Hdr).unwrap().into_rgb32f();

        for magic in [&b"#?RGBE\n"[..], b"#?RGBE\r\n", b"#?RGBE Photoshop\n", b"#?RGBE\tcomment\n"] {
            let rgbe = rewrite_magic(&radiance, magic);
            assert!(is_rgbe_hdr(&rgbe), "{magic:?}");
            assert_eq!(guess_format(&rgbe).unwrap(), image::ImageFormat::Hdr);
            assert_eq!(dimensions_from_bytes(&rgbe).unwrap(), (3, 2));
            assert_eq!(dimensions_from_read(io::Cursor::new(&rgbe)).unwrap(), (3, 2));

            let loaded = load_from_memory_with_format(&rgbe, image::ImageFormat::Hdr)
                .unwrap()
                .into_rgb32f();
            assert_eq!(loaded, expected);

            let decoder =
                open_decoder(image::ImageFormat::Hdr, &rgbe, image::Limits::default()).unwrap();
            let decoded = image::DynamicImage::from_decoder(decoder).unwrap().into_rgb32f();
            assert_eq!(decoded, expected);
        }
    }

    #[test]
    fn rgbe_stream_handles_short_reads() {
        struct OneByteReader<'a>(&'a [u8]);
        impl Read for OneByteReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.0.is_empty() || buf.is_empty() {
                    return Ok(0);
                }
                buf[0] = self.0[0];
                self.0 = &self.0[1..];
                Ok(1)
            }
        }

        let rgbe = rewrite_magic(&sample_radiance_hdr(), b"#?RGBE\n");
        assert_eq!(dimensions_from_read(OneByteReader(&rgbe)).unwrap(), (3, 2));

        let mut adapter = HdrBytes::new(&rgbe);
        let mut normalized = Vec::new();
        let mut chunk = [0u8; 3];
        loop {
            let n = adapter.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            normalized.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(normalized, sample_radiance_hdr());
    }

    #[test]
    fn invalid_rgbe_prefixes_are_not_accepted() {
        assert!(!is_rgbe_hdr(b"#?RGBE"));
        assert!(!is_rgbe_hdr(b"#?RGBEX\n"));
        assert!(!is_rgbe_hdr(b"#?RADIANCE\n"));
        assert!(guess_format(b"#?RGBE").is_err());
        assert!(guess_format(b"#?RGBEX\n").is_err());
        assert!(load_from_memory_with_format(b"#?RGBEX\n", image::ImageFormat::Hdr).is_err());
        assert!(dimensions_from_bytes(b"not an hdr").is_err());
        assert!(dimensions_from_read(io::Cursor::new(b"not an hdr")).is_err());
    }
}

// see https://github.com/openexr/openexr/blob/master/OpenEXR/IlmImf/ImfCompressor.cpp

use super::{optimize_bytes::*, *};
use crate::error::Result;
use libdeflater::{CompressionLvl, Compressor};
use std::cell::RefCell;

thread_local! {
    static COMPRESSOR: RefCell<Compressor> =
        // Level zero emits stored blocks. Level one is the fastest compressed parser.
        RefCell::new(Compressor::new(CompressionLvl::new(1).expect("valid ZIP level")));
    static COMPRESSED_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

// scanline decompression routine, see https://github.com/openexr/openexr/blob/master/OpenEXR/IlmImf/ImfScanLineInputFile.cpp
// 1. Uncompress the data, if necessary (If the line is uncompressed, it's in
//    XDR format, regardless of the compressor's output format.)
// 3. Convert one scan line's worth of pixel data back from the
//    machine-independent representation
// 4. Fill the frame buffer with pixel data, respective to sampling and whatnot

pub fn decompress_bytes(
    channels: &ChannelList,
    data_le: ByteVec,
    rectangle: IntegerBounds,
    expected_byte_size: usize,
    _pedantic: bool,
) -> Result<ByteVec> {
    let options = zune_inflate::DeflateOptions::default()
        .set_limit(expected_byte_size)
        .set_size_hint(expected_byte_size);
    let mut decoder = zune_inflate::DeflateDecoder::new_with_options(&data_le, options);
    let mut decompressed_le =
        decoder.decode_zlib().map_err(|_| Error::invalid("zlib-compressed data malformed"))?;

    differences_to_samples(&mut decompressed_le);
    interleave_byte_blocks(&mut decompressed_le);

    super::convert_little_endian_to_current(decompressed_le, channels, rectangle)
    // TODO no alloc
}

pub fn compress_bytes(
    channels: &ChannelList,
    uncompressed_ne: ByteVec,
    rectangle: IntegerBounds,
) -> Result<ByteVec> {
    let raw = convert_current_to_little_endian(uncompressed_ne, channels, rectangle)?;
    // OpenEXR stores an expanding chunk verbatim. Keep the original and give
    // libdeflate room only for a payload smaller than the raw scanlines.
    let limit = raw.len().saturating_sub(1);
    let mut compressed = None;
    with_reused_buffer(raw.len(), |packed| {
        let (even, odd) = packed.split_at_mut(raw.len().div_ceil(2));
        for ((even, odd), pair) in even.iter_mut().zip(odd).zip(raw.chunks_exact(2)) {
            *even = pair[0];
            *odd = pair[1];
        }
        if raw.len() % 2 != 0 {
            even[even.len() - 1] = raw[raw.len() - 1];
        }
        samples_to_differences(packed);
        COMPRESSED_SCRATCH.with_borrow_mut(|scratch| {
            if scratch.len() < limit {
                scratch.resize(limit, 0);
            }
            if let Ok(size) = COMPRESSOR.with_borrow_mut(|compressor| {
                compressor.zlib_compress(packed, &mut scratch[..limit])
            }) {
                compressed = Some(scratch[..size].to_vec());
            }
        });
    });
    Ok(compressed.unwrap_or(raw))
}

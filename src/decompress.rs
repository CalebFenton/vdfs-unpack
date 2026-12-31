use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::io::Read;

use crate::disk::*;
use crate::extents::{extents_read_data, extents_resolve_fork};
use crate::reader::ImageReader;

#[derive(Clone, Copy)]
enum ComprType {
    Zlib,
    Gzip,
    Lzo,
    Zstd,
}

struct CompDescriptor {
    offset: usize,
    auth_prefix: u8,
    sign_type: u8,
    compr_type: ComprType,
    extents_num: usize,
    unpacked_size: u64,
}

pub fn is_compressed_file(flags: u32) -> bool {
    flags & VDFS4_COMPRESSED_FILE != 0
}

fn detect_compr_type(name: &[u8]) -> Option<ComprType> {
    match name {
        b"Zip" => Some(ComprType::Zlib),
        b"Gzp" => Some(ComprType::Gzip),
        b"Lzo" => Some(ComprType::Lzo),
        b"Zst" => Some(ComprType::Zstd),
        _ => None,
    }
}

fn decompress_with(data: &[u8], ctype: ComprType) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    match ctype {
        ComprType::Zlib => {
            flate2::read::ZlibDecoder::new(data)
                .read_to_end(&mut output)
                .context("zlib decompression failed")?;
        }
        ComprType::Gzip => {
            flate2::read::GzDecoder::new(data)
                .read_to_end(&mut output)
                .context("gzip decompression failed")?;
        }
        ComprType::Zstd => {
            zstd::stream::read::Decoder::new(data)
                .context("zstd decoder init failed")?
                .read_to_end(&mut output)
                .context("zstd decompression failed")?;
        }
        ComprType::Lzo => bail!("LZO decompression is not supported by this build"),
    }
    Ok(output)
}

// Both descriptor layouts end with the same 32-byte tail starting at `magic`.
// Layout 06 prepends 7 reserved bytes and `sign_type`; layout 05 omits them
// and assumes RSA-1024 when authenticated (HinTak/vdfs-tools lib/decompress.c).
fn parse_descriptor(data: &[u8]) -> Result<CompDescriptor> {
    if data.len() < VDFS4_COMPR_FILE_DESC_LEN_05 {
        bail!(
            "compressed blob too small for descriptor ({} bytes)",
            data.len()
        );
    }

    let tail = &data[data.len() - VDFS4_COMPR_FILE_DESC_LEN_05..];
    let auth_prefix = tail[0];
    let compr_type =
        detect_compr_type(&tail[1..4]).context("unknown compression type in descriptor")?;
    let extents_num = read_u16_le(tail, 4) as usize;
    let layout_version = read_u16_le(tail, 6);
    let unpacked_size = read_u64_le(tail, 8);

    let (offset, sign_type) = match layout_version {
        VDFS4_COMPR_LAYOUT_VER_06 => {
            let offset = data
                .len()
                .checked_sub(VDFS4_COMPR_FILE_DESC_LEN_06)
                .context("compressed blob too small for layout 06 descriptor")?;
            (offset, data[offset + 7])
        }
        VDFS4_COMPR_LAYOUT_VER_05 => (
            data.len() - VDFS4_COMPR_FILE_DESC_LEN_05,
            VDFS4_SIGN_RSA1024,
        ),
        other => bail!("unsupported compressed file layout version: {other:#06x}"),
    };

    Ok(CompDescriptor {
        offset,
        auth_prefix,
        sign_type,
        compr_type,
        extents_num,
        unpacked_size,
    })
}

// Authenticated blobs place one digest per extent plus one file digest,
// followed by an optional RSA signature, between the extent table and the
// descriptor.
fn auth_trailer_len(auth_prefix: u8, sign_type: u8, extents_num: usize) -> Result<usize> {
    let hash_len = match auth_prefix {
        VDFS4_COMPR_DESCR_START => return Ok(0),
        VDFS4_MD5_AUTH => VDFS4_MD5_HASH_LEN,
        VDFS4_SHA1_AUTH => VDFS4_SHA1_HASH_LEN,
        VDFS4_SHA256_AUTH => VDFS4_SHA256_HASH_LEN,
        other => bail!("unknown compressed file authentication prefix: {other:#04x}"),
    };
    let sign_len = match sign_type {
        VDFS4_SIGN_NONE => 0,
        VDFS4_SIGN_RSA1024 => VDFS4_RSA1024_SIGN_LEN,
        VDFS4_SIGN_RSA2048 => VDFS4_RSA2048_SIGN_LEN,
        other => bail!("unknown compressed file signature type: {other}"),
    };
    extents_num
        .checked_add(1)
        .and_then(|count| count.checked_mul(hash_len))
        .and_then(|hashes| hashes.checked_add(sign_len))
        .context("compressed file authentication table size overflow")
}

// Extent-based compressed blob layout:
//   [chunk data][comp_extent table][hashes + signature (if authenticated)][descriptor]
// Extent `start` is a byte offset within this blob, and table order is the
// logical chunk order rather than file-offset order.
fn decompress_blob(data: &[u8]) -> Result<Vec<u8>> {
    let descr = parse_descriptor(data)?;
    let auth_len = auth_trailer_len(descr.auth_prefix, descr.sign_type, descr.extents_num)?;

    let extent_size = std::mem::size_of::<Vdfs4CompExtent>();
    let table_size = descr
        .extents_num
        .checked_mul(extent_size)
        .context("compressed extent table size overflow")?;
    let table_offset = descr
        .offset
        .checked_sub(auth_len)
        .and_then(|end| end.checked_sub(table_size))
        .context("compressed extent table lies outside file data")?;

    let mut result = Vec::new();
    for i in 0..descr.extents_num {
        let off = table_offset + i * extent_size;
        let flags = read_u16_le(data, off + 2);
        let chunk_len = read_u32_le(data, off + 4) as usize;
        let start = usize::try_from(read_u64_le(data, off + 8))
            .with_context(|| format!("compressed extent #{i} start offset overflows usize"))?;

        if chunk_len == 0 {
            continue;
        }
        if flags & VDFS4_CHUNK_FLAG_ENCRYPTED != 0 {
            bail!("compressed extent #{i} is encrypted; decryption is not supported");
        }

        let end = start
            .checked_add(chunk_len)
            .filter(|&end| end <= table_offset)
            .with_context(|| {
                format!(
                    "compressed extent #{i} out of bounds (start={start:#x}, len={chunk_len}, data_area={table_offset:#x})"
                )
            })?;
        let chunk = &data[start..end];

        if flags & VDFS4_CHUNK_FLAG_UNCOMPR != 0 {
            result.extend_from_slice(chunk);
        } else {
            let decompressed = decompress_with(chunk, descr.compr_type).with_context(|| {
                format!("decompressing extent #{i} (start={start:#x}, len={chunk_len})")
            })?;
            result.extend_from_slice(&decompressed);
        }
    }

    if result.len() as u64 != descr.unpacked_size {
        bail!(
            "decompressed size mismatch: expected {} bytes, got {}",
            descr.unpacked_size,
            result.len()
        );
    }

    Ok(result)
}

pub fn decompress_file(
    reader: &ImageReader,
    fork: &Vdfs4Fork,
    object_id: u64,
    overflow: &HashMap<u64, Vec<(u64, Vdfs4Extent)>>,
) -> Result<Vec<u8>> {
    if fork.total_blocks_count == 0 {
        // Inline compressed forks store [comp_type: 3][comp_size: 1][payload]
        // in fork.data, and fork.size_in_bytes holds the uncompressed size.
        let ctype =
            detect_compr_type(&fork.data[0..3]).context("unknown inline compression type")?;
        let comp_size = fork.data[3] as usize;
        let end = (4 + comp_size).min(fork.data.len());
        let mut result = decompress_with(&fork.data[4..end], ctype)?;
        result.truncate(fork.size_in_bytes as usize);
        return Ok(result);
    }

    // For extent-based compressed forks, fork.size_in_bytes is the compressed blob size.
    let comp_total = fork.size_in_bytes;
    let extents = extents_resolve_fork(fork, comp_total, overflow, object_id)?;
    if extents.is_empty() {
        bail!("compressed file has no extents");
    }
    let data = extents_read_data(reader, &extents, 0, comp_total)?;
    decompress_blob(&data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    fn zlib_compress(input: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(input).expect("zlib write");
        enc.finish().expect("zlib finish")
    }

    fn build_blob(
        auth_prefix: u8,
        layout_version: u16,
        sign_type: u8,
        auth_trailer_bytes: usize,
        unpacked_size: u64,
        chunks: &[(&[u8], u16)],
        reverse_table_order: bool,
    ) -> Vec<u8> {
        let mut blob = Vec::new();
        let mut extents = Vec::with_capacity(chunks.len());
        for &(payload, flags) in chunks {
            let start = blob.len() as u64;
            blob.extend_from_slice(payload);
            extents.push((flags, payload.len() as u32, start));
        }
        if reverse_table_order {
            extents.reverse();
        }
        for (flags, len_bytes, start) in extents {
            blob.extend_from_slice(b"XT");
            blob.extend_from_slice(&flags.to_le_bytes());
            blob.extend_from_slice(&len_bytes.to_le_bytes());
            blob.extend_from_slice(&start.to_le_bytes());
        }

        blob.resize(blob.len() + auth_trailer_bytes, 0xAA);

        if layout_version == VDFS4_COMPR_LAYOUT_VER_06 {
            blob.extend_from_slice(&[0u8; 7]);
            blob.push(sign_type);
        }
        blob.push(auth_prefix);
        blob.extend_from_slice(b"Zip");
        blob.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
        blob.extend_from_slice(&layout_version.to_le_bytes());
        blob.extend_from_slice(&unpacked_size.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&17u32.to_le_bytes());
        blob.extend_from_slice(&[0u8; 8]);
        blob
    }

    #[test]
    fn decompresses_hzip_multi_extent_with_uncompressed_chunk_and_rsa2048() {
        let c0 = b"first chunk plain bytes";
        let c1 = b"second chunk compressed payload repeated repeated repeated";
        let c1_zlib = zlib_compress(c1);
        let expected: Vec<u8> = [c1.as_slice(), c0.as_slice()].concat();

        // 2 extents => (2 + 1) * 32-byte SHA-256 digests + 256-byte RSA-2048 signature.
        let blob = build_blob(
            VDFS4_SHA256_AUTH,
            VDFS4_COMPR_LAYOUT_VER_06,
            VDFS4_SIGN_RSA2048,
            3 * 32 + 256,
            expected.len() as u64,
            &[(c0, VDFS4_CHUNK_FLAG_UNCOMPR), (&c1_zlib, 0)],
            true,
        );

        let actual = decompress_blob(&blob).expect("hZip blob should decompress");
        assert_eq!(actual, expected);
    }

    #[test]
    fn decompresses_unauthenticated_and_all_auth_hash_variants() {
        let payload = b"hello vdfs4 authentication variants";
        let compressed = zlib_compress(payload);

        for (prefix, sign_type, auth_trailer_bytes) in [
            (VDFS4_COMPR_DESCR_START, VDFS4_SIGN_NONE, 0),
            (VDFS4_COMPR_DESCR_START, VDFS4_SIGN_RSA2048, 0),
            (VDFS4_MD5_AUTH, VDFS4_SIGN_NONE, 2 * 16),
            (VDFS4_MD5_AUTH, VDFS4_SIGN_RSA1024, 2 * 16 + 128),
            (VDFS4_SHA1_AUTH, VDFS4_SIGN_RSA1024, 2 * 20 + 128),
            (VDFS4_SHA256_AUTH, VDFS4_SIGN_NONE, 2 * 32),
            (VDFS4_SHA256_AUTH, VDFS4_SIGN_RSA1024, 2 * 32 + 128),
            (VDFS4_SHA256_AUTH, VDFS4_SIGN_RSA2048, 2 * 32 + 256),
        ] {
            let blob = build_blob(
                prefix,
                VDFS4_COMPR_LAYOUT_VER_06,
                sign_type,
                auth_trailer_bytes,
                payload.len() as u64,
                &[(&compressed, 0)],
                false,
            );
            let actual = decompress_blob(&blob)
                .unwrap_or_else(|e| panic!("prefix={prefix:#x} sign={sign_type}: {e:#}"));
            assert_eq!(actual, payload);
        }
    }

    #[test]
    fn decompresses_layout_ver_05_unauthenticated_and_authenticated() {
        let payload = b"ver05";
        let compressed = zlib_compress(payload);

        let unauth = build_blob(
            VDFS4_COMPR_DESCR_START,
            VDFS4_COMPR_LAYOUT_VER_05,
            VDFS4_SIGN_NONE,
            0,
            payload.len() as u64,
            &[(&compressed, 0)],
            false,
        );
        assert_eq!(
            decompress_blob(&unauth).expect("unauth ver 05 should decompress"),
            payload
        );

        // Authenticated layout 05 implies a 128-byte RSA-1024 signature.
        let auth = build_blob(
            VDFS4_SHA256_AUTH,
            VDFS4_COMPR_LAYOUT_VER_05,
            VDFS4_SIGN_RSA1024,
            2 * 32 + 128,
            payload.len() as u64,
            &[(&compressed, 0)],
            false,
        );
        assert_eq!(
            decompress_blob(&auth).expect("auth ver 05 should decompress"),
            payload
        );
    }

    #[test]
    fn rejects_encrypted_chunk_instead_of_emitting_ciphertext() {
        let ciphertext = b"not plaintext";
        let blob = build_blob(
            VDFS4_SHA256_AUTH,
            VDFS4_COMPR_LAYOUT_VER_06,
            VDFS4_SIGN_NONE,
            2 * 32,
            ciphertext.len() as u64,
            &[(ciphertext, VDFS4_CHUNK_FLAG_ENCRYPTED)],
            false,
        );
        let err = decompress_blob(&blob).expect_err("encrypted chunk must fail");
        assert!(
            err.to_string().contains("encrypted"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn rejects_out_of_bounds_extent_and_huge_unpacked_size_without_oom() {
        let payload = b"small";
        let compressed = zlib_compress(payload);

        let huge_unpacked = build_blob(
            VDFS4_SHA256_AUTH,
            VDFS4_COMPR_LAYOUT_VER_06,
            VDFS4_SIGN_NONE,
            2 * 32,
            u64::MAX,
            &[(&compressed, 0)],
            false,
        );
        let err = decompress_blob(&huge_unpacked).expect_err("size mismatch must fail");
        assert!(
            err.to_string().contains("decompressed size mismatch"),
            "unexpected error: {err:#}"
        );

        let mut oob = build_blob(
            VDFS4_COMPR_DESCR_START,
            VDFS4_COMPR_LAYOUT_VER_06,
            VDFS4_SIGN_NONE,
            0,
            payload.len() as u64,
            &[(&compressed, 0)],
            false,
        );
        let ext_start_field = oob.len() - VDFS4_COMPR_FILE_DESC_LEN_06 - 8;
        oob[ext_start_field..ext_start_field + 8].copy_from_slice(&100u64.to_le_bytes());
        let err = decompress_blob(&oob).expect_err("out-of-bounds extent must fail");
        assert!(
            err.to_string().contains("out of bounds"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn rejects_truncated_blob_for_layout_ver_05_without_oob_read() {
        let empty = build_blob(
            VDFS4_COMPR_DESCR_START,
            VDFS4_COMPR_LAYOUT_VER_05,
            VDFS4_SIGN_NONE,
            0,
            0,
            &[],
            false,
        );
        assert_eq!(empty.len(), VDFS4_COMPR_FILE_DESC_LEN_05);
        assert!(
            decompress_blob(&empty)
                .expect("empty ver 05 blob")
                .is_empty()
        );

        let too_short = vec![0u8; VDFS4_COMPR_FILE_DESC_LEN_05 - 1];
        assert!(decompress_blob(&too_short).is_err());
    }
}

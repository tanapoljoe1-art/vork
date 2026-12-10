//! SHA-256 backed by `ring::digest::SHA256` (AVX2+BMI2 / SHA-NI / ARMv8-SHA2 assembly).

use std::fmt;
use std::io;

/// Streaming SHA-256 hasher backed by `ring`.
pub struct Sha256(ring::digest::Context);

/// 32-byte SHA-256 digest with lowercase hex formatting (`{:x}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sha256Digest([u8; 32]);

impl Sha256 {
    pub fn new() -> Self {
        Self(ring::digest::Context::new(&ring::digest::SHA256))
    }

    pub fn update(&mut self, data: impl AsRef<[u8]>) {
        self.0.update(data.as_ref());
    }

    pub fn finalize(self) -> Sha256Digest {
        Sha256Digest::from_ring(self.0.finish())
    }

    pub fn digest(data: impl AsRef<[u8]>) -> Sha256Digest {
        Sha256Digest::from_ring(ring::digest::digest(&ring::digest::SHA256, data.as_ref()))
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl io::Write for Sha256 {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Sha256Digest {
    fn from_ring(digest: ring::digest::Digest) -> Self {
        let bytes: [u8; 32] = digest
            .as_ref()
            .try_into()
            .expect("SHA-256 digest is 32 bytes");
        Self(bytes)
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl AsRef<[u8]> for Sha256Digest {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<Sha256Digest> for [u8; 32] {
    fn from(digest: Sha256Digest) -> Self {
        digest.0
    }
}

impl fmt::LowerHex for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn matches_fips_180_4_vectors_and_streaming() {
        let vectors = [
            (
                &b""[..],
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                &b"abc"[..],
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                &b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                &b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"[..],
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];

        for (input, expected) in vectors {
            let one_shot = Sha256::digest(input);
            assert_eq!(format!("{one_shot:x}"), expected);

            let mut streamed = Sha256::new();
            for chunk in input.chunks(7) {
                streamed.update(chunk);
            }
            assert_eq!(streamed.finalize(), one_shot);

            let mut writer = Sha256::new();
            writer.write_all(input).unwrap();
            assert_eq!(writer.finalize(), one_shot);
        }
    }
}

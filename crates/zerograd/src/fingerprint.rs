//! A fingerprint is the SHA-256 hash of some bytes, written as "sha256:<64 hex letters>".
//! Two files with the same fingerprint have the same contents.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::str::FromStr;

use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const PREFIX: &str = "sha256:";

/// serde stores it as a plain string and checks it with `FromStr` when reading.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Fingerprint(String);

impl Fingerprint {
    pub fn of_bytes(bytes: &[u8]) -> Fingerprint {
        Fingerprint(format!("{PREFIX}{}", hex::encode(Sha256::digest(bytes))))
    }

    /// Reads the file 1 MB at a time, so a 1.75 GB model never sits in memory at once.
    pub fn of_file(path: &Path) -> anyhow::Result<Fingerprint> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf).with_context(|| format!("reading {}", path.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(Fingerprint(format!("{PREFIX}{}", hex::encode(hasher.finalize()))))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The first 12 hex letters: enough to tell releases apart in names and folders.
    pub fn short(&self) -> &str {
        &self.0[PREFIX.len()..PREFIX.len() + 12]
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for Fingerprint {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Fingerprint> {
        let Some(hex) = s.strip_prefix(PREFIX) else {
            bail!("fingerprint must start with {PREFIX:?}: {s:?}");
        };
        // Lowercase only, so one hash has exactly one spelling.
        if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            bail!("fingerprint must be {PREFIX} plus 64 lowercase hex letters: {s:?}");
        }
        Ok(Fingerprint(s.to_string()))
    }
}

impl TryFrom<String> for Fingerprint {
    type Error = anyhow::Error;
    fn try_from(s: String) -> anyhow::Result<Fingerprint> {
        s.parse()
    }
}

impl From<Fingerprint> for String {
    fn from(f: Fingerprint) -> String {
        f.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_of_known_bytes() {
        let f = Fingerprint::of_bytes(b"abc");
        assert_eq!(f.as_str(), "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(f.short(), "ba7816bf8f01");
        assert!("sha256:XYZ".parse::<Fingerprint>().is_err());
    }
}

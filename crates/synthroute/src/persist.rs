//! Model files: a magic header, a format version, a kind, and a postcard payload
//! (decision D-004). Unlike pickle, loading one can't run code.

use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;
use synthroute_core::{Result, SynthError};

const MAGIC: &[u8; 4] = b"SRM1";
/// Bump this when saved structures change in a way old files can't satisfy.
const FORMAT_VERSION: u32 = 1;

/// What a model file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Kind {
    SingleTable = 1,
    MultiTable = 2,
    Sequential = 3,
}

impl Kind {
    fn name(byte: u8) -> &'static str {
        match byte {
            1 => "a single-table model",
            2 => "a multi-table model",
            3 => "a sequential model",
            _ => "an unknown kind of model",
        }
    }
}

/// Reads which kind of model a file holds, without loading it.
pub fn model_kind(path: &Path) -> Result<Kind> {
    let display = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| SynthError::io(&display, e))?;
    if bytes.len() < 9 || &bytes[..4] != MAGIC {
        return Err(SynthError::ModelFile(format!(
            "{display} isn't a SynthRoute model file"
        )));
    }
    match bytes[8] {
        1 => Ok(Kind::SingleTable),
        2 => Ok(Kind::MultiTable),
        3 => Ok(Kind::Sequential),
        other => Err(SynthError::ModelFile(format!(
            "{display} holds an unknown kind of model ({other})"
        ))),
    }
}

/// Writes a model to a file, replacing the file only once fully written, so a
/// failure can't leave a corrupt model behind.
pub(crate) fn write<T: Serialize>(path: &Path, kind: Kind, value: &T) -> Result<()> {
    let display = path.display().to_string();
    let payload = postcard::to_stdvec(value)
        .map_err(|e| SynthError::ModelFile(format!("couldn't encode the model: {e}")))?;
    let mut bytes = Vec::with_capacity(payload.len() + 9);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    bytes.push(kind as u8);
    bytes.extend_from_slice(&payload);
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    std::fs::write(&temporary, &bytes).map_err(|e| SynthError::io(&display, e))?;
    std::fs::rename(&temporary, path).map_err(|e| SynthError::io(&display, e))
}

/// Reads a model from a file, checking its header before decoding anything.
pub(crate) fn read<T: DeserializeOwned>(path: &Path, kind: Kind) -> Result<T> {
    let display = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| SynthError::io(&display, e))?;
    decode(&bytes, kind, &display)
}

fn decode<T: DeserializeOwned>(bytes: &[u8], kind: Kind, display: &str) -> Result<T> {
    if bytes.len() < 9 || &bytes[..4] != MAGIC {
        return Err(SynthError::ModelFile(format!(
            "{display} isn't a SynthRoute model file"
        )));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != FORMAT_VERSION {
        return Err(SynthError::ModelFile(format!(
            "{display} uses model format {version}, but this version reads format {FORMAT_VERSION}. Train the model again."
        )));
    }
    if bytes[8] != kind as u8 {
        return Err(SynthError::ModelFile(format!(
            "{display} holds {}, not {}",
            Kind::name(bytes[8]),
            Kind::name(kind as u8)
        )));
    }
    postcard::from_bytes(&bytes[9..])
        .map_err(|e| SynthError::ModelFile(format!("{display} is damaged or incomplete: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(value: &Vec<u32>) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.push(Kind::SingleTable as u8);
        bytes.extend_from_slice(&postcard::to_stdvec(value).unwrap());
        bytes
    }

    #[test]
    fn a_valid_header_decodes() {
        let bytes = encoded(&vec![1, 2, 3]);
        let value: Vec<u32> = decode(&bytes, Kind::SingleTable, "m").unwrap();
        assert_eq!(value, vec![1, 2, 3]);
    }

    #[test]
    fn other_files_are_rejected_before_decoding() {
        let error = decode::<Vec<u32>>(b"not a model", Kind::SingleTable, "m")
            .unwrap_err()
            .to_string();
        assert!(error.contains("isn't a SynthRoute model"), "{error}");
        assert!(decode::<Vec<u32>>(b"", Kind::SingleTable, "m").is_err());
    }

    #[test]
    fn other_versions_say_to_train_again() {
        let mut bytes = encoded(&vec![1]);
        bytes[4] = 99;
        let error = decode::<Vec<u32>>(&bytes, Kind::SingleTable, "m")
            .unwrap_err()
            .to_string();
        assert!(error.contains("Train the model again"), "{error}");
    }

    #[test]
    fn a_model_of_the_wrong_kind_is_named() {
        let bytes = encoded(&vec![1]);
        let error = decode::<Vec<u32>>(&bytes, Kind::MultiTable, "m")
            .unwrap_err()
            .to_string();
        assert!(error.contains("a single-table model"), "{error}");
    }

    #[test]
    fn damaged_payloads_are_reported_not_panicked_on() {
        let mut bytes = encoded(&vec![1, 2, 3]);
        bytes.truncate(10);
        let error = decode::<Vec<u32>>(&bytes, Kind::SingleTable, "m")
            .unwrap_err()
            .to_string();
        assert!(error.contains("damaged or incomplete"), "{error}");
    }
}

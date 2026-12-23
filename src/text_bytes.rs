//! Serializes byte strings that hold UTF-8 as text.
//!
//! A request body and its segments are JSON or plain text, but serde writes a `Vec<u8>` as
//! an array of numbers, about four characters per byte. These helpers write a string
//! instead, fall back to the array for bytes that are not UTF-8, and read either form, so
//! artifacts stored before still load.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

struct Text<'a>(&'a [u8]);

impl Serialize for Text<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match std::str::from_utf8(self.0) {
            Ok(text) => serializer.serialize_str(text),
            Err(_) => self.0.serialize(serializer),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stored {
    Text(String),
    Bytes(Vec<u8>),
}

impl From<Stored> for Vec<u8> {
    fn from(stored: Stored) -> Self {
        match stored {
            Stored::Text(text) => text.into_bytes(),
            Stored::Bytes(bytes) => bytes,
        }
    }
}

pub(crate) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    Text(bytes).serialize(serializer)
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
    Stored::deserialize(deserializer).map(Into::into)
}

/// The same for a list of byte strings.
pub(crate) mod list {
    use super::{Stored, Text};
    use serde::{Deserialize, Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        items: &[Vec<u8>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(items.iter().map(|bytes| Text(bytes)))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<u8>>, D::Error> {
        let items = Vec::<Stored>::deserialize(deserializer)?;
        Ok(items.into_iter().map(Into::into).collect())
    }
}

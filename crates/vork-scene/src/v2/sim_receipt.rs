//! Trusted library contracts for GPU diagnostic receipts read after simulation requests.
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;
use std::sync::atomic::AtomicBool;

/// One structured diagnostic notice produced by a simulation receipt decoder.
#[derive(Debug)]
pub struct ReceiptDiagnostic {
    pub code: &'static str,
    pub payload: serde_json::Value,
    pub message: String,
}

/// Static contract describing a simulation library's GPU diagnostic receipt.
pub struct ReceiptContract {
    pub name: &'static str,
    pub status_binding: &'static str,
    pub words: u32,
    /// Whether take capture reads the same status buffer and owns its reporting.
    pub suppressed_by_take_capture: bool,
    /// Diagnostic codes from this receipt presented as a single line without summary noise.
    pub line_only_codes: &'static [&'static str],
    /// Diagnostic code emitted if GPU readback for this receipt fails.
    pub readback_error_code: &'static str,
    pub on_readback_error: fn(&str, &str, &str) -> ReceiptDiagnostic,
    pub decode: fn(&[u32], &str, &AtomicBool, &AtomicBool) -> Vec<ReceiptDiagnostic>,
    /// Optional human-readable reason for a `(code, required)` failure pair.
    pub failure_reason: Option<fn(u32, u32) -> String>,
}

const LIBRARIES: &[&[ReceiptContract]] = include!("../../../../libraries/sim/receipts.rs");

#[derive(Clone, Copy)]
pub struct SimReceipt(&'static ReceiptContract);

impl PartialEq for SimReceipt {
    fn eq(&self, other: &Self) -> bool {
        self.0.name == other.0.name
    }
}

impl Eq for SimReceipt {}

impl std::fmt::Debug for SimReceipt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0.name)
    }
}

impl SimReceipt {
    pub fn named(name: &str) -> Option<Self> {
        LIBRARIES
            .iter()
            .flat_map(|receipts| receipts.iter())
            .find(|receipt| receipt.name == name)
            .map(Self)
    }

    pub fn contract(self) -> &'static ReceiptContract {
        self.0
    }

    pub fn is_line_only_code(code: &str) -> bool {
        LIBRARIES
            .iter()
            .flat_map(|receipts| receipts.iter())
            .any(|receipt| receipt.line_only_codes.contains(&code))
    }

    pub fn is_readback_error_code(code: &str) -> bool {
        LIBRARIES
            .iter()
            .flat_map(|receipts| receipts.iter())
            .any(|receipt| receipt.readback_error_code == code)
    }
}

impl Serialize for SimReceipt {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.name)
    }
}

impl<'de> Deserialize<'de> for SimReceipt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = Cow::<'de, str>::deserialize(deserializer)?;
        Self::named(&name).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown simulation receipt {name:?}"))
        })
    }
}

impl JsonSchema for SimReceipt {
    fn schema_name() -> Cow<'static, str> {
        "SimReceipt".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        let names: Vec<_> = LIBRARIES
            .iter()
            .flat_map(|receipts| receipts.iter().map(|receipt| receipt.name))
            .collect();
        json_schema!({"type": "string", "enum": names})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn registered_receipts_round_trip_and_are_unique() {
        let mut names = BTreeSet::new();
        for receipt in LIBRARIES.iter().flat_map(|receipts| receipts.iter()) {
            assert!(names.insert(receipt.name), "duplicate receipt {}", receipt.name);
            let json = serde_json::json!(receipt.name);
            let parsed: SimReceipt = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(serde_json::to_value(parsed).unwrap(), json);
            assert!(receipt.words > 0);
        }
        assert!(serde_json::from_value::<SimReceipt>(serde_json::json!("unknown")).is_err());
    }
}

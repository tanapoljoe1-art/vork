//! Vork's JSON boundary: recursively sorted object keys and explicit float parsing
//! precision, independent of features unified by embedded engines.
//!
//! All serde_json types and parsing APIs are shared with upstream. The
//! text/byte output helpers below sort object keys and escape non-ASCII
//! characters for readers that default to legacy encodings. Arrays retain
//! their order. Use these helpers for files, protocol replies and cache identities.
//! Derive identities from parsed values, so the input's escape spelling does
//! not matter. Upgrading from the UTF-8 writer can cause a one-time miss for
//! cache entries whose JSON keys contained non-ASCII characters.
use serde::Serialize;
pub use serde_json::*;
use std::io::{self, Write};

fn sorted<T: ?Sized + Serialize>(value: &T) -> Result<Value> {
    // Serialize first instead of to_value: f32 must retain its short f32 decimal
    // spelling. arbitrary_precision preserves these tokens (and exact clocks)
    // through this pass without converting them to f64.
    let bytes = serde_json::to_vec(value)?;
    let mut deserializer = serde_json::Deserializer::from_slice(&bytes);
    // These bytes are our own serialized output, not user input. Sorting must
    // not impose the input parser's depth limit on values we can serialize.
    deserializer.disable_recursion_limit();
    let mut value = <Value as serde::Deserialize>::deserialize(&mut deserializer)?;
    value.sort_all_objects();
    Ok(value)
}

pub fn to_vec<T: ?Sized + Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(128);
    to_writer(&mut bytes, value)?;
    Ok(bytes)
}
pub fn to_vec_pretty<T: ?Sized + Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(128);
    to_writer_pretty(&mut bytes, value)?;
    Ok(bytes)
}
/// Serialize an existing JSON value with sorted keys without serializing and
/// parsing an intermediate copy. Its numbers already own their JSON tokens.
pub fn value_to_vec(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(128);
    value_to_writer(&mut bytes, value)?;
    Ok(bytes)
}

/// Stream a parsed value as compact ASCII JSON with recursively sorted keys.
pub fn value_to_writer<W: Write>(writer: W, value: &Value) -> Result<()> {
    to_writer_ordered(writer, &SortedValue(value))
}

/// Stream compact ASCII JSON from a serializer that already visits all object
/// members in ascending key order. Use ordered structs and maps and wrap any
/// embedded JSON values in `SortedValue`.
pub fn to_writer_ordered<W: Write, T: ?Sized + Serialize>(writer: W, value: &T) -> Result<()> {
    serde_json::to_writer(AsciiJson(writer), value)
}

pub fn value_to_vec_pretty(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(128);
    serde_json::to_writer_pretty(AsciiJson(&mut bytes), &SortedValue(value))?;
    Ok(bytes)
}

// The serializer writes non-ASCII only in string fragments, as complete UTF-8
// strings. Wrapping its writer lets compact and pretty output share escaping
// while serde_json still handles quoting, controls, and exact number tokens.
struct AsciiJson<W>(W);

impl<W: Write> Write for AsciiJson<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.write_all(bytes)?;
        Ok(bytes.len())
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_ascii() {
            return self.0.write_all(bytes);
        }
        let text = std::str::from_utf8(bytes).map_err(io::Error::other)?;
        let mut start = 0;
        for (index, character) in text.char_indices().filter(|(_, character)| !character.is_ascii()) {
            self.0.write_all(&bytes[start..index])?;
            for unit in character.encode_utf16(&mut [0; 2]) {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let mut escape = *b"\\u0000";
                for (digit, shift) in escape[2..].iter_mut().zip([12, 8, 4, 0]) {
                    *digit = HEX[usize::from((*unit >> shift) & 0xf)];
                }
                self.0.write_all(&escape)?;
            }
            start = index + character.len_utf8();
        }
        self.0.write_all(&bytes[start..])
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

/// Borrow a JSON subtree and serialize its maps in ascending key order.
pub struct SortedValue<'a>(pub &'a Value);
impl Serialize for SortedValue<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            Value::Object(object) => {
                let mut entries: Vec<_> = object.iter().collect();
                entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in entries { map.serialize_entry(key, &SortedValue(value))?; }
                map.end()
            }
            Value::Array(values) => {
                let mut sequence = serializer.serialize_seq(Some(values.len()))?;
                for value in values { sequence.serialize_element(&SortedValue(value))?; }
                sequence.end()
            }
            value => value.serialize(serializer),
        }
    }
}
pub fn to_string<T: ?Sized + Serialize>(value: &T) -> Result<String> {
    Ok(String::from_utf8(to_vec(value)?).expect("JSON output is ASCII"))
}
pub fn to_string_pretty<T: ?Sized + Serialize>(value: &T) -> Result<String> {
    Ok(String::from_utf8(to_vec_pretty(value)?).expect("JSON output is ASCII"))
}
pub fn to_writer<W: Write, T: ?Sized + Serialize>(writer: W, value: &T) -> Result<()> {
    to_writer_ordered(writer, &sorted(value)?)
}
pub fn to_writer_pretty<W: Write, T: ?Sized + Serialize>(writer: W, value: &T) -> Result<()> {
    serde_json::to_writer_pretty(AsciiJson(writer), &sorted(value)?)
}

/// An upper bound on the heap bytes the value in `deserializer` would hold
/// once parsed (beyond its own `Value` slot), found by reading it without
/// building it. A budget for parsed input admits this before parsing: a
/// two-byte array element becomes a whole `Value` slot plus its number token,
/// and a one-entry object a whole map. Nothing the bound reads is kept; the
/// reader's own scratch (at most twice its longest string) is the only
/// allocation. Callers set the reader's depth limit as their parse would.
/// An object led by serde_json's private raw-value key is refused: serde_json
/// would parse its string as JSON again.
pub fn heap_bytes_bound<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<usize, D::Error> {
    deserializer.deserialize_any(bound::Value)
}

mod bound {
    use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
    use std::fmt;

    const SLOT: usize = std::mem::size_of::<super::Value>();
    const KEY: usize = std::mem::size_of::<String>();
    /// serde_json's arbitrary-precision number arrives as a one-entry map with
    /// this key. Should the name change, a number is bounded as that map:
    /// larger, still a bound.
    const NUMBER: &str = "$serde_json::private::Number";
    /// An object whose first key is this parses its string value as JSON.
    const RAW: &str = "$serde_json::private::RawValue";

    /// Bytes a number token of `len` bytes holds: the parser starts it at 16
    /// bytes and doubles it as it grows. Strings and keys are copied exactly.
    fn token<E: de::Error>(len: usize) -> Result<usize, E> {
        len.checked_next_power_of_two().map(|bytes| bytes.max(16)).ok_or_else(|| E::custom("number token too long"))
    }

    /// A `Vec<Value>` grown by pushes holds a power of two of slots from 4.
    fn array(len: usize) -> usize { if len == 0 { 0 } else { len.next_power_of_two().max(4) * SLOT } }

    /// Containers of an `n`-entry `Map`, whichever map serde_json was built
    /// with (features unify across the build). A B-tree holds at most 11
    /// entries per node and at least 5 outside the root. An index map holds
    /// its entries in a vector no longer than its table's capacity, and a
    /// table of usize indices with one control byte per bucket plus a group.
    fn map(n: usize) -> usize {
        if n == 0 { return 0; }
        let node = 16 + 11 * (KEY + SLOT) + 12 * std::mem::size_of::<usize>();
        let btree = (1 + (n - 1) / 5) * node;
        let buckets = (2..).map(|p| 1usize << p)
            .find(|&b| if b < 8 { b - 1 } else { b / 8 * 7 } >= n).expect("map size fits usize");
        let index = buckets * (std::mem::size_of::<usize>() + 1 + std::mem::size_of::<usize>() + KEY + SLOT) + 16;
        btree.max(index)
    }

    pub(super) struct Value;
    struct Key;
    struct Token;

    impl<'de> DeserializeSeed<'de> for Token {
        type Value = usize;
        fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<usize, D::Error> {
            deserializer.deserialize_str(self)
        }
    }

    impl<'de> Visitor<'de> for Token {
        type Value = usize;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a number token") }
        fn visit_str<E: de::Error>(self, text: &str) -> Result<usize, E> { token(text.len()) }
    }

    impl<'de> DeserializeSeed<'de> for Value {
        type Value = usize;
        fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<usize, D::Error> {
            deserializer.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for Value {
        type Value = usize;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("JSON") }
        fn visit_bool<E>(self, _: bool) -> Result<usize, E> { Ok(0) }
        fn visit_unit<E>(self) -> Result<usize, E> { Ok(0) }
        fn visit_none<E>(self) -> Result<usize, E> { Ok(0) }
        // Numbers arrive as tokens (see `NUMBER`); a binary number's token is short.
        fn visit_i64<E: de::Error>(self, _: i64) -> Result<usize, E> { token(32) }
        fn visit_u64<E: de::Error>(self, _: u64) -> Result<usize, E> { token(32) }
        fn visit_f64<E: de::Error>(self, _: f64) -> Result<usize, E> { token(32) }
        fn visit_str<E>(self, text: &str) -> Result<usize, E> { Ok(text.len()) }
        fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<usize, A::Error> {
            let (mut len, mut heap) = (0usize, 0usize);
            while let Some(item) = items.next_element_seed(Value)? { len += 1; heap += item; }
            Ok(array(len) + heap)
        }
        fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<usize, A::Error> {
            let (mut len, mut heap) = (0usize, 0usize);
            while let Some(key) = fields.next_key_seed(Key)? {
                let item = match key {
                    // A number's token: a string, as serde_json parses it.
                    // A parse fails on anything else, or anything after it.
                    Class::Number if len == 0 => {
                        let item = fields.next_value_seed(Token)?;
                        return match fields.next_key_seed(Key)? { None => Ok(item), Some(_) => Err(de::Error::custom("number followed by fields")) };
                    }
                    // serde_json parses this string as JSON again, with a
                    // fresh reader and a copy at each level. Not followed.
                    Class::Raw if len == 0 => return Err(de::Error::custom("serde_json's private raw-value key")),
                    _ => fields.next_value_seed(Value)?,
                };
                len += 1;
                heap += key.bytes() + item;
            }
            Ok(map(len) + heap)
        }
    }

    enum Class { Plain(usize), Number, Raw }

    impl Class {
        fn bytes(&self) -> usize {
            match self { Self::Plain(len) => *len, Self::Number => NUMBER.len(), Self::Raw => RAW.len() }
        }
    }

    impl<'de> DeserializeSeed<'de> for Key {
        type Value = Class;
        fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<Class, D::Error> {
            deserializer.deserialize_str(self)
        }
    }

    impl<'de> Visitor<'de> for Key {
        type Value = Class;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a key") }
        fn visit_str<E>(self, key: &str) -> Result<Class, E> {
            Ok(match key { NUMBER => Class::Number, RAW => Class::Raw, key => Class::Plain(key.len()) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use vork_limits::test_heap as held;
    #[global_allocator]
    static ALLOCATOR: vork_limits::test_heap::Counting = vork_limits::test_heap::Counting;

    #[test]
    fn heap_bound_covers_what_short_text_parses_to() {
        let zeros = format!("[{}0]", "0,".repeat(99_999));
        let objects = format!("[{}{{}}]", r#"{"a":0},"#.repeat(20_000));
        let wide = format!("{{{}\"z\":1}}", (0..5_000).map(|i| format!("\"k{i}\":[1.5,\"s\"],")).collect::<String>());
        let nested = format!("{}1{}", "[".repeat(100), "]".repeat(100));
        for text in [zeros.as_str(), &objects, &wide, &nested, r#"{"$serde_json::private::Number":"1e5"}"#, r#""text""#, "-12.5e3", "null", "{}", "[]"] {
            let bound = heap_bytes_bound(&mut Deserializer::from_str(text)).unwrap();
            let before = held::live();
            let value: Value = from_str(text).unwrap();
            let parsed = held::live() - before;
            assert!(parsed <= bound as isize, "{parsed} bytes parsed from {} wire bytes, bound {bound}", text.len());
            drop(value);
        }
        // The bound follows the parsed form, not the wire length.
        assert!(heap_bytes_bound(&mut Deserializer::from_str(&zeros)).unwrap() > 16 * zeros.len());
        // serde_json parses a string led by its raw-value key as JSON again.
        let raw = format!(r#"{{"$serde_json::private::RawValue":"[{}0]"}}"#, "0,".repeat(9_999));
        assert!(heap_bytes_bound(&mut Deserializer::from_str(&raw)).is_err());
        // A private-number key followed by anything but a token string fails
        // to parse, however deeply it nests; bounding it fails the same way.
        let nested = format!("{}0{}", r#"{"$serde_json::private::Number":["#.repeat(60), "]}".repeat(60));
        assert!(from_str::<Value>(&nested).is_err());
        assert!(heap_bytes_bound(&mut Deserializer::from_str(&nested)).is_err());
    }

    #[test]
    fn every_writer_preserves_unicode_keys_and_values_as_ascii() {
        let raw = r#"{"😀":"漢字 العربية café 😀","a":"before\\\"\n\u0000 after"}"#;
        let expected = r#"{"a":"before\\\"\n\u0000 after","\ud83d\ude00":"\u6f22\u5b57 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 caf\u00e9 \ud83d\ude00"}"#;
        let value: Value = from_str(raw).unwrap();
        assert_eq!(from_str::<Value>(expected).unwrap(), value);

        let mut compact = Vec::new();
        let mut pretty = Vec::new();
        to_writer(&mut compact, &value).unwrap();
        to_writer_pretty(&mut pretty, &value).unwrap();
        for bytes in [
            compact,
            to_vec(&value).unwrap(),
            value_to_vec(&value).unwrap(),
            to_string(&value).unwrap().into_bytes(),
        ] {
            assert_eq!(bytes, expected.as_bytes());
        }
        for bytes in [
            pretty,
            to_vec_pretty(&value).unwrap(),
            value_to_vec_pretty(&value).unwrap(),
            to_string_pretty(&value).unwrap().into_bytes(),
        ] {
            assert!(bytes.is_ascii());
            assert_eq!(from_slice::<Value>(&bytes).unwrap(), value);
        }
    }

    #[test]
    fn borrowed_value_output_preserves_sorted_bytes_and_numeric_tokens() {
        let source = r#"{"z":[{"é":true,"a":null,"\n":"\\\""},-0.0,1.2300,123456789012345678901234567890,1e-1000],"a":{"z":0,"a":1}}"#;
        let mut value: Value = from_str(source).unwrap();
        for _ in 0..160 {
            assert_eq!(value_to_vec(&value).unwrap(), to_vec(&value).unwrap());
            assert_eq!(value_to_vec_pretty(&value).unwrap(), to_vec_pretty(&value).unwrap());
            let mut object = Map::new();
            object.insert("z".into(), value);
            object.insert("a".into(), Value::from(0));
            value = Value::Object(object);
        }
    }

    #[test]
    fn output_depth_is_independent_of_input_limit() {
        let mut value = Value::Null;
        let mut expected = "null".to_owned();
        for _ in 0..160 {
            let mut object = Map::new();
            object.insert("z".into(), value);
            object.insert("a".into(), Value::from(0));
            value = Value::Object(object);
            expected = format!(r#"{{"a":0,"z":{expected}}}"#);
        }
        // User input keeps its existing admission limit.
        assert!(
            from_str::<Value>(&expected)
                .unwrap_err()
                .to_string()
                .contains("recursion limit exceeded")
        );
        assert_eq!(to_string(&value).unwrap(), expected);
        assert_eq!(to_vec(&value).unwrap(), expected.as_bytes());
        let mut bytes = Vec::new();
        to_writer(&mut bytes, &value).unwrap();
        assert_eq!(bytes, expected.as_bytes());

        let mut sorted_value = value.clone();
        sorted_value.sort_all_objects();
        let pretty = serde_json::to_string_pretty(&sorted_value).unwrap();
        assert_eq!(to_string_pretty(&value).unwrap(), pretty);
        assert_eq!(to_vec_pretty(&value).unwrap(), pretty.as_bytes());
        bytes.clear();
        to_writer_pretty(&mut bytes, &value).unwrap();
        assert_eq!(bytes, pretty.as_bytes());
    }

    #[test]
    fn nested_keys_are_sorted_and_arrays_keep_their_order() {
        let a: Value = from_str(r#"{"z":[{"b":1,"a":2},3],"a":{"z":0,"a":1}}"#).unwrap();
        let b: Value = from_str(r#"{"a":{"a":1,"z":0},"z":[{"a":2,"b":1},3]}"#).unwrap();
        let expected = r#"{"a":{"a":1,"z":0},"z":[{"a":2,"b":1},3]}"#;
        assert_eq!(to_string(&a).unwrap(), expected);
        assert_eq!(to_vec(&a).unwrap(), to_vec(&b).unwrap());
        assert_eq!(to_vec_pretty(&a).unwrap(), to_vec_pretty(&b).unwrap());
        let mut bytes = Vec::new();
        to_writer(&mut bytes, &a).unwrap();
        assert_eq!(bytes, expected.as_bytes());
        bytes.clear();
        to_writer_pretty(&mut bytes, &a).unwrap();
        assert_eq!(bytes, to_string_pretty(&b).unwrap().as_bytes());
    }

    #[test]
    fn numeric_tokens_keep_typed_float_and_exact_decimal_spelling() {
        for value in [0.1f32, -0.0, f32::MIN_POSITIVE, f32::MAX, f32::NAN] {
            assert_eq!(to_vec(&value).unwrap(), serde_json::to_vec(&value).unwrap());
        }
        for value in [0.1f64, -0.0, f64::MIN_POSITIVE, f64::MAX] {
            assert_eq!(to_vec(&value).unwrap(), serde_json::to_vec(&value).unwrap());
        }
        for text in [
            "9007199254740993",
            "29.970000000000001",
            "1e-1000",
            "1.2300",
        ] {
            let value: Value = from_str(text).unwrap();
            assert_eq!(to_string(&value).unwrap(), text);
        }
        // This decimal differs by one ULP with serde_json's fast parser.
        let value: f64 = from_str("0.84551240822557006").unwrap();
        assert_eq!(
            value.to_bits(),
            "0.84551240822557006".parse::<f64>().unwrap().to_bits()
        );
    }
}

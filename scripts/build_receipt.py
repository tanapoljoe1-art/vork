"""Read, write, and verify the build receipt beside a renderer executable."""
import hashlib
import json
from pathlib import Path
import re

PORTABLE_HEX = re.compile(r"[0-9a-f]{64}")
PORTABLE_CATALOGUE_RE = re.compile(r"vork-portable-catalogue-v1/[0-9a-f]{64}/")
NATIVE_PROTOCOL_RE = re.compile(r"v[1-9][0-9]*")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_cargo_metadata(messages, legacy_reader=None):
    """Extract (native_footage_reader, portable_catalogue, native_catalogue_protocol) from Cargo JSONL."""
    records = []
    for line in messages:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (isinstance(record, dict)
                and record.get("reason") == "build-script-executed"
                and record.get("package_id", "").partition("#")[0].replace("\\", "/").endswith("/crates/vork-render")):
            env = dict(record.get("env", ()))
            reader = env.get("VORK_NATIVE_FOOTAGE_READER")
            if reader is None and legacy_reader and "vork_nvdecode" in record.get("cfgs", ()):
                reader = legacy_reader
            portable = env.get("VORK_PORTABLE_CATALOGUE")
            if portable is not None:
                if not isinstance(portable, str) or not PORTABLE_HEX.fullmatch(portable):
                    raise ValueError(f"invalid VORK_PORTABLE_CATALOGUE in build script env: {portable!r}")
                portable = f"vork-portable-catalogue-v1/{portable}/"
            protocol = env.get("VORK_NATIVE_CATALOGUE_PROTOCOL")
            if protocol is not None and (not isinstance(protocol, str) or not NATIVE_PROTOCOL_RE.fullmatch(protocol)):
                raise ValueError(f"invalid VORK_NATIVE_CATALOGUE_PROTOCOL in build script env: {protocol!r}")
            records.append((reader, portable, protocol))
    if len(records) != 1:
        raise ValueError("expected one vork-render build-script-executed message")
    return records[0]


def write_build_receipt(messages_path, binary, receipt_path=None, *, required_reader="", legacy_nvdec=False):
    """Write a binary-bound vork-build.json from Cargo JSONL messages."""
    binary = Path(binary)
    receipt_path = Path(receipt_path) if receipt_path is not None else binary.with_name("vork-build.json")
    with Path(messages_path).open(encoding="utf-8", errors="replace") as messages:
        reader, portable, protocol = extract_cargo_metadata(messages, required_reader if legacy_nvdec else None)
    if required_reader and reader != required_reader:
        raise ValueError(f"package requires {required_reader}, Cargo built {reader or 'portable footage'}")
    receipt = dict(binary_sha256=digest(binary), native_footage_reader=reader)
    if portable is not None:
        receipt["portable_catalogue"] = portable
    if protocol is not None:
        receipt["native_catalogue_protocol"] = protocol
    receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def read_build_receipt(binary, *, binary_sha256=None, required=False):
    """Return the binary-bound receipt, or None for an unstamped build."""
    binary = Path(binary)
    path = binary.with_name("vork-build.json")
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if required:
            raise
        return None
    if not isinstance(receipt, dict):
        raise ValueError(f"Build receipt at {path} must be a JSON object")
    if receipt.get("binary_sha256") != (binary_sha256 or digest(binary)):
        raise ValueError(f"Build receipt does not match the executable at {binary}")
    if "native_footage_reader" not in receipt:
        raise ValueError(f"Build receipt at {path} is missing native_footage_reader")
    reader = receipt["native_footage_reader"]
    if reader is not None and not isinstance(reader, str):
        raise ValueError(f"Build receipt at {path} must name a native footage reader or null")
    if "portable_catalogue" in receipt:
        catalogue = receipt["portable_catalogue"]
        if not isinstance(catalogue, str) or not PORTABLE_CATALOGUE_RE.fullmatch(catalogue):
            raise ValueError(f"Build receipt at {path} has invalid portable_catalogue")
    if "native_catalogue_protocol" in receipt:
        protocol = receipt["native_catalogue_protocol"]
        if not isinstance(protocol, str) or not NATIVE_PROTOCOL_RE.fullmatch(protocol):
            raise ValueError(f"Build receipt at {path} has invalid native_catalogue_protocol")
    return receipt

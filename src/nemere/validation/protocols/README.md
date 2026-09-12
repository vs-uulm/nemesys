# Adding Protocol Parsing Constants in Nemere

This guide explains how to add parsing constants and message type identifiers for a new network protocol in the `nemere` validation framework.

---

## 1. Overview & Architecture

The `nemere` framework validates network protocol dissections by comparing parsed packet specimens against ground truth extracted from Wireshark / `tshark` JSON output (`-T json -x`).

Protocol-specific parsing metadata is decoupled into modular definition files located in:
```text
src/nemere/validation/protocols/<protocol_name>.py
```

### Dynamic Protocol Discovery

When `ParsingConstants.getCompatibleConstants(tsharkVersion)` is called:
1. `ParsingConstants.protocols(compatibleTo)` scans the `src/nemere/validation/protocols/` package dynamically using `pkgutil.iter_modules`.
2. It imports all modules in the directory and searches for classes subclassing `ParsingConstants` whose `COMPATIBLE_TO` attribute matches the target `tshark` version.
3. It dynamically merges the protocol classes' attributes (such as `TYPELOOKUP`, `hooks`, `PSEUDOFIELDS`, `KNOWNNONCOVERED`, etc.) into the active `ParsingConstants` instance.

> [!NOTE]
> You do **not** need to manually register your new protocol file in `__init__.py` or `parsingConstants.py`. Simply creating `<protocol_name>.py` inside `src/nemere/validation/protocols/` makes it discoverable automatically.

---

## 2. Structure of a Protocol Module

Every protocol module in `src/nemere/validation/protocols/` typically contains:
1. **Message Type Identifiers class** (`MTID_<PROTOCOL>` subclassing `MessageTypeIdentifiers`): Identifies the message type/opcode for clustering and labeling.
2. **Base Protocol Constants class** (subclassing `ParsingConstants` with a base `COMPATIBLE_TO` version like `2.2.6`).
3. **Version-Specific Subclasses** (e.g., subclassing the base class with `COMPATIBLE_TO = Version('3.2.5')` or `Version('4.2.2')`) to account for changes in Wireshark's field naming and dissection hierarchy across versions.

### Minimal Template

```python
from typing import Dict
from packaging.version import Version
from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_MYPROTO(MessageTypeIdentifiers):
    """Message type discriminators and human-readable names for myproto."""
    FOR_PROTCOL = {
        'myproto': ['myproto.msg_type'],
    }
    NAMED_TYPES = {
        'myproto.msg_type': {
            '01': 'Request',
            '02': 'Response',
            '03': 'Notification',
        }
    }


class MYPROTO(ParsingConstants):
    """Base parsing constants for myproto (tshark >= 2.2.6)."""
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_MYPROTO

    # Semantic field types
    TYPELOOKUP: Dict[str, str] = {
        'myproto.msg_type': 'flags',
        'myproto.session_id': 'id',
        'myproto.length': 'int',
        'myproto.data': 'bytes',
    }


class MYPROTO422(MYPROTO):
    """Parsing constants for myproto compatible with tshark >= 4.2.2."""
    COMPATIBLE_TO = Version('4.2.2')

    # Add or override settings specific to modern tshark versions
    PSEUDOFIELDS = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = []
```

---

## 3. Configuration Reference

### A. Message Type Identification (`MessageTypeIdentifiers`)

- `FOR_PROTCOL`: Dictionary mapping the protocol name (e.g. `'myproto'`) to a list of discriminating field names or complex condition dictionaries.
  - **Simple field name**: `['myproto.msg_type']`
  - **Complex discriminator** (with filtering and bit masking):
    ```python
    FOR_PROTCOL = {
        'myproto': [
            {
                'field': 'myproto.flags',
                'filter': lambda v: True,
                'select': lambda raw_hex: int.from_bytes(bytes.fromhex(raw_hex), 'big') & 0x0F
            }
        ]
    }
    ```
- `NAMED_TYPES`: Mapping of field names to hex string value -> descriptive human-readable message name (e.g., `'0100': 'Standard query'`).

---

### B. Semantic Value Types (`TYPELOOKUP`)

Maps each tshark field name to an abstract data type for protocol reverse engineering and validation. Supported types:

| Type | Description / Use Case | Example Field |
| :--- | :--- | :--- |
| `'int'` | Numeric integers (lengths, counts, sequence numbers) | `dhcp.hw.len`, `dns.count.queries` |
| `'flags'` | Bitmasks, flags, opcodes, type indicators | `dns.flags`, `ip.flags` |
| `'enum'` | Enumerated categorical codes | `dns.qry.type`, `icmp.type` |
| `'id'` | Transaction identifiers, message IDs, cookies | `dns.id`, `dhcp.id` |
| `'chars'` | ASCII or UTF strings, names, text | `dns.qry.name`, `dhcp.option.hostname` |
| `'bytes'` | Arbitrary raw byte sequences, payloads | `dhcp.hw.mac_addr`, `data.data` |
| `'ipv4'` | 4-byte IPv4 addresses | `ip.src`, `dhcp.ip.your` |
| `'ipv6'` | 16-byte IPv6 addresses | `ipv6.src`, `dns.aaaa` |
| `'timestamp'`| Timestamps or epoch date values | `dns.rrsig.signature_expiration` |
| `'crypto'` | Cryptographic hashes, salts, signatures | `dns.nsec3.hash_value` |
| `'unknown'` | Unclassified or raw filler data | `unknown` |

---

### C. Dissection Structure & Warning Handling

Wireshark dissectors vary in how they output fields in JSON. Use the following lists to fine-tune parsing:

#### 1. Pseudofields & Incomplete Fields
- `PSEUDOFIELDS`: Field names generated by Wireshark without raw byte representation (e.g., generated timestamps, expert info, subtree summary lines). Suppresses `DissectionBroken` warnings (*"JSON broken: Encountered field with no raw value"*).
- `INCOMPLETEFIELDS`: Field names lacking raw data or containing incomplete subtree nodes. Suppresses `TsharkParser._warningFeedback` warnings.

#### 2. Protocol Stack Filtering
- `IGNORE_WHEN_FLATTENING`: Protocol layer names or field names that should be dropped completely during frame layer flattening (`Frame.flattenLayers()`).
- `IGNORE_IN_PROTOCOL_STACK`: Layer names to ignore when extracting the protocol stack in `Frame.protocols` (e.g., `'ethertype'`, `'data'`).

---

### D. Gap & Subfield Granularity Strategies

When a protocol layer's subfields do not completely cover all byte offsets of the layer, `nemere` provides three handling strategies:

```
                  Does the layer's subfields leave uncovered offsets?
                                      │
                                     YES
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
  [KNOWNNONCOVERED]      [FLATTEN_SUBFIELDS_WITH_GAPS]      [IGNORENONCOVERED]
  • Internal gaps/padding • Header-only subfields           • Hook-dispatched TLVs
  • Auto-inserts dummy    • Flattens header subfields       • Preserves subfield tree
    'unknown' fields      • No gap warnings emitted           for post-dissection hooks
  • Emits DissectionHealed• Payload handled by sibling      • Suppresses Inconclusive
```

1. **`KNOWNNONCOVERED`** (e.g. `['nbns', 'smb', 'smb2']`):
   - **When to use**: The layer has internal unparsed padding or reserved gaps between fields that should be represented as dummy fields (`unknown`) so the message coverage remains continuous without gaps.
   - **Behavior**: Calls `OffsetMap.healUncoveredFields()` to create dummy filler fields and emits a `DissectionHealed` warning.

2. **`FLATTEN_SUBFIELDS_WITH_GAPS`** (e.g. `['nbss']`):
   - **When to use**: Intermediate session or transport header layers where subfields only define the header bytes, and trailing payload offsets are handed over to a higher protocol layer (such as SMB).
   - **Behavior**: Flattens the header subfields cleanly without emitting gap warnings or creating unnecessary filler fields.

3. **`IGNORENONCOVERED`** (e.g. `['dhcp.option.type', 'smb.fid']`):
   - **When to use**: Complex fields or TLV option layers that require specialized post-dissection hook dispatching rather than leaf flattening.
   - **Behavior**: Preserves the layer with its `.subfields` hierarchy intact and suppresses `DissectionInconclusive` warnings.

---

### E. Custom Post-Dissection Hooks (`hooks`)

If a protocol field requires specialized extraction logic (e.g. unpacking TLV option fields into separate type, length, and value subfields), register a hook function in `hooks`:

```python
def _hookMyProtoOption(field: Field) -> List[Field]:
    """Unpack nested option fields into a flat sequence."""
    unpacked_fields = []
    # ...custom inspection and extraction...
    return unpacked_fields

class MYPROTO422(MYPROTO):
    COMPATIBLE_TO = Version('4.2.2')
    hooks = {
        'myproto.option': _hookMyProtoOption,
    }
```

---

## 4. Step-by-Step Tutorial: Adding a Protocol

Follow these steps to add support for a new protocol (e.g., NTP):

### Step 1: Create the Protocol File
Create `src/nemere/validation/protocols/ntp.py`:
```python
from typing import Dict
from packaging.version import Version
from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_NTP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'ntp': [
            {
                'field': 'ntp.flags',
                'filter': lambda v: True,
                'select': lambda w: int.from_bytes(bytes.fromhex(w), "big") & 0x07  # mode
            }
        ]
    }
    NAMED_TYPES = {
        'ntp.flags': {
            '1': 'Symmetric active',
            '2': 'Symmetric passive',
            '3': 'Client',
            '4': 'Server',
            '5': 'Broadcast',
        }
    }


class NTP(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_NTP

    TYPELOOKUP: Dict[str, str] = {
        'ntp.flags': 'flags',
        'ntp.flags.li': 'flags',
        'ntp.flags.vn': 'flags',
        'ntp.flags.mode': 'enum',
        'ntp.stratum': 'int',
        'ntp.ppoll': 'int',
        'ntp.precision': 'int',
        'ntp.rootdelay': 'int',
        'ntp.rootdispersion': 'int',
        'ntp.refid': 'id',
        'ntp.reftime': 'timestamp',
        'ntp.org': 'timestamp',
        'ntp.rec': 'timestamp',
        'ntp.xmt': 'timestamp',
    }


class NTP422(NTP):
    COMPATIBLE_TO = Version('4.2.2')
    PSEUDOFIELDS = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = []
```

### Step 2: Verify and Debug with `debug_parsing.py`
Run the debug script on a PCAP file containing the new protocol:

```bash
uv run scripts/debug_parsing.py --file data/my_trace.pcap
```

Observe the console output:
- **Missing Raw Values / Broken JSON**: Add the offending field name to `PSEUDOFIELDS`.
- **Dissection Inconclusive / Gaps**: Check whether the layer belongs in `KNOWNNONCOVERED`, `FLATTEN_SUBFIELDS_WITH_GAPS`, or `IGNORENONCOVERED`.
- **Field Granularity**: Ensure subfields are properly broken down and raw hex values match the packet length.

### Step 3: Run the Test Suite
Ensure no existing protocol parsers regressed:

```bash
uv run pytest
```

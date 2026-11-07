//! PII Radar: finds columns that likely hold personal data.
//!
//! It runs locally and only suggests: nothing here changes the metadata. Findings
//! report counts rather than sample values, so a report can be shared without
//! repeating the sensitive data it found.
//!
//! Checks use a column's contents where possible, including checksums for card
//! numbers, IBANs and VINs. Some kinds, such as names, can't be recognized from
//! contents, so those rely on the column name and report lower confidence.

use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::metadata::{Sdtype, TableMeta};
use crate::table::Table;

/// A likely-sensitive column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PiiFinding {
    pub column: String,
    /// The sdtype the column should probably have, such as `email`.
    pub suggested_sdtype: String,
    /// From 0 to 1.
    pub confidence: f64,
    /// Values that passed the content check. Zero for name-only findings.
    pub matched: usize,
    /// Non-missing values checked.
    pub scanned: usize,
    /// True if the column's name supports the finding.
    pub name_hint: bool,
    /// A plain-language explanation, without any data values.
    pub evidence: String,
}

/// Limits for a scan.
#[derive(Debug, Clone)]
pub struct ScanOptions {
    /// At most this many non-missing values are checked per column, evenly spaced.
    pub max_values: usize,
    /// Share of checked values that must pass a content check.
    pub min_match_ratio: f64,
    /// Findings below this confidence aren't reported.
    pub min_confidence: f64,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            max_values: 5000,
            min_match_ratio: 0.8,
            min_confidence: 0.5,
        }
    }
}

/// How strong a content check is on its own.
#[derive(Clone, Copy, PartialEq)]
enum Strength {
    /// A checksum or strict structure: rarely matches by accident.
    Strong,
    /// A distinctive pattern.
    Pattern,
    /// Matches many ordinary values, so a supporting column name is required.
    NeedsName,
}

struct Detector {
    sdtype: &'static str,
    label: &'static str,
    strength: Strength,
    check: fn(&str) -> bool,
    /// Lowercase words that, as a whole word in the column name, support this kind.
    name_words: &'static [&'static str],
}

fn pattern(cell: &'static OnceLock<Regex>, source: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(source).expect("patterns in this file are valid"))
}

fn is_email(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    pattern(
        &RE,
        r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$",
    )
    .is_match(text)
}

/// The Luhn checksum used by payment cards.
fn luhn_valid(digits: &[u32]) -> bool {
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(position, &digit)| {
            if position % 2 == 1 {
                let doubled = digit * 2;
                if doubled > 9 { doubled - 9 } else { doubled }
            } else {
                digit
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

fn is_card_number(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| !matches!(c, ' ' | '-')).collect();
    if !(13..=19).contains(&compact.len()) || !compact.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    // Major network prefixes: 2 and 5 Mastercard, 3 Amex and Diners, 4 Visa, 6 Discover.
    if !matches!(compact.as_bytes()[0], b'2'..=b'6') {
        return false;
    }
    let digits: Vec<u32> = compact.chars().filter_map(|c| c.to_digit(10)).collect();
    luhn_valid(&digits)
}

/// The ISO 13616 mod-97 check.
fn is_iban(text: &str) -> bool {
    let compact: String = text
        .chars()
        .filter(|c| *c != ' ')
        .collect::<String>()
        .to_ascii_uppercase();
    let bytes = compact.as_bytes();
    if !(15..=34).contains(&bytes.len())
        || !bytes[..2].iter().all(u8::is_ascii_uppercase)
        || !bytes[2..4].iter().all(u8::is_ascii_digit)
        || !bytes.iter().all(u8::is_ascii_alphanumeric)
    {
        return false;
    }
    let mut remainder = 0u32;
    for &byte in bytes[4..].iter().chain(&bytes[..4]) {
        let value = if byte.is_ascii_digit() {
            u32::from(byte - b'0')
        } else {
            u32::from(byte - b'A') + 10
        };
        remainder = if value >= 10 {
            (remainder * 100 + value) % 97
        } else {
            (remainder * 10 + value) % 97
        };
    }
    remainder == 1
}

/// The ISO 3779 structure with the North American check digit.
fn is_vin(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 17 {
        return false;
    }
    const WEIGHTS: [u32; 17] = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2];
    let mut sum = 0;
    for (byte, weight) in bytes.iter().zip(WEIGHTS) {
        let value = match byte {
            b'0'..=b'9' => u32::from(byte - b'0'),
            b'A'..=b'H' => u32::from(byte - b'A') + 1,
            b'J'..=b'N' => u32::from(byte - b'J') + 1,
            b'P' => 7,
            b'R' => 9,
            b'S'..=b'Z' => u32::from(byte - b'S') + 2,
            _ => return false,
        };
        sum += value * weight;
    }
    let expected = match sum % 11 {
        10 => b'X',
        digit => b'0' + digit as u8,
    };
    bytes[8] == expected
}

fn is_ssn(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    if !pattern(&RE, r"^\d{3}-\d{2}-\d{4}$").is_match(text) {
        return false;
    }
    let area = &text[..3];
    area != "000"
        && area != "666"
        && !area.starts_with('9')
        && &text[4..6] != "00"
        && &text[7..] != "0000"
}

fn is_phone(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let digits = text.chars().filter(char::is_ascii_digit).count();
    (10..=15).contains(&digits)
        // Requires a plus sign or formatting, since a bare run of digits could be anything.
        && (text.starts_with('+') || text.contains(['-', ' ', '(', '.']))
        && pattern(&RE, r"^\+?[0-9][0-9 ().-]{7,}[0-9]$|^\+?\([0-9]{2,4}\)[0-9 ().-]{6,}[0-9]$").is_match(text)
}

fn is_ipv4(text: &str) -> bool {
    text.contains('.') && text.parse::<Ipv4Addr>().is_ok()
}

fn is_ipv6(text: &str) -> bool {
    text.contains(':') && text.parse::<Ipv6Addr>().is_ok()
}

fn is_mac(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    pattern(&RE, r"^([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}$").is_match(text)
}

fn is_user_agent(text: &str) -> bool {
    text.starts_with("Mozilla/") && text.contains('(')
}

fn is_street_address(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    pattern(
        &RE,
        r"(?i)^\d{1,6}\s+([\w.'-]+\s+){1,5}(st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive|ct|court|way|pl|place|ter|terrace)\b",
    )
    .is_match(text)
}

fn is_swift(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    pattern(&RE, r"^[A-Z]{6}[A-Z0-9]{2}([A-Z0-9]{3})?$").is_match(text)
}

fn is_postcode(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    pattern(
        &RE,
        r"^(\d{5}(-\d{4})?|[A-Za-z]\d[A-Za-z] ?\d[A-Za-z]\d|[A-Za-z]{1,2}\d[A-Za-z\d]? ?\d[A-Za-z]{2}|\d{4})$",
    )
    .is_match(text)
}

fn is_latitude(text: &str) -> bool {
    text.trim()
        .parse::<f64>()
        .is_ok_and(|v| (-90.0..=90.0).contains(&v))
}

fn is_longitude(text: &str) -> bool {
    text.trim()
        .parse::<f64>()
        .is_ok_and(|v| (-180.0..=180.0).contains(&v))
}

/// Content detectors, most distinctive first. The first to qualify wins.
const DETECTORS: &[Detector] = &[
    Detector {
        sdtype: "email",
        label: "email addresses",
        strength: Strength::Pattern,
        check: is_email,
        name_words: &["email", "mail"],
    },
    Detector {
        sdtype: "iban",
        label: "IBANs with valid checksums",
        strength: Strength::Strong,
        check: is_iban,
        name_words: &["iban"],
    },
    Detector {
        sdtype: "vin",
        label: "VINs with valid check digits",
        strength: Strength::Strong,
        check: is_vin,
        name_words: &["vin"],
    },
    Detector {
        sdtype: "credit_card_number",
        label: "card numbers passing the Luhn check",
        strength: Strength::Strong,
        check: is_card_number,
        name_words: &["card", "cc", "pan"],
    },
    Detector {
        sdtype: "ssn",
        label: "US Social Security number patterns",
        strength: Strength::Pattern,
        check: is_ssn,
        name_words: &["ssn", "social"],
    },
    Detector {
        sdtype: "ipv4_address",
        label: "IPv4 addresses",
        strength: Strength::Strong,
        check: is_ipv4,
        name_words: &["ip", "ipv4", "ip_address"],
    },
    Detector {
        sdtype: "ipv6_address",
        label: "IPv6 addresses",
        strength: Strength::Strong,
        check: is_ipv6,
        name_words: &["ip", "ipv6", "ip_address"],
    },
    Detector {
        sdtype: "mac_address",
        label: "MAC addresses",
        strength: Strength::Strong,
        check: is_mac,
        name_words: &["mac"],
    },
    Detector {
        sdtype: "user_agent_string",
        label: "browser user agents",
        strength: Strength::Pattern,
        check: is_user_agent,
        name_words: &["agent", "ua"],
    },
    Detector {
        sdtype: "phone_number",
        label: "phone numbers",
        strength: Strength::Pattern,
        check: is_phone,
        name_words: &["phone", "mobile", "tel", "telephone", "cell", "fax"],
    },
    Detector {
        sdtype: "street_address",
        label: "street addresses",
        strength: Strength::Pattern,
        check: is_street_address,
        name_words: &["address", "street", "addr"],
    },
    Detector {
        sdtype: "swift11",
        label: "SWIFT codes",
        strength: Strength::NeedsName,
        check: is_swift,
        name_words: &["swift", "bic"],
    },
    Detector {
        sdtype: "postcode",
        label: "postal codes",
        strength: Strength::NeedsName,
        check: is_postcode,
        name_words: &["zip", "postcode", "postal", "zipcode"],
    },
    Detector {
        sdtype: "latitude",
        label: "latitudes",
        strength: Strength::NeedsName,
        check: is_latitude,
        name_words: &["lat", "latitude"],
    },
    Detector {
        sdtype: "longitude",
        label: "longitudes",
        strength: Strength::NeedsName,
        check: is_longitude,
        name_words: &["lon", "lng", "long", "longitude"],
    },
];

/// Kinds that can't be recognized from contents, only from the column's name.
const NAME_ONLY: &[(&str, &[&[&str]])] = &[
    (
        "first_name",
        &[
            &["first", "name"],
            &["given", "name"],
            &["firstname"],
            &["fname"],
        ],
    ),
    (
        "last_name",
        &[
            &["last", "name"],
            &["family", "name"],
            &["surname"],
            &["lastname"],
            &["lname"],
        ],
    ),
    // A column named just "name" could be a product, so it needs a person word too.
    (
        "name",
        &[
            &["full", "name"],
            &["customer", "name"],
            &["user", "name"],
            &["person", "name"],
            &["patient", "name"],
            &["employee", "name"],
            &["fullname"],
        ],
    ),
    ("city", &[&["city"], &["town"]]),
    (
        "administrative_unit",
        &[&["state"], &["province"], &["region"], &["county"]],
    ),
    ("country_code", &[&["country", "code"]]),
    (
        "license_plate",
        &[
            &["license", "plate"],
            &["licence", "plate"],
            &["number", "plate"],
        ],
    ),
    ("ssn", &[&["ssn"], &["social", "security"]]),
    ("email", &[&["email"], &["e", "mail"]]),
    ("phone_number", &[&["phone"], &["mobile"], &["telephone"]]),
];

/// Splits a column name into lowercase words, across `_`, `-`, spaces and camelCase.
fn name_words(name: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut previous_lower = false;
    for ch in name.chars() {
        if !ch.is_alphanumeric() {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
            previous_lower = false;
            continue;
        }
        if ch.is_uppercase() && previous_lower {
            words.push(std::mem::take(&mut current));
        }
        previous_lower = ch.is_lowercase();
        current.extend(ch.to_lowercase());
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// True if `phrase` appears as consecutive whole words in `words`.
fn has_phrase(words: &[String], phrase: &[&str]) -> bool {
    words.windows(phrase.len()).any(|window| {
        window
            .iter()
            .zip(phrase)
            .all(|(word, wanted)| word == wanted)
    })
}

/// Evenly spaced non-missing values, so results don't depend on row order at the top.
fn sample_values(labels: &[Option<String>], max_values: usize) -> Vec<&str> {
    let present: Vec<&str> = labels.iter().flatten().map(String::as_str).collect();
    if present.len() <= max_values {
        return present;
    }
    (0..max_values)
        .map(|i| present[i * present.len() / max_values])
        .collect()
}

/// Scans every column of a table.
pub fn scan_table(table: &Table, options: &ScanOptions) -> Vec<PiiFinding> {
    table
        .columns()
        .iter()
        .filter_map(|column| {
            let labels = column.data.as_labels();
            let values = sample_values(&labels, options.max_values);
            scan_values(&column.name, &values, options)
        })
        .collect()
}

/// Scans a table's columns that aren't already marked sensitive or numeric-safe.
/// Use this to review metadata: a column already typed as PII needs no suggestion.
pub fn scan_against_metadata(
    table: &Table,
    meta: &TableMeta,
    options: &ScanOptions,
) -> Vec<PiiFinding> {
    scan_table(table, options)
        .into_iter()
        .filter(|finding| {
            meta.columns
                .get(&finding.column)
                .is_none_or(|column| !matches!(column.sdtype, Sdtype::Semantic(_)))
        })
        .collect()
}

fn scan_values(column: &str, values: &[&str], options: &ScanOptions) -> Option<PiiFinding> {
    let words = name_words(column);
    let content = content_finding(column, values, &words, options);
    let finding = content.or_else(|| name_finding(column, values, &words));
    finding.filter(|f| f.confidence >= options.min_confidence)
}

fn content_finding(
    column: &str,
    values: &[&str],
    words: &[String],
    options: &ScanOptions,
) -> Option<PiiFinding> {
    if values.is_empty() {
        return None;
    }
    for detector in DETECTORS {
        let name_hint = detector
            .name_words
            .iter()
            .any(|word| words.iter().any(|w| w == word));
        if detector.strength == Strength::NeedsName && !name_hint {
            continue;
        }
        let matched = values
            .iter()
            .filter(|value| (detector.check)(value))
            .count();
        let ratio = matched as f64 / values.len() as f64;
        if ratio < options.min_match_ratio {
            continue;
        }
        // A handful of matches is weak evidence unless the name agrees.
        if matched < 3 && !name_hint {
            continue;
        }
        let base = match detector.strength {
            Strength::Strong => 0.95,
            Strength::Pattern => 0.85,
            Strength::NeedsName => 0.7,
        };
        let confidence = (base * ratio + if name_hint { 0.1 } else { 0.0 }).min(1.0);
        return Some(PiiFinding {
            column: column.to_string(),
            suggested_sdtype: detector.sdtype.to_string(),
            confidence,
            matched,
            scanned: values.len(),
            name_hint,
            evidence: format!(
                "{matched} of {} values look like {}{}",
                values.len(),
                detector.label,
                if name_hint {
                    ", and the column name agrees"
                } else {
                    ""
                }
            ),
        });
    }
    None
}

fn name_finding(column: &str, values: &[&str], words: &[String]) -> Option<PiiFinding> {
    // Numbers aren't names or places, so a numeric "state" code is left alone.
    let mostly_numeric = !values.is_empty()
        && values.iter().filter(|v| v.parse::<f64>().is_ok()).count() * 2 > values.len();
    if mostly_numeric {
        return None;
    }
    NAME_ONLY.iter().find_map(|(sdtype, phrases)| {
        phrases
            .iter()
            .any(|phrase| has_phrase(words, phrase))
            .then(|| PiiFinding {
                column: column.to_string(),
                suggested_sdtype: (*sdtype).to_string(),
                confidence: 0.6,
                matched: 0,
                scanned: values.len(),
                name_hint: true,
                evidence: format!(
                    "the column name suggests {}; review it, because this kind can't be confirmed from the values",
                    sdtype.replace('_', " ")
                ),
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::Column;

    fn scan(name: &str, values: &[String]) -> Option<PiiFinding> {
        let refs: Vec<&str> = values.iter().map(String::as_str).collect();
        scan_values(name, &refs, &ScanOptions::default())
    }

    fn repeat(values: &[&str]) -> Vec<String> {
        values
            .iter()
            .cycle()
            .take(40)
            .map(|v| (*v).to_string())
            .collect()
    }

    /// Appends a Luhn check digit to make a valid card number.
    fn with_luhn(prefix: &str) -> String {
        for check in 0..10 {
            let candidate = format!("{prefix}{check}");
            let digits: Vec<u32> = candidate.chars().filter_map(|c| c.to_digit(10)).collect();
            if luhn_valid(&digits) {
                return candidate;
            }
        }
        unreachable!("one check digit always works")
    }

    #[test]
    fn checksums_match_published_examples() {
        assert!(is_iban("GB82 WEST 1234 5698 7654 32"));
        assert!(is_iban("DE89370400440532013000"));
        assert!(!is_iban("GB82 WEST 1234 5698 7654 33"));
        assert!(is_vin("1M8GDM9AXKP042788"));
        assert!(!is_vin("1M8GDM9A0KP042788"));
        assert!(!is_vin("1M8GDM9AXKP04278"));
        assert!(is_card_number("4111 1111 1111 1111"));
        assert!(is_card_number("5500-0000-0000-0004"));
        assert!(!is_card_number("4111 1111 1111 1112"));
        assert!(!is_card_number("9111111111111111"));
    }

    #[test]
    fn ssn_rules_exclude_invalid_ranges() {
        assert!(is_ssn("123-45-6789"));
        assert!(!is_ssn("000-45-6789"));
        assert!(!is_ssn("666-45-6789"));
        assert!(!is_ssn("912-45-6789"));
        assert!(!is_ssn("123-00-6789"));
        assert!(!is_ssn("123-45-0000"));
    }

    #[test]
    fn phone_rules_need_formatting_or_a_plus() {
        assert!(is_phone("+1 415 555 2671"));
        assert!(is_phone("(415) 555-2671"));
        assert!(is_phone("415-555-2671"));
        assert!(!is_phone("4155552671"));
        assert!(!is_phone("12-34"));
    }

    #[test]
    fn name_words_splits_common_conventions() {
        assert_eq!(name_words("customerEmail"), vec!["customer", "email"]);
        assert_eq!(name_words("first_name"), vec!["first", "name"]);
        assert_eq!(name_words("Phone Number"), vec!["phone", "number"]);
        assert_eq!(name_words("IP"), vec!["ip"]);
    }

    /// The labeled fixture set for this milestone's gate: columns that are PII,
    /// paired with their expected type, and decoys that must not be flagged.
    fn labeled_fixtures() -> Vec<(&'static str, Vec<String>, Option<&'static str>)> {
        let cards: Vec<String> = (0..40)
            .map(|i| with_luhn(&format!("4{:014}", 12345678900i64 + i * 7919)))
            .collect();
        // The same numbers with broken check digits: about 1 in 10 pass by chance.
        let not_cards: Vec<String> = (0..40)
            .map(|i| format!("4{:015}", 123456789001i64 + i * 7919))
            .collect();
        let ibans = repeat(&[
            "GB82WEST12345698765432",
            "DE89370400440532013000",
            "FR1420041010050500013M02606",
        ]);
        vec![
            // Content-detected PII.
            (
                "contact",
                repeat(&["ann@example.com", "bob.lee@mail.example.org"]),
                Some("email"),
            ),
            (
                "customer_email",
                repeat(&["ann@example.com", "x@y.io"]),
                Some("email"),
            ),
            ("payment", cards, Some("credit_card_number")),
            ("account", ibans, Some("iban")),
            (
                "car",
                repeat(&["1M8GDM9AXKP042788", "1HGBH41JXMN109186"]),
                Some("vin"),
            ),
            ("gov", repeat(&["123-45-6789", "234-56-7890"]), Some("ssn")),
            (
                "addr",
                repeat(&["10.0.0.1", "192.168.1.200"]),
                Some("ipv4_address"),
            ),
            (
                "addr6",
                repeat(&["2001:db8::1", "fe80::1ff:fe23:4567:890a"]),
                Some("ipv6_address"),
            ),
            (
                "device",
                repeat(&["00:1B:44:11:3A:B7", "AA-BB-CC-DD-EE-FF"]),
                Some("mac_address"),
            ),
            (
                "ua",
                repeat(&["Mozilla/5.0 (X11; Linux x86_64)", "Mozilla/5.0 (Macintosh)"]),
                Some("user_agent_string"),
            ),
            (
                "contact_no",
                repeat(&["+1 415 555 2671", "(212) 555-0187"]),
                Some("phone_number"),
            ),
            (
                "where",
                repeat(&[
                    "221 Baker Street",
                    "10 Downing St",
                    "1600 Pennsylvania Avenue",
                ]),
                Some("street_address"),
            ),
            // Needs a supporting name.
            (
                "zip_code",
                repeat(&["94107", "10001-1234"]),
                Some("postcode"),
            ),
            ("latitude", repeat(&["37.77", "-12.5"]), Some("latitude")),
            ("lng", repeat(&["-122.41", "151.2"]), Some("longitude")),
            ("bic", repeat(&["DEUTDEFF", "BNPAFRPPXXX"]), Some("swift11")),
            // Name-only kinds.
            ("first_name", repeat(&["Ann", "Bob"]), Some("first_name")),
            ("lastName", repeat(&["Lee", "Khan"]), Some("last_name")),
            ("city", repeat(&["Paris", "Lima"]), Some("city")),
            (
                "customer_name",
                repeat(&["Ann Lee", "Bob Khan"]),
                Some("name"),
            ),
            // Decoys: must produce no finding.
            ("order_number", repeat(&["ORD-1001", "ORD-1002"]), None),
            ("amount", repeat(&["19.99", "250.00"]), None),
            (
                "account_number",
                repeat(&["4155552671", "2125550187"]),
                None,
            ),
            ("reference", not_cards, None),
            ("sku", repeat(&["AB-1234-XY", "CD-5678-ZW"]), None),
            ("version", repeat(&["1.2.3", "10.4.1"]), None),
            ("product_name", repeat(&["Widget", "Gadget"]), None),
            ("name", repeat(&["Widget", "Gadget"]), None),
            ("status", repeat(&["active", "pending"]), None),
            (
                "notes",
                repeat(&["call back on Monday", "paid in full"]),
                None,
            ),
            ("day", repeat(&["2021-01-01", "2022-06-15"]), None),
            ("score", repeat(&["37.77", "-12.5"]), None),
            ("postal_zone", repeat(&["north", "south"]), None),
            ("bicycle", repeat(&["DEUTDEFF", "BNPAFRPP"]), None),
            ("macro", repeat(&["AA", "BB"]), None),
            ("state", repeat(&["1", "2"]), None),
        ]
    }

    #[test]
    fn milestone_gate_precision_and_recall_on_labeled_fixtures() {
        let mut true_positive = 0;
        let mut false_positive = Vec::new();
        let mut false_negative = Vec::new();
        for (name, values, expected) in labeled_fixtures() {
            let finding = scan(name, &values);
            match (
                finding.as_ref().map(|f| f.suggested_sdtype.as_str()),
                expected,
            ) {
                (Some(got), Some(want)) if got == want => true_positive += 1,
                (Some(got), _) => {
                    false_positive.push(format!("{name}: {got}, wanted {expected:?}"))
                }
                (None, Some(_)) => false_negative.push(name),
                (None, None) => {}
            }
        }
        let positives = true_positive + false_negative.len();
        let flagged = true_positive + false_positive.len();
        let precision = true_positive as f64 / flagged as f64;
        let recall = true_positive as f64 / positives as f64;
        assert!(
            precision >= 0.95,
            "precision {precision}: {false_positive:?}"
        );
        assert!(recall >= 0.95, "recall {recall}: missed {false_negative:?}");
    }

    #[test]
    fn checksum_findings_are_more_confident_than_name_only() {
        let iban = scan("account", &repeat(&["GB82WEST12345698765432"])).unwrap();
        let name = scan("first_name", &repeat(&["Ann"])).unwrap();
        assert!(iban.confidence > name.confidence);
        assert_eq!(name.matched, 0);
    }

    #[test]
    fn a_name_hint_raises_confidence() {
        let values = repeat(&["ann@example.com"]);
        let hinted = scan("email", &values).unwrap();
        let plain = scan("contact", &values).unwrap();
        assert!(hinted.name_hint);
        assert!(!plain.name_hint);
        assert!(hinted.confidence > plain.confidence);
    }

    #[test]
    fn evidence_never_contains_data_values() {
        let finding = scan("contact", &repeat(&["ann@example.com"])).unwrap();
        assert!(!finding.evidence.contains("ann"));
        assert!(!finding.evidence.contains('@'));
    }

    #[test]
    fn a_few_stray_matches_are_not_enough() {
        // Under the match ratio: 25% of values are emails.
        let mut values = repeat(&["ann@example.com"]);
        values.truncate(10);
        values.extend(repeat(&["none", "unknown", "n/a"]).into_iter().take(30));
        assert!(scan("notes", &values).is_none());
        // Too few matches without a supporting name.
        assert!(scan("notes", &["a@b.io".to_string(), "c@d.io".to_string()]).is_none());
        // The same values with a supporting name qualify.
        assert!(scan("email", &["a@b.io".to_string(), "c@d.io".to_string()]).is_some());
    }

    #[test]
    fn scan_table_handles_missing_values_and_typed_columns() {
        let table = Table::new(vec![
            Column::string(
                "contact",
                vec![
                    Some("a@b.io".into()),
                    None,
                    Some("c@d.io".into()),
                    Some("e@f.io".into()),
                ],
            ),
            Column::num("amount", vec![Some(1.0), None, Some(2.0), Some(3.0)]),
            Column::string("empty", vec![None, None, None, None]),
        ])
        .unwrap();
        let findings = scan_table(&table, &ScanOptions::default());
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].column, "contact");
        assert_eq!(findings[0].scanned, 3);
    }

    #[test]
    fn sampling_caps_work_and_stays_deterministic() {
        let labels: Vec<Option<String>> = (0..1000).map(|i| Some(i.to_string())).collect();
        let sample = sample_values(&labels, 10);
        assert_eq!(sample.len(), 10);
        assert_eq!(sample[0], "0");
        assert_eq!(sample[1], "100");
        assert_eq!(sample, sample_values(&labels, 10));
    }

    #[test]
    fn review_mode_skips_columns_already_marked_semantic() {
        use crate::metadata::ColumnMeta;
        let table = Table::new(vec![
            Column::string("a", vec![Some("x@y.io".into()); 5]),
            Column::string("b", vec![Some("x@y.io".into()); 5]),
        ])
        .unwrap();
        let meta = TableMeta {
            columns: [
                ("a".to_string(), ColumnMeta::semantic("email")),
                ("b".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        let findings = scan_against_metadata(&table, &meta, &ScanOptions::default());
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].column, "b");
    }
}

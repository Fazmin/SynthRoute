//! Fake values for sensitive columns.
//!
//! Names and addresses come from the `fake` crate, which has locale data. Values
//! with a defined structure, such as card numbers and IBANs, are built here so
//! their checksums are valid. An unsupported kind or locale is a clear error
//! rather than bad data.

use std::collections::BTreeSet;
use std::convert::Infallible;

use fake::Fake;
use fake::faker;
use fake::locales::{
    AR_SA, CY_GB, DE_DE, EN, FA_IR, FR_FR, IT_IT, JA_JP, NL_NL, PT_BR, PT_PT, TR_TR, ZH_CN, ZH_TW,
};
use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError, SynthRng};

/// Lets `fake` draw from our generator, so its output is seeded like everything else.
struct FakeRng<'a>(&'a mut SynthRng);

impl rand_core::TryRng for FakeRng<'_> {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> std::result::Result<u32, Infallible> {
        Ok((self.0.next_u64() >> 32) as u32)
    }

    fn try_next_u64(&mut self) -> std::result::Result<u64, Infallible> {
        Ok(self.0.next_u64())
    }

    fn try_fill_bytes(&mut self, destination: &mut [u8]) -> std::result::Result<(), Infallible> {
        for chunk in destination.chunks_mut(8) {
            let bytes = self.0.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        Ok(())
    }
}

/// A locale with data in the `fake` crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Locale {
    En,
    FrFr,
    ZhTw,
    ZhCn,
    ArSa,
    JaJp,
    PtBr,
    PtPt,
    DeDe,
    ItIt,
    CyGb,
    NlNl,
    TrTr,
    FaIr,
}

impl Locale {
    /// Reads a `language_COUNTRY` code. Regions of a supported language use its data,
    /// so `fr_CA` gets French and `en_GB` gets English.
    pub fn parse(code: &str) -> Result<Locale> {
        let normalized = code.replace('-', "_");
        let (language, region) = normalized
            .split_once('_')
            .unwrap_or((normalized.as_str(), ""));
        let language = language.to_ascii_lowercase();
        let region = region.to_ascii_uppercase();
        Ok(match (language.as_str(), region.as_str()) {
            ("en", _) => Locale::En,
            ("fr", _) => Locale::FrFr,
            ("zh", "TW" | "HK") => Locale::ZhTw,
            ("zh", _) => Locale::ZhCn,
            ("ar", _) => Locale::ArSa,
            ("ja", _) => Locale::JaJp,
            ("pt", "PT") => Locale::PtPt,
            ("pt", _) => Locale::PtBr,
            ("de", _) => Locale::DeDe,
            ("it", _) => Locale::ItIt,
            ("cy", _) => Locale::CyGb,
            ("nl", _) => Locale::NlNl,
            ("tr", _) => Locale::TrTr,
            ("fa", _) => Locale::FaIr,
            _ => {
                return Err(SynthError::Config(format!(
                    "locale '{code}' isn't supported. Supported languages: ar, cy, de, en, fa, fr, it, ja, nl, pt, tr, zh."
                )));
            }
        })
    }
}

/// Runs a `fake` generator in the right locale.
macro_rules! in_locale {
    ($locale:expr, $rng:expr, $path:path) => {{
        use $path as make;
        let mut rng = FakeRng($rng);
        let text: String = match $locale {
            Locale::En => make(EN).fake_with_rng(&mut rng),
            Locale::FrFr => make(FR_FR).fake_with_rng(&mut rng),
            Locale::ZhTw => make(ZH_TW).fake_with_rng(&mut rng),
            Locale::ZhCn => make(ZH_CN).fake_with_rng(&mut rng),
            Locale::ArSa => make(AR_SA).fake_with_rng(&mut rng),
            Locale::JaJp => make(JA_JP).fake_with_rng(&mut rng),
            Locale::PtBr => make(PT_BR).fake_with_rng(&mut rng),
            Locale::PtPt => make(PT_PT).fake_with_rng(&mut rng),
            Locale::DeDe => make(DE_DE).fake_with_rng(&mut rng),
            Locale::ItIt => make(IT_IT).fake_with_rng(&mut rng),
            Locale::CyGb => make(CY_GB).fake_with_rng(&mut rng),
            Locale::NlNl => make(NL_NL).fake_with_rng(&mut rng),
            Locale::TrTr => make(TR_TR).fake_with_rng(&mut rng),
            Locale::FaIr => make(FA_IR).fake_with_rng(&mut rng),
        };
        text
    }};
}

/// A kind of value this library can fake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PiiKind {
    FirstName,
    LastName,
    Name,
    Email,
    PhoneNumber,
    Ssn,
    City,
    AdministrativeUnit,
    StateAbbr,
    CountryCode,
    Postcode,
    StreetAddress,
    SecondaryAddress,
    Latitude,
    Longitude,
    Ipv4,
    Ipv6,
    Mac,
    UserAgent,
    Iban,
    Swift8,
    Swift11,
    CreditCard,
    Vin,
    LicensePlate,
    Company,
    Job,
    Username,
}

impl PiiKind {
    /// Reads an sdtype name.
    pub fn parse(sdtype: &str) -> Result<PiiKind> {
        Ok(match sdtype {
            "first_name" => PiiKind::FirstName,
            "last_name" => PiiKind::LastName,
            "name" => PiiKind::Name,
            "email" => PiiKind::Email,
            "phone_number" => PiiKind::PhoneNumber,
            "ssn" => PiiKind::Ssn,
            "city" => PiiKind::City,
            "administrative_unit" => PiiKind::AdministrativeUnit,
            "state_abbr" => PiiKind::StateAbbr,
            "country_code" => PiiKind::CountryCode,
            "postcode" => PiiKind::Postcode,
            "street_address" => PiiKind::StreetAddress,
            "secondary_address" => PiiKind::SecondaryAddress,
            "latitude" => PiiKind::Latitude,
            "longitude" => PiiKind::Longitude,
            "ipv4_address" => PiiKind::Ipv4,
            "ipv6_address" => PiiKind::Ipv6,
            "mac_address" => PiiKind::Mac,
            "user_agent_string" => PiiKind::UserAgent,
            "iban" => PiiKind::Iban,
            "swift8" => PiiKind::Swift8,
            "swift11" => PiiKind::Swift11,
            "credit_card_number" => PiiKind::CreditCard,
            "vin" => PiiKind::Vin,
            "license_plate" => PiiKind::LicensePlate,
            "company" => PiiKind::Company,
            "job" => PiiKind::Job,
            "username" => PiiKind::Username,
            other => {
                return Err(SynthError::Config(format!(
                    "can't generate fake values for sdtype '{other}'. Supported: {}. Or set \"pii\": false to reuse the real values.",
                    SUPPORTED_SDTYPES.join(", ")
                )));
            }
        })
    }

    fn generate(self, locale: Locale, rng: &mut SynthRng) -> String {
        use faker::{address::raw as address, company::raw as company, internet::raw as internet};
        use faker::{job::raw as job, name::raw as name, phone_number::raw as phone};
        match self {
            PiiKind::FirstName => in_locale!(locale, rng, name::FirstName),
            PiiKind::LastName => in_locale!(locale, rng, name::LastName),
            PiiKind::Name => in_locale!(locale, rng, name::Name),
            PiiKind::Email => in_locale!(locale, rng, internet::SafeEmail),
            PiiKind::Username => in_locale!(locale, rng, internet::Username),
            PiiKind::UserAgent => in_locale!(locale, rng, internet::UserAgent),
            PiiKind::PhoneNumber => in_locale!(locale, rng, phone::PhoneNumber),
            PiiKind::City => in_locale!(locale, rng, address::CityName),
            PiiKind::AdministrativeUnit => in_locale!(locale, rng, address::StateName),
            PiiKind::StateAbbr => in_locale!(locale, rng, address::StateAbbr),
            PiiKind::CountryCode => in_locale!(locale, rng, address::CountryCode),
            PiiKind::Postcode => in_locale!(locale, rng, address::PostCode),
            PiiKind::SecondaryAddress => in_locale!(locale, rng, address::SecondaryAddress),
            PiiKind::StreetAddress => {
                let number = in_locale!(locale, rng, address::BuildingNumber);
                let street = in_locale!(locale, rng, address::StreetName);
                format!("{number} {street}")
            }
            PiiKind::Company => in_locale!(locale, rng, company::CompanyName),
            PiiKind::Job => in_locale!(locale, rng, job::Title),
            PiiKind::Ssn => make_ssn(rng),
            PiiKind::Latitude => format!("{:.6}", rng.uniform_range(-90.0, 90.0)),
            PiiKind::Longitude => format!("{:.6}", rng.uniform_range(-180.0, 180.0)),
            PiiKind::Ipv4 => make_ipv4(rng),
            PiiKind::Ipv6 => make_ipv6(rng),
            PiiKind::Mac => make_mac(rng),
            PiiKind::Iban => make_iban(rng),
            PiiKind::Swift8 => make_swift(rng, false),
            PiiKind::Swift11 => make_swift(rng, true),
            PiiKind::CreditCard => make_card(rng),
            PiiKind::Vin => make_vin(rng),
            PiiKind::LicensePlate => make_plate(rng),
        }
    }
}

/// Every sdtype name [`PiiKind::parse`] accepts, for menus and error messages.
pub const SUPPORTED_SDTYPES: &[&str] = &[
    "administrative_unit",
    "city",
    "company",
    "country_code",
    "credit_card_number",
    "email",
    "first_name",
    "iban",
    "ipv4_address",
    "ipv6_address",
    "job",
    "last_name",
    "latitude",
    "license_plate",
    "longitude",
    "mac_address",
    "name",
    "phone_number",
    "postcode",
    "secondary_address",
    "ssn",
    "state_abbr",
    "street_address",
    "swift11",
    "swift8",
    "user_agent_string",
    "username",
    "vin",
];

const UPPERCASE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const DIGITS: &[u8] = b"0123456789";

fn pick(rng: &mut SynthRng, from: &[u8]) -> char {
    char::from(from[rng.below(from.len())])
}

fn repeat_pick(rng: &mut SynthRng, from: &[u8], count: usize) -> String {
    (0..count).map(|_| pick(rng, from)).collect()
}

fn make_ssn(rng: &mut SynthRng) -> String {
    // Stays clear of the ranges that are never issued: 000, 666, 900 and up.
    let area = loop {
        let candidate = 1 + rng.below(899);
        if candidate != 666 {
            break candidate;
        }
    };
    format!(
        "{area:03}-{:02}-{:04}",
        1 + rng.below(99),
        1 + rng.below(9999)
    )
}

fn make_ipv4(rng: &mut SynthRng) -> String {
    // Uses the ranges reserved for documentation, so a value can't reach a real host.
    const BLOCKS: [&str; 3] = ["192.0.2", "198.51.100", "203.0.113"];
    format!("{}.{}", BLOCKS[rng.below(BLOCKS.len())], 1 + rng.below(254))
}

fn make_ipv6(rng: &mut SynthRng) -> String {
    // 2001:db8::/32 is reserved for documentation.
    let groups: Vec<String> = (0..6)
        .map(|_| format!("{:x}", rng.below(0x10000)))
        .collect();
    format!("2001:db8:{}", groups.join(":"))
}

fn make_mac(rng: &mut SynthRng) -> String {
    // Sets the locally administered bit and clears the multicast bit in the first octet.
    let first = (rng.below(256) | 0b10) & !0b1;
    let rest: Vec<String> = (0..5).map(|_| format!("{:02X}", rng.below(256))).collect();
    format!("{first:02X}:{}", rest.join(":"))
}

/// Computes the Luhn check digit for `digits`.
fn luhn_check_digit(digits: &[u32]) -> u32 {
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(position, &digit)| {
            if position % 2 == 0 {
                let doubled = digit * 2;
                if doubled > 9 { doubled - 9 } else { doubled }
            } else {
                digit
            }
        })
        .sum();
    (10 - sum % 10) % 10
}

fn make_card(rng: &mut SynthRng) -> String {
    let mut digits = vec![4u32];
    digits.extend((0..14).map(|_| rng.below(10) as u32));
    digits.push(luhn_check_digit(&digits));
    digits
        .iter()
        .filter_map(|d| char::from_digit(*d, 10))
        .collect()
}

fn make_iban(rng: &mut SynthRng) -> String {
    // A German-format account: 18 digits after the country and check digits.
    let account = repeat_pick(rng, DIGITS, 18);
    let rearranged = format!("{account}1314");
    let mut remainder = 0u32;
    for digit in rearranged.chars().filter_map(|c| c.to_digit(10)) {
        remainder = (remainder * 10 + digit) % 97;
    }
    remainder = remainder * 100 % 97;
    format!("DE{:02}{account}", 98 - remainder)
}

fn make_swift(rng: &mut SynthRng, with_branch: bool) -> String {
    let bank = repeat_pick(rng, UPPERCASE, 4);
    let location = repeat_pick(rng, UPPERCASE, 2);
    let mut code = format!("{bank}DE{location}");
    if with_branch {
        code.push_str(&repeat_pick(rng, UPPERCASE, 3));
    }
    code
}

fn make_vin(rng: &mut SynthRng) -> String {
    const ALLOWED: &[u8] = b"ABCDEFGHJKLMNPRSTUVWXYZ0123456789";
    const WEIGHTS: [u32; 17] = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2];
    let mut characters: Vec<u8> = (0..17).map(|_| ALLOWED[rng.below(ALLOWED.len())]).collect();
    let sum: u32 = characters
        .iter()
        .zip(WEIGHTS)
        .map(|(c, weight)| {
            let value = match c {
                b'0'..=b'9' => u32::from(c - b'0'),
                b'A'..=b'H' => u32::from(c - b'A') + 1,
                b'J'..=b'N' => u32::from(c - b'J') + 1,
                b'P' => 7,
                b'R' => 9,
                _ => u32::from(c - b'S') + 2,
            };
            value * weight
        })
        .sum();
    characters[8] = match sum % 11 {
        10 => b'X',
        digit => b'0' + digit as u8,
    };
    String::from_utf8_lossy(&characters).into_owned()
}

fn make_plate(rng: &mut SynthRng) -> String {
    format!(
        "{}-{}",
        repeat_pick(rng, UPPERCASE, 3),
        repeat_pick(rng, DIGITS, 4)
    )
}

/// Makes fake values for one column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PiiGenerator {
    kind: PiiKind,
    locales: Vec<Locale>,
}

impl PiiGenerator {
    /// `locales` must have at least one entry.
    pub fn new(sdtype: &str, locales: &[String]) -> Result<Self> {
        let locales = locales
            .iter()
            .map(|code| Locale::parse(code))
            .collect::<Result<Vec<_>>>()?;
        if locales.is_empty() {
            return Err(SynthError::Config(
                "at least one locale is needed".to_string(),
            ));
        }
        Ok(Self {
            kind: PiiKind::parse(sdtype)?,
            locales,
        })
    }

    pub fn kind(&self) -> PiiKind {
        self.kind
    }

    /// Makes `count` values. With `unique` set, repeats get a numeric suffix, since
    /// lists of names can run out long before the rows do.
    pub fn generate(&self, count: usize, unique: bool, rng: &mut SynthRng) -> Vec<String> {
        let mut seen = BTreeSet::new();
        (0..count)
            .map(|_| {
                let locale = self.locales[rng.below(self.locales.len())];
                let mut value = self.kind.generate(locale, rng);
                if unique {
                    let base = value.clone();
                    let mut attempt = 1u64;
                    while seen.contains(&value) {
                        attempt += 1;
                        value = format!("{base}{attempt}");
                    }
                    seen.insert(value.clone());
                }
                value
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::pii_radar::{ScanOptions, scan_table};
    use synthroute_core::{Column, Table};

    fn generate(sdtype: &str, count: usize) -> Vec<String> {
        let generator = PiiGenerator::new(sdtype, &["en_US".to_string()]).unwrap();
        generator.generate(count, false, &mut SynthRng::new(1))
    }

    #[test]
    fn every_supported_sdtype_generates_non_empty_values_in_every_locale() {
        for locale in [
            "en_US", "fr_FR", "zh_CN", "zh_TW", "ar_SA", "ja_JP", "pt_BR", "pt_PT", "de_DE",
            "it_IT", "cy_GB", "nl_NL", "tr_TR", "fa_IR",
        ] {
            for sdtype in SUPPORTED_SDTYPES {
                let generator = PiiGenerator::new(sdtype, &[locale.to_string()]).unwrap();
                let values = generator.generate(5, false, &mut SynthRng::new(2));
                assert!(values.iter().all(|v| !v.is_empty()), "{sdtype} in {locale}");
            }
        }
    }

    #[test]
    fn every_supported_name_parses_and_the_documented_kinds_are_covered() {
        for sdtype in SUPPORTED_SDTYPES {
            PiiKind::parse(sdtype).unwrap();
        }
        // The kinds listed in the public docs.
        for sdtype in [
            "phone_number",
            "email",
            "ssn",
            "first_name",
            "last_name",
            "country_code",
            "administrative_unit",
            "state_abbr",
            "city",
            "postcode",
            "street_address",
            "secondary_address",
            "latitude",
            "longitude",
            "ipv4_address",
            "ipv6_address",
            "mac_address",
            "user_agent_string",
            "iban",
            "swift11",
            "swift8",
            "credit_card_number",
            "vin",
            "license_plate",
        ] {
            assert!(SUPPORTED_SDTYPES.contains(&sdtype), "{sdtype}");
        }
    }

    #[test]
    fn unsupported_kinds_and_locales_get_helpful_errors() {
        let error = PiiKind::parse("passport_number").unwrap_err().to_string();
        assert!(error.contains("passport_number"), "{error}");
        assert!(error.contains("\"pii\": false"), "{error}");
        let error = Locale::parse("xx_YY").unwrap_err().to_string();
        assert!(error.contains("xx_YY"), "{error}");
        assert!(PiiGenerator::new("email", &[]).is_err());
    }

    #[test]
    fn locales_match_by_language_and_region() {
        assert_eq!(Locale::parse("en_GB").unwrap(), Locale::En);
        assert_eq!(Locale::parse("fr_CA").unwrap(), Locale::FrFr);
        assert_eq!(Locale::parse("fr-CA").unwrap(), Locale::FrFr);
        assert_eq!(Locale::parse("zh_TW").unwrap(), Locale::ZhTw);
        assert_eq!(Locale::parse("zh").unwrap(), Locale::ZhCn);
        assert_eq!(Locale::parse("pt_PT").unwrap(), Locale::PtPt);
        assert_eq!(Locale::parse("pt_BR").unwrap(), Locale::PtBr);
    }

    #[test]
    fn locales_change_the_output() {
        let english = PiiGenerator::new("first_name", &["en_US".to_string()]).unwrap();
        let chinese = PiiGenerator::new("first_name", &["zh_CN".to_string()]).unwrap();
        let mut rng = SynthRng::new(3);
        assert!(
            english
                .generate(20, false, &mut rng)
                .iter()
                .all(|name| name.is_ascii())
        );
        assert!(
            chinese
                .generate(20, false, &mut rng)
                .iter()
                .any(|name| !name.is_ascii())
        );
    }

    #[test]
    fn output_depends_only_on_the_seed() {
        let generator =
            PiiGenerator::new("name", &["en_US".to_string(), "de_DE".to_string()]).unwrap();
        let run = |seed| generator.generate(50, false, &mut SynthRng::new(seed));
        assert_eq!(run(4), run(4));
        assert_ne!(run(4), run(5));
    }

    #[test]
    fn unique_values_stay_unique_past_what_the_lists_can_supply() {
        let generator = PiiGenerator::new("first_name", &["en_US".to_string()]).unwrap();
        let values = generator.generate(20_000, true, &mut SynthRng::new(6));
        assert_eq!(values.iter().collect::<BTreeSet<_>>().len(), 20_000);
    }

    #[test]
    fn structured_values_keep_valid_formats_and_checksums() {
        // PII Radar checks the same structures independently. Its checksums must accept these.
        let cases = [
            ("credit_card_number", "credit_card_number"),
            ("iban", "iban"),
            ("vin", "vin"),
            ("ssn", "ssn"),
            ("email", "email"),
            ("ipv4_address", "ipv4_address"),
            ("ipv6_address", "ipv6_address"),
            ("mac_address", "mac_address"),
        ];
        for (sdtype, expected) in cases {
            let values = generate(sdtype, 200).into_iter().map(Some).collect();
            let table = Table::new(vec![Column::string("column", values)]).unwrap();
            let findings = scan_table(
                &table,
                &ScanOptions {
                    min_match_ratio: 1.0,
                    ..ScanOptions::default()
                },
            );
            assert_eq!(findings.len(), 1, "{sdtype}: no finding");
            assert_eq!(findings[0].suggested_sdtype, expected, "{sdtype}");
            assert_eq!(findings[0].matched, 200, "{sdtype}");
        }
    }

    #[test]
    fn network_values_stay_in_documentation_ranges() {
        for ip in generate("ipv4_address", 100) {
            assert!(
                ip.starts_with("192.0.2.")
                    || ip.starts_with("198.51.100.")
                    || ip.starts_with("203.0.113."),
                "{ip}"
            );
        }
        assert!(
            generate("ipv6_address", 100)
                .iter()
                .all(|ip| ip.starts_with("2001:db8:"))
        );
        for mac in generate("mac_address", 100) {
            let first = u8::from_str_radix(&mac[..2], 16).unwrap();
            assert_eq!(first & 0b11, 0b10, "{mac}");
        }
    }

    #[test]
    fn coordinates_stay_in_range() {
        for value in generate("latitude", 100) {
            assert!((-90.0..=90.0).contains(&value.parse::<f64>().unwrap()));
        }
        for value in generate("longitude", 100) {
            assert!((-180.0..=180.0).contains(&value.parse::<f64>().unwrap()));
        }
    }

    #[test]
    fn swift_codes_have_the_right_lengths() {
        assert!(generate("swift8", 20).iter().all(|code| code.len() == 8));
        assert!(generate("swift11", 20).iter().all(|code| code.len() == 11));
    }
}

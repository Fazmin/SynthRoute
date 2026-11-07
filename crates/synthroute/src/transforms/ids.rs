//! Generators for key columns: from a regular expression, from a format inferred
//! from the data, or sequential. Counters start above the real values, so they can't
//! repeat one. A regular expression can match a real value by chance, more often
//! when it has little room, since no real values are stored to check against.

use regex_syntax::hir::{Class, Hir, HirKind};
use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError, SynthRng};

/// How far an open-ended repeat such as `a+` may extend.
const OPEN_REPEAT_EXTRA: u32 = 8;
/// Classes outside ASCII are cut to this many characters.
const MAX_CLASS_SIZE: usize = 256;

/// A regular expression as a tree that can list its matches by number.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Node {
    Empty,
    Literal(String),
    Class(Vec<char>),
    Concat(Vec<Node>),
    Alternate(Vec<Node>),
    Repeat { node: Box<Node>, min: u32, max: u32 },
}

impl Node {
    fn from_hir(hir: &Hir) -> Result<Node> {
        Ok(match hir.kind() {
            HirKind::Empty | HirKind::Look(_) => Node::Empty,
            HirKind::Literal(literal) => Node::Literal(
                std::str::from_utf8(&literal.0)
                    .map_err(|_| {
                        SynthError::Config("the regex has a non-text literal".to_string())
                    })?
                    .to_string(),
            ),
            HirKind::Class(class) => Node::Class(class_chars(class)?),
            HirKind::Capture(capture) => Node::from_hir(&capture.sub)?,
            HirKind::Concat(parts) => {
                Node::Concat(parts.iter().map(Node::from_hir).collect::<Result<_>>()?)
            }
            HirKind::Alternation(parts) => {
                Node::Alternate(parts.iter().map(Node::from_hir).collect::<Result<_>>()?)
            }
            HirKind::Repetition(repetition) => {
                let min = repetition.min;
                let max = repetition
                    .max
                    .unwrap_or(min.saturating_add(OPEN_REPEAT_EXTRA));
                Node::Repeat {
                    node: Box::new(Node::from_hir(&repetition.sub)?),
                    min,
                    max,
                }
            }
        })
    }

    /// How many distinct strings this node numbers, saturating at the maximum.
    fn count(&self) -> u128 {
        match self {
            Node::Empty | Node::Literal(_) => 1,
            Node::Class(chars) => chars.len() as u128,
            Node::Concat(parts) => parts
                .iter()
                .fold(1u128, |total, part| total.saturating_mul(part.count())),
            Node::Alternate(parts) => parts
                .iter()
                .fold(0u128, |total, part| total.saturating_add(part.count())),
            Node::Repeat { node, min, max } => {
                let one = node.count();
                (*min..=*max).fold(0u128, |total, repeats| {
                    total.saturating_add(saturating_pow(one, repeats))
                })
            }
        }
    }

    /// Appends the string with this number. `index` must be below [`Node::count`].
    fn write(&self, mut index: u128, out: &mut String) {
        match self {
            Node::Empty => {}
            Node::Literal(text) => out.push_str(text),
            Node::Class(chars) => out.push(chars[(index % chars.len() as u128) as usize]),
            Node::Concat(parts) => {
                // Mixed-radix digits, one per part.
                for part in parts {
                    let count = part.count().max(1);
                    part.write(index % count, out);
                    index /= count;
                }
            }
            Node::Alternate(parts) => {
                for part in parts {
                    let count = part.count();
                    if index < count {
                        part.write(index, out);
                        return;
                    }
                    index -= count;
                }
            }
            Node::Repeat { node, min, max } => {
                let one = node.count().max(1);
                for repeats in *min..=*max {
                    let count = saturating_pow(one, repeats);
                    if index < count {
                        for _ in 0..repeats {
                            node.write(index % one, out);
                            index /= one;
                        }
                        return;
                    }
                    index -= count;
                }
            }
        }
    }
}

fn saturating_pow(base: u128, exponent: u32) -> u128 {
    (0..exponent).fold(1u128, |total, _| total.saturating_mul(base))
}

/// Printable ASCII in a class. `.` and `\w` match thousands of characters, but IDs
/// should stay readable, so anything with ASCII members keeps just those.
fn class_chars(class: &Class) -> Result<Vec<char>> {
    let mut all = Vec::new();
    match class {
        Class::Unicode(unicode) => {
            for range in unicode.ranges() {
                let (start, end) = (range.start() as u32, range.end() as u32);
                let printable_start = start.max(0x20);
                let printable_end = end.min(0x7E);
                for code in printable_start..=printable_end {
                    all.extend(char::from_u32(code));
                }
            }
            if all.is_empty() {
                'ranges: for range in unicode.ranges() {
                    for code in range.start() as u32..=range.end() as u32 {
                        all.extend(char::from_u32(code));
                        if all.len() >= MAX_CLASS_SIZE {
                            break 'ranges;
                        }
                    }
                }
            }
        }
        Class::Bytes(bytes) => {
            for range in bytes.ranges() {
                for byte in range.start().max(0x20)..=range.end().min(0x7E) {
                    all.push(char::from(byte));
                }
            }
        }
    }
    if all.is_empty() {
        return Err(SynthError::Config(
            "the regex has a character class with no usable characters".to_string(),
        ));
    }
    Ok(all)
}

/// A compiled regular expression that lists its matches.
#[derive(Debug, Clone)]
pub struct CompiledRegex {
    node: Node,
    capacity: u128,
}

impl CompiledRegex {
    pub fn new(pattern: &str) -> Result<Self> {
        let hir = regex_syntax::parse(pattern)
            .map_err(|e| SynthError::Config(format!("invalid regex '{pattern}': {e}")))?;
        let node = Node::from_hir(&hir)?;
        let capacity = node.count();
        Ok(Self { node, capacity })
    }

    /// The number of distinct strings available.
    pub fn capacity(&self) -> u128 {
        self.capacity
    }

    /// The string with this number. Numbers wrap at the capacity.
    pub fn nth(&self, index: u128) -> String {
        let mut text = String::new();
        self.node.write(index % self.capacity.max(1), &mut text);
        text
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Visits every number below `size` exactly once in a jumbled order, so IDs don't
/// look sequential. A stride coprime with the size can't repeat early.
#[derive(Debug, Clone, Copy)]
struct Scrambler {
    size: u128,
    stride: u128,
    offset: u128,
}

impl Scrambler {
    fn new(size: u128, rng: &mut SynthRng) -> Self {
        // Limited so the multiplication below can't overflow.
        let size = size.clamp(1, 1u128 << 62);
        let mut stride =
            ((size as f64 * 0.618_033_988_749_894_9) as u128).clamp(1, size.max(2) - 1);
        while size > 1 && gcd(stride, size) != 1 {
            stride = stride % (size - 1) + 1;
        }
        let offset = u128::from(rng.next_u64()) % size;
        Self {
            size,
            stride,
            offset,
        }
    }

    fn at(&self, index: u64) -> u128 {
        (self.offset + u128::from(index) % self.size * self.stride) % self.size
    }
}

/// How to make values for a key column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdGenerator {
    /// Matches of a regular expression, in jumbled order.
    Regex(String),
    /// Whole numbers counting up from `first`.
    Integers { first: i64 },
    /// `prefix` then a counter from `first`, padded to `width` digits.
    Prefixed {
        prefix: String,
        first: u64,
        width: usize,
    },
}

impl IdGenerator {
    /// Chooses a generator from a declared regex or else from the training values.
    pub fn fit(declared_regex: Option<&str>, values: &[Option<String>]) -> Result<Self> {
        if let Some(pattern) = declared_regex {
            CompiledRegex::new(pattern)?;
            return Ok(IdGenerator::Regex(pattern.to_string()));
        }
        let present: Vec<&str> = values.iter().flatten().map(String::as_str).collect();
        Ok(infer_generator(&present))
    }

    /// The number of distinct values available, or `None` if it's effectively unlimited.
    pub fn capacity(&self) -> Result<Option<u128>> {
        Ok(match self {
            IdGenerator::Regex(pattern) => Some(CompiledRegex::new(pattern)?.capacity()),
            _ => None,
        })
    }

    /// Makes `count` values, starting `start` values into the sequence. Values are
    /// unique as long as `unique` is set or the capacity isn't exceeded. With
    /// `unique` set, running out of values is an error rather than a silent repeat.
    pub fn generate(
        &self,
        start: u64,
        count: usize,
        unique: bool,
        seed: u64,
    ) -> Result<Vec<String>> {
        match self {
            IdGenerator::Integers { first } => Ok((0..count as u64)
                .map(|i| (i128::from(*first) + i128::from(start) + i128::from(i)).to_string())
                .collect()),
            IdGenerator::Prefixed {
                prefix,
                first,
                width,
            } => Ok((0..count as u64)
                .map(|i| {
                    format!(
                        "{prefix}{:0width$}",
                        u128::from(*first) + u128::from(start) + u128::from(i)
                    )
                })
                .collect()),
            IdGenerator::Regex(pattern) => {
                let regex = CompiledRegex::new(pattern)?;
                if unique && u128::from(start) + count as u128 > regex.capacity() {
                    return Err(SynthError::Sampling(format!(
                        "the ID format '{pattern}' has only {} possible values, but {} are needed. Use a format with more room.",
                        regex.capacity(),
                        u128::from(start) + count as u128
                    )));
                }
                let mut rng = SynthRng::keyed(seed, "regex-id");
                let scrambler = Scrambler::new(regex.capacity(), &mut rng);
                Ok((0..count as u64)
                    .map(|i| regex.nth(scrambler.at(start + i)))
                    .collect())
            }
        }
    }
}

/// Which kinds of characters appear at a position.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Seen {
    digit: bool,
    lower: bool,
    upper: bool,
    other: bool,
}

/// Extra room demanded of an inferred format, as a multiple of distinct values.
const INFERRED_CAPACITY_FACTOR: u128 = 10;

/// Reads a format out of the values: same-length values get one character class
/// per position, and a shared prefix followed by digits becomes a counter.
fn infer_generator(values: &[&str]) -> IdGenerator {
    let fallback = IdGenerator::Prefixed {
        prefix: "id_".to_string(),
        first: 1,
        width: 6,
    };
    let Some(first) = values.first() else {
        return fallback;
    };
    if values.iter().all(|v| is_plain_integer(v)) {
        let highest = values
            .iter()
            .filter_map(|v| v.parse::<i64>().ok())
            .max()
            .unwrap_or(0);
        return IdGenerator::Integers {
            first: highest.saturating_add(1),
        };
    }
    if let Some(pattern) = same_length_pattern(values) {
        return IdGenerator::Regex(pattern);
    }
    // A shared prefix with a variable-length number, such as ORD-1 to ORD-1000.
    let prefix_length = first
        .char_indices()
        .take_while(|(_, c)| !c.is_ascii_digit())
        .map(|(index, c)| index + c.len_utf8())
        .last()
        .unwrap_or(0);
    let prefix = &first[..prefix_length];
    let shares_prefix = prefix_length > 0
        && values.iter().all(|value| {
            value
                .strip_prefix(prefix)
                .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
        });
    if shares_prefix {
        let highest = values
            .iter()
            .filter_map(|value| value[prefix.len()..].parse::<u64>().ok())
            .max()
            .unwrap_or(0);
        // Same-length numbers are zero-padded, like R00042, so padding is kept.
        let first_length = first.len() - prefix.len();
        let same_length = values
            .iter()
            .all(|value| value.len() - prefix.len() == first_length);
        return IdGenerator::Prefixed {
            prefix: prefix.to_string(),
            first: highest.saturating_add(1),
            width: if same_length { first_length } else { 1 },
        };
    }
    fallback
}

/// Digits with no sign or leading zero, which fit in an `i64`.
fn is_plain_integer(value: &str) -> bool {
    !value.is_empty()
        && value.chars().all(|c| c.is_ascii_digit())
        && (value.len() == 1 || !value.starts_with('0'))
        && value.parse::<i64>().is_ok()
}

fn same_length_pattern(values: &[&str]) -> Option<String> {
    let length = values[0].chars().count();
    if length == 0 || values.iter().any(|v| v.chars().count() != length) {
        return None;
    }
    let columns: Vec<Vec<char>> = values.iter().map(|v| v.chars().collect()).collect();
    let mut pattern = String::new();
    let mut run: Option<(String, usize)> = None;
    let flush = |run: &mut Option<(String, usize)>, pattern: &mut String| {
        if let Some((class, repeat)) = run.take() {
            pattern.push_str(&class);
            if repeat > 1 {
                pattern.push_str(&format!("{{{repeat}}}"));
            }
        }
    };
    for position in 0..length {
        let first = columns[0][position];
        if columns.iter().all(|column| column[position] == first) {
            flush(&mut run, &mut pattern);
            pattern.push_str(&regex_syntax::escape(&first.to_string()));
            continue;
        }
        let mut seen = Seen::default();
        for column in &columns {
            let c = column[position];
            match c {
                '0'..='9' => seen.digit = true,
                'a'..='z' => seen.lower = true,
                'A'..='Z' => seen.upper = true,
                _ => seen.other = true,
            }
        }
        if seen.other {
            return None;
        }
        let class = class_for(seen).to_string();
        match &mut run {
            Some((current, repeat)) if *current == class => *repeat += 1,
            _ => {
                flush(&mut run, &mut pattern);
                run = Some((class, 1));
            }
        }
    }
    flush(&mut run, &mut pattern);
    let distinct = values
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len() as u128;
    let capacity = CompiledRegex::new(&pattern).ok()?.capacity();
    (capacity >= distinct.saturating_mul(INFERRED_CAPACITY_FACTOR)).then_some(pattern)
}

fn class_for(seen: Seen) -> &'static str {
    match (seen.digit, seen.lower, seen.upper) {
        (true, false, false) => "[0-9]",
        (false, true, false) => "[a-z]",
        (false, false, true) => "[A-Z]",
        (true, true, false) => "[0-9a-z]",
        (true, false, true) => "[0-9A-Z]",
        (false, true, true) => "[A-Za-z]",
        _ => "[0-9A-Za-z]",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    fn generate(generator: &IdGenerator, count: usize) -> Vec<String> {
        generator.generate(0, count, true, 1).unwrap()
    }

    fn strings(values: &[&str]) -> Vec<Option<String>> {
        values.iter().map(|v| Some((*v).to_string())).collect()
    }

    #[test]
    fn regex_counts_match_hand_worked_values() {
        assert_eq!(CompiledRegex::new("abc").unwrap().capacity(), 1);
        assert_eq!(CompiledRegex::new("[0-9]{3}").unwrap().capacity(), 1000);
        assert_eq!(CompiledRegex::new("[AB][0-9]").unwrap().capacity(), 20);
        assert_eq!(CompiledRegex::new("A|B|[0-9]").unwrap().capacity(), 12);
        // 1 + 2 + 4 strings of length 0, 1 and 2.
        assert_eq!(CompiledRegex::new("[ab]{0,2}").unwrap().capacity(), 7);
    }

    #[test]
    fn regex_lists_every_match_exactly_once() {
        let regex = CompiledRegex::new("[AB]{1,2}x?").unwrap();
        let capacity = regex.capacity();
        assert_eq!(capacity, 12);
        let all: BTreeSet<String> = (0..capacity).map(|i| regex.nth(i)).collect();
        assert_eq!(all.len(), 12);
        let check = regex::Regex::new("^[AB]{1,2}x?$").unwrap();
        assert!(all.iter().all(|text| check.is_match(text)), "{all:?}");
    }

    #[test]
    fn regex_handles_anchors_groups_and_wide_classes() {
        assert_eq!(CompiledRegex::new("^abc$").unwrap().nth(0), "abc");
        assert_eq!(CompiledRegex::new("(ab|cd)e").unwrap().capacity(), 2);
        // Wide classes stay readable: \w and . keep printable ASCII only.
        let word = CompiledRegex::new(r"\w").unwrap();
        assert_eq!(word.capacity(), 63);
        let any = CompiledRegex::new(".").unwrap();
        assert_eq!(any.capacity(), 95);
        assert!((0..95).map(|i| any.nth(i)).all(|text| text.is_ascii()));
        // A class with no ASCII still works.
        assert!(!CompiledRegex::new("[α-ω]").unwrap().nth(0).is_ascii());
    }

    #[test]
    fn open_repeats_are_bounded_so_counting_terminates() {
        let regex = CompiledRegex::new("a+b*").unwrap();
        assert!(regex.capacity() > 0);
        let huge = CompiledRegex::new("[a-z]+[0-9]+[A-Z]+").unwrap();
        assert!(huge.capacity() > 1 << 60);
        assert!(!huge.nth(u128::MAX - 3).is_empty());
    }

    #[test]
    fn invalid_regexes_are_rejected_with_their_pattern() {
        let error = CompiledRegex::new("[").unwrap_err().to_string();
        assert!(error.contains("invalid regex '['"), "{error}");
        assert!(IdGenerator::fit(Some("["), &[]).is_err());
    }

    #[test]
    fn regex_ids_are_unique_match_and_look_jumbled() {
        let generator = IdGenerator::Regex("ORD_[0-9]{4}".to_string());
        let ids = generate(&generator, 5000);
        let check = regex::Regex::new("^ORD_[0-9]{4}$").unwrap();
        assert!(ids.iter().all(|id| check.is_match(id)));
        assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 5000);
        assert!(ids.windows(2).filter(|pair| pair[0] < pair[1]).count() < 4500);
    }

    #[test]
    fn running_out_of_unique_values_is_a_clear_error() {
        let generator = IdGenerator::Regex("[0-9]".to_string());
        assert_eq!(
            generate(&generator, 10)
                .iter()
                .collect::<BTreeSet<_>>()
                .len(),
            10
        );
        let error = generator.generate(0, 11, true, 1).unwrap_err().to_string();
        assert!(error.contains("only 10 possible values"), "{error}");
        // Non-key columns may repeat.
        assert_eq!(generator.generate(0, 11, false, 1).unwrap().len(), 11);
    }

    #[test]
    fn batches_continue_without_repeats() {
        let generator = IdGenerator::Regex("[0-9]{3}".to_string());
        let first = generator.generate(0, 400, true, 7).unwrap();
        let second = generator.generate(400, 400, true, 7).unwrap();
        let all: BTreeSet<&String> = first.iter().chain(&second).collect();
        assert_eq!(all.len(), 800);
    }

    #[test]
    fn plain_integers_stay_plain_integers() {
        let generator = IdGenerator::fit(None, &strings(&["7", "19", "305"])).unwrap();
        // Counting starts above the highest real value, so none can repeat.
        assert_eq!(generator, IdGenerator::Integers { first: 306 });
        assert_eq!(generate(&generator, 3), vec!["306", "307", "308"]);
        assert_eq!(generator.generate(5, 1, true, 1).unwrap(), vec!["311"]);
    }

    #[test]
    fn same_length_values_get_a_positional_format() {
        let generator = IdGenerator::fit(None, &strings(&["CU-01A", "CU-99Z", "CU-42Q"])).unwrap();
        assert_eq!(
            generator,
            IdGenerator::Regex("CU\\-[0-9]{2}[A-Z]".to_string())
        );
        let check = regex::Regex::new("^CU-[0-9]{2}[A-Z]$").unwrap();
        assert!(generate(&generator, 50).iter().all(|id| check.is_match(id)));
    }

    #[test]
    fn leading_zeros_are_kept_as_a_digit_format() {
        let generator = IdGenerator::fit(None, &strings(&["007", "042", "913"])).unwrap();
        assert_eq!(generator, IdGenerator::Regex("[0-9]{3}".to_string()));
    }

    #[test]
    fn mixed_hex_values_get_a_combined_class() {
        let generator = IdGenerator::fit(None, &strings(&["a1b2", "9f3c", "00ff"])).unwrap();
        assert_eq!(generator, IdGenerator::Regex("[0-9a-z]{4}".to_string()));
    }

    #[test]
    fn variable_length_counters_keep_their_prefix() {
        let generator = IdGenerator::fit(None, &strings(&["ORD-1", "ORD-20", "ORD-300"])).unwrap();
        assert_eq!(
            generator,
            IdGenerator::Prefixed {
                prefix: "ORD-".to_string(),
                first: 301,
                width: 1
            }
        );
        assert_eq!(generate(&generator, 2), vec!["ORD-301", "ORD-302"]);
    }

    #[test]
    fn zero_padded_counters_keep_their_width() {
        // Too little room for a positional format, since the second character never varies.
        let values: Vec<String> = (0..5000).map(|i| format!("R{i:05}")).collect();
        let refs: Vec<&str> = values.iter().map(String::as_str).collect();
        let generator = IdGenerator::fit(None, &strings(&refs)).unwrap();
        assert_eq!(generate(&generator, 1), vec!["R05000"]);
    }

    #[test]
    fn counters_near_the_integer_limit_do_not_overflow() {
        let top = i64::MAX.to_string();
        let generator = IdGenerator::fit(None, &strings(&[&top])).unwrap();
        assert_eq!(generate(&generator, 2).len(), 2);
    }

    #[test]
    fn unrecognized_values_fall_back_to_a_counter_without_copying_them() {
        for values in [
            strings(&["ann lee", "bob"]),
            strings(&[]),
            strings(&["x@y", "a"]),
        ] {
            let generator = IdGenerator::fit(None, &values).unwrap();
            assert_eq!(generate(&generator, 1), vec!["id_000001"]);
        }
    }

    #[test]
    fn a_format_too_small_for_the_data_is_not_inferred() {
        // A single digit has 10 values, too little for the 5 seen here.
        let generator = IdGenerator::fit(None, &strings(&["a1", "a2", "a3", "a4", "a5"])).unwrap();
        assert_ne!(generator, IdGenerator::Regex("a[0-9]".to_string()));
        assert_eq!(
            generate(&generator, 200)
                .iter()
                .collect::<BTreeSet<_>>()
                .len(),
            200
        );
    }

    #[test]
    fn generation_depends_only_on_the_seed() {
        let generator = IdGenerator::Regex("[A-Z]{6}".to_string());
        assert_eq!(
            generator.generate(0, 50, true, 3).unwrap(),
            generator.generate(0, 50, true, 3).unwrap()
        );
        assert_ne!(
            generator.generate(0, 50, true, 3).unwrap(),
            generator.generate(0, 50, true, 4).unwrap()
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // Numbering is a bijection onto matches of the same pattern.
        #[test]
        fn generated_values_match_their_pattern(
            parts in prop::collection::vec(prop::sample::select(vec![
                "[0-9]", "[a-f]{2}", "X", "-", "(a|bc)", "[AB]{1,3}", "z?",
            ]), 1..5),
        ) {
            let pattern = parts.concat();
            let regex = CompiledRegex::new(&pattern).unwrap();
            let check = regex::Regex::new(&format!("^(?:{pattern})$")).unwrap();
            let limit = regex.capacity().min(300);
            for index in 0..limit {
                let text = regex.nth(index);
                prop_assert!(check.is_match(&text), "{pattern}: {text}");
            }
        }

        // The scrambler is a permutation: no repeats before the size is reached.
        #[test]
        fn scrambler_never_repeats(size in 1u128..3000, seed in any::<u64>()) {
            let mut rng = SynthRng::new(seed);
            let scrambler = Scrambler::new(size, &mut rng);
            let values: BTreeSet<u128> = (0..size as u64).map(|i| scrambler.at(i)).collect();
            prop_assert_eq!(values.len() as u128, size);
            prop_assert!(values.iter().all(|v| *v < size));
        }
    }
}

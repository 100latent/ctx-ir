//! Token counting for the budget oracle.
//!
//! [`FramingAwareOracle`](crate::l1::FramingAwareOracle) asks a [`TokenCounter`] how many
//! tokens a piece of text costs, and a [`WireFraming`] what each provider adds on top
//! (per-message framing, tool definitions, hidden tool-use system prompts).
//!
//! The built-in [`HeuristicCounter`] is a pure, deterministic estimator, not a tokenizer.
//! It splits text into the runs BPE and SentencePiece tokenizers split on (words, digit
//! groups, punctuation, whitespace, CJK, other scripts) and charges each run with
//! per-provider rates, so a JSON tool result full of `&lt;`/`&amp;` entities, quotes and
//! short keys costs more per byte than English prose, as it does on real tokenizers.
//! The rates lean high on purpose: the budget must not be overrun, so an overestimate is
//! the intended failure mode. `tests/token_calibration.rs` measures it against exact counts:
//! about 20% for `o200k_base` and Gemma 3, and about 30% for Claude, where English prose
//! comes out up to 80% high.
//!
//! For exact counts, implement [`TokenCounter`] over a real tokenizer (for example
//! `tiktoken` for OpenAI models) or wrap results from a provider's token-count endpoint,
//! and pass it to `FramingAwareOracle::with_counter`. To correct the heuristic from
//! the `usage` a provider returns, use `FramingAwareOracle::scaled` with
//! [`calibration_permille`] (or wrap just the counter in a [`ScaledCounter`]).

use crate::l0::ProviderTarget;
use std::fmt;
use std::sync::Arc;

/// Counts the tokens a piece of text costs on some model family. Implement this to plug
/// in an exact tokenizer. Implementations must be deterministic: the same text must
/// always give the same count, or compiles stop being reproducible.
pub trait TokenCounter: Send + Sync {
    /// Tokens `text` costs as model-visible content (after any JSON string decoding;
    /// XML entities such as `&lt;` are part of the text and must be counted).
    fn count_text(&self, text: &str) -> u64;

    /// A short name for diagnostics, such as `"heuristic:anthropic"`.
    fn name(&self) -> &str {
        "custom"
    }
}

impl<T: TokenCounter + ?Sized> TokenCounter for Arc<T> {
    fn count_text(&self, text: &str) -> u64 {
        (**self).count_text(text)
    }
    fn name(&self) -> &str {
        (**self).name()
    }
}

/// The tokenizer family a heuristic is tuned for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TokenizerProfile {
    /// OpenAI `o200k`-family BPE (GPT-4o and later, the o-series, GPT-5 and later).
    OpenAi,
    /// Anthropic Claude. The tokenizer is not public, so the rates are fitted to counts
    /// from Anthropic's `count_tokens` endpoint, which are the same for Opus 5.5,
    /// Opus 5.6, Sonnet 5.6 and Haiku 5.5. The tokenizer dates from Claude Opus 4.7; older
    /// models count fewer tokens, so this overestimates more for them.
    Anthropic,
    /// Google Gemini SentencePiece (splits every digit into its own token).
    Gemini,
    /// The highest rate of every family, for when the target is not known.
    Conservative,
}

impl TokenizerProfile {
    /// The profile for a lowering target.
    pub fn for_provider(provider: ProviderTarget) -> Self {
        match provider {
            ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => Self::OpenAi,
            ProviderTarget::Anthropic => Self::Anthropic,
            ProviderTarget::Gemini => Self::Gemini,
        }
    }
}

/// Rates for [`HeuristicCounter`]. "Milli" fields are in thousandths, so
/// `letters_per_token_milli: 6_500` means 6.5 letters per token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeuristicParams {
    /// Letters per token within one word. Words are split at lower-to-upper case changes
    /// (`camelCase`) first; every piece costs at least one token.
    pub letters_per_token_milli: u32,
    /// Weight of a non-ASCII letter (accented Latin, Cyrillic, Greek, Arabic, ...) relative
    /// to an ASCII letter, in thousandths.
    pub non_ascii_letter_weight_milli: u32,
    /// Digits per token within one run of digits.
    pub digits_per_token_milli: u32,
    /// ASCII punctuation and symbol characters per token within one run.
    pub punct_per_token_milli: u32,
    /// Whitespace characters per token within one run. A single space before a word is
    /// free (it merges into the word's token).
    pub whitespace_per_token_milli: u32,
    /// Tokens per CJK, kana or Hangul character.
    pub cjk_tokens_per_char_milli: u32,
    /// UTF-8 bytes per token for other non-ASCII characters (emoji, symbols).
    pub symbol_bytes_per_token_milli: u32,
    /// Characters per token for an opaque identifier: a run of ASCII letters and digits
    /// of at least [`OPAQUE_MIN_LEN`] characters that mixes both, such as base64, hex
    /// digests or API keys. Tokenizers have few merges for random strings, so such a
    /// run costs the larger of this rate and the word and digit rates.
    pub opaque_chars_per_token_milli: u32,
    /// Multiplier on the total, in thousandths (1000 = none).
    pub margin_milli: u32,
}

impl HeuristicParams {
    /// The rates for a tokenizer family.
    pub fn for_profile(profile: TokenizerProfile) -> Self {
        match profile {
            TokenizerProfile::OpenAi => Self {
                letters_per_token_milli: 7_000,
                non_ascii_letter_weight_milli: 2_000,
                digits_per_token_milli: 3_000,
                punct_per_token_milli: 2_000,
                whitespace_per_token_milli: 8_000,
                cjk_tokens_per_char_milli: 1_000,
                symbol_bytes_per_token_milli: 2_000,
                opaque_chars_per_token_milli: 1_450,
                margin_milli: 1_050,
            },
            TokenizerProfile::Anthropic => Self {
                // English alone would fit about 4 letters per token. German, Finnish or
                // Polish need this rate, and nothing here tells them apart.
                letters_per_token_milli: 2_200,
                non_ascii_letter_weight_milli: 1_500,
                digits_per_token_milli: 3_000,
                punct_per_token_milli: 1_500,
                whitespace_per_token_milli: 4_000,
                cjk_tokens_per_char_milli: 1_000,
                symbol_bytes_per_token_milli: 1_500,
                opaque_chars_per_token_milli: 1_100,
                margin_milli: 1_100,
            },
            TokenizerProfile::Gemini => Self {
                letters_per_token_milli: 6_500,
                non_ascii_letter_weight_milli: 2_000,
                digits_per_token_milli: 1_000,
                punct_per_token_milli: 1_750,
                whitespace_per_token_milli: 4_000,
                cjk_tokens_per_char_milli: 1_000,
                symbol_bytes_per_token_milli: 2_000,
                opaque_chars_per_token_milli: 1_400,
                margin_milli: 1_100,
            },
            TokenizerProfile::Conservative => {
                let all = [
                    Self::for_profile(TokenizerProfile::OpenAi),
                    Self::for_profile(TokenizerProfile::Anthropic),
                    Self::for_profile(TokenizerProfile::Gemini),
                ];
                let min = |f: fn(&Self) -> u32| all.iter().map(f).min().unwrap_or(1_000);
                let max = |f: fn(&Self) -> u32| all.iter().map(f).max().unwrap_or(1_000);
                Self {
                    letters_per_token_milli: min(|p| p.letters_per_token_milli),
                    non_ascii_letter_weight_milli: max(|p| p.non_ascii_letter_weight_milli),
                    digits_per_token_milli: min(|p| p.digits_per_token_milli),
                    punct_per_token_milli: min(|p| p.punct_per_token_milli),
                    whitespace_per_token_milli: min(|p| p.whitespace_per_token_milli),
                    cjk_tokens_per_char_milli: max(|p| p.cjk_tokens_per_char_milli),
                    symbol_bytes_per_token_milli: min(|p| p.symbol_bytes_per_token_milli),
                    opaque_chars_per_token_milli: min(|p| p.opaque_chars_per_token_milli),
                    margin_milli: max(|p| p.margin_milli),
                }
            }
        }
    }
}

/// The shortest letter-and-digit run charged as an opaque identifier. Shorter mixed
/// runs (`v2`, `utf8`, `row42`, `sha256`) are ordinary words.
pub const OPAQUE_MIN_LEN: usize = 12;

/// Deterministic run-based token estimator. See the [module docs](self).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HeuristicCounter {
    pub params: HeuristicParams,
    name: &'static str,
}

impl HeuristicCounter {
    pub fn new(profile: TokenizerProfile) -> Self {
        let name = match profile {
            TokenizerProfile::OpenAi => "heuristic:openai",
            TokenizerProfile::Anthropic => "heuristic:anthropic",
            TokenizerProfile::Gemini => "heuristic:gemini",
            TokenizerProfile::Conservative => "heuristic:conservative",
        };
        Self {
            params: HeuristicParams::for_profile(profile),
            name,
        }
    }

    /// A counter with custom rates.
    pub fn with_params(params: HeuristicParams) -> Self {
        Self {
            params,
            name: "heuristic:custom",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Punct,
    Space,
    Cjk,
    Symbol,
}

fn classify(ch: char) -> Class {
    if ch.is_ascii_alphabetic() {
        Class::Letter
    } else if ch.is_ascii_digit() {
        Class::Digit
    } else if ch.is_whitespace() {
        Class::Space
    } else if ch.is_ascii() {
        Class::Punct
    } else if is_cjk(ch) {
        Class::Cjk
    } else if ch.is_alphabetic() {
        Class::Letter
    } else {
        Class::Symbol
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(ch as u32,
        0x1100..=0x11FF       // Hangul Jamo
        | 0x2E80..=0x2FDF     // CJK radicals
        | 0x3000..=0x30FF     // CJK punctuation, Hiragana, Katakana
        | 0x3100..=0x31FF     // Bopomofo, Hangul compatibility, Katakana ext
        | 0x3400..=0x4DBF     // CJK ext A
        | 0x4E00..=0x9FFF     // CJK unified
        | 0xAC00..=0xD7AF     // Hangul syllables
        | 0xF900..=0xFAFF     // CJK compatibility
        | 0xFF00..=0xFFEF     // Half/full-width forms
        | 0x20000..=0x3FFFF) // CJK ext B and later
}

/// `ceil(units * 1000 / per_token_milli)`, with at least one token for a non-empty run.
fn run_tokens(units_milli: u64, per_token_milli: u32) -> u64 {
    if units_milli == 0 {
        return 0;
    }
    units_milli
        .div_ceil(u64::from(per_token_milli.max(1)))
        .max(1)
}

impl HeuristicCounter {
    fn letter_run(&self, run: &str) -> u64 {
        let p = &self.params;
        let mut total = 0u64;
        let mut units = 0u64;
        let mut prev_lower = false;
        for ch in run.chars() {
            // `camelCase` and random base64 split at lower-to-upper changes.
            if ch.is_uppercase() && prev_lower {
                total += run_tokens(units, p.letters_per_token_milli);
                units = 0;
            }
            prev_lower = ch.is_lowercase();
            units += if ch.is_ascii() {
                1_000
            } else {
                u64::from(p.non_ascii_letter_weight_milli)
            };
        }
        total + run_tokens(units, p.letters_per_token_milli)
    }
}

/// A maximal run of letters and digits, charged as one unit so an opaque identifier
/// can be priced as a whole.
#[derive(Default)]
struct WordChunk {
    tokens: u64,
    chars: u64,
    letters: bool,
    digits: bool,
}

impl WordChunk {
    fn finish(&mut self, p: &HeuristicParams) -> u64 {
        let chunk = std::mem::take(self);
        let opaque = chunk.letters && chunk.digits && chunk.chars >= OPAQUE_MIN_LEN as u64;
        if opaque {
            chunk.tokens.max(run_tokens(
                chunk.chars * 1_000,
                p.opaque_chars_per_token_milli,
            ))
        } else {
            chunk.tokens
        }
    }
}

impl TokenCounter for HeuristicCounter {
    fn count_text(&self, text: &str) -> u64 {
        let p = &self.params;
        let mut total = 0u64;
        let mut word = WordChunk::default();
        let mut chars = text.char_indices().peekable();
        while let Some((start, ch)) = chars.next() {
            let class = classify(ch);
            let mut end = start + ch.len_utf8();
            let mut count = 1u64;
            while let Some(&(i, next)) = chars.peek() {
                if classify(next) != class {
                    break;
                }
                end = i + next.len_utf8();
                count += 1;
                chars.next();
            }
            let run = &text[start..end];
            match class {
                Class::Letter => {
                    word.tokens += self.letter_run(run);
                    word.chars += count;
                    word.letters = true;
                    continue;
                }
                Class::Digit => {
                    word.tokens += run_tokens(count * 1_000, p.digits_per_token_milli);
                    word.chars += count;
                    word.digits = true;
                    continue;
                }
                _ => total += word.finish(p),
            }
            total += match class {
                Class::Letter | Class::Digit => 0,
                Class::Punct => run_tokens(count * 1_000, p.punct_per_token_milli),
                Class::Space => {
                    // A single space merges into the word after it. Not into a number:
                    // o200k and SentencePiece split the space off before digits.
                    let before_word = chars
                        .peek()
                        .is_some_and(|&(_, n)| classify(n) == Class::Letter);
                    if run == " " && before_word {
                        0
                    } else {
                        run_tokens(count * 1_000, p.whitespace_per_token_milli)
                    }
                }
                Class::Cjk => (count * u64::from(p.cjk_tokens_per_char_milli)).div_ceil(1_000),
                Class::Symbol => {
                    run_tokens(run.len() as u64 * 1_000, p.symbol_bytes_per_token_milli)
                }
            };
        }
        total += word.finish(p);
        let num = u128::from(total) * u128::from(p.margin_milli);
        u64::try_from(num.div_ceil(1_000)).unwrap_or(u64::MAX)
    }

    fn name(&self) -> &str {
        self.name
    }
}

/// The old estimate: one token per `bytes_per_token` bytes. Kept for comparison and for
/// callers that relied on it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ByteRatioCounter {
    pub bytes_per_token: u32,
}

impl Default for ByteRatioCounter {
    fn default() -> Self {
        Self { bytes_per_token: 4 }
    }
}

impl TokenCounter for ByteRatioCounter {
    fn count_text(&self, text: &str) -> u64 {
        (text.len() as u64).div_ceil(u64::from(self.bytes_per_token.max(1)))
    }
    fn name(&self) -> &str {
        "bytes"
    }
}

/// Scales another counter's counts, rounding up. Use it to correct an estimator from the
/// `usage.input_tokens` a provider reports: see [`calibration_permille`].
#[derive(Clone)]
#[non_exhaustive]
pub struct ScaledCounter {
    inner: Arc<dyn TokenCounter>,
    permille: u32,
}

impl ScaledCounter {
    /// `permille` of 1000 leaves counts unchanged; 1100 adds 10%.
    pub fn new(inner: Arc<dyn TokenCounter>, permille: u32) -> Self {
        Self { inner, permille }
    }

    pub fn permille(&self) -> u32 {
        self.permille
    }
}

impl fmt::Debug for ScaledCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScaledCounter")
            .field("inner", &self.inner.name())
            .field("permille", &self.permille)
            .finish()
    }
}

impl TokenCounter for ScaledCounter {
    fn count_text(&self, text: &str) -> u64 {
        let num = u128::from(self.inner.count_text(text)) * u128::from(self.permille);
        u64::try_from(num.div_ceil(1_000)).unwrap_or(u64::MAX)
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
}

/// The scale (in thousandths) that maps `estimated` onto `actual`, rounded up, for
/// `FramingAwareOracle::scaled` or a [`ScaledCounter`]. Feed it the oracle's
/// `measure_wire` count for a request and the input tokens the provider billed for it;
/// over several requests, use the largest ratio seen so the budget stays an upper bound.
pub fn calibration_permille(estimated: u64, actual: u64) -> u32 {
    let est = u128::from(estimated.max(1));
    let num = u128::from(actual) * 1_000;
    u32::try_from(num.div_ceil(est)).unwrap_or(u32::MAX)
}

/// What a provider adds around content, in tokens, beyond the text itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct WireFraming {
    /// Once per request (reply priming, the implicit system frame).
    pub per_request: u32,
    /// Per message (role markers and message delimiters).
    pub per_message: u32,
    /// Once when the request defines at least one tool. Anthropic adds a tool-use system
    /// prompt of about 350 tokens.
    pub tools_present: u32,
    /// Per tool definition, beyond its name, description and schema text.
    pub per_tool: u32,
    /// Per JSON object key, beyond the key text (quotes and separators).
    pub per_key: u32,
}

impl WireFraming {
    pub fn for_provider(provider: ProviderTarget) -> Self {
        match provider {
            ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => Self {
                per_request: 3,
                per_message: 4,
                tools_present: 16,
                per_tool: 8,
                per_key: 1,
            },
            ProviderTarget::Anthropic => Self {
                per_request: 8,
                per_message: 4,
                tools_present: 350,
                per_tool: 8,
                per_key: 1,
            },
            ProviderTarget::Gemini => Self {
                per_request: 4,
                per_message: 4,
                tools_present: 32,
                per_tool: 8,
                per_key: 1,
            },
        }
    }

    /// The largest framing of every provider, for when the target is not known.
    pub fn conservative() -> Self {
        let all = [
            ProviderTarget::Anthropic,
            ProviderTarget::OpenAI,
            ProviderTarget::OpenAiResponses,
            ProviderTarget::Gemini,
        ]
        .map(Self::for_provider);
        let max = |f: fn(&Self) -> u32| all.iter().map(f).max().unwrap_or(0);
        Self {
            per_request: max(|w| w.per_request),
            per_message: max(|w| w.per_message),
            tools_present: max(|w| w.tools_present),
            per_tool: max(|w| w.per_tool),
            per_key: max(|w| w.per_key),
        }
    }
}

/// Request fields that configure the call and are not billed as input tokens.
const UNBILLED_TOP_LEVEL: &[&str] = &[
    "model",
    "max_tokens",
    "max_output_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stream",
    "stop",
    "stop_sequences",
    "metadata",
    "prompt_cache_key",
    "prompt_cache_retention",
    "thinking",
    "reasoning",
    "reasoning_effort",
    "safetySettings",
    "cachedContent",
    "store",
    "service_tier",
    "user",
    "tool_choice",
    "toolConfig",
    "parallel_tool_calls",
];

/// Fields inside content that are opaque handles, not model-visible text.
const UNBILLED_NESTED: &[&str] = &["cache_control", "signature"];

/// Opaque reasoning state billed for the reasoning inside it: OpenAI's encrypted reasoning
/// and Gemini's thought signatures. Anthropic's `signature` adds nothing to the bill.
const BILLED_STATE: &[&str] = &["encrypted_content", "thoughtSignature"];

/// Unbilled subfields inside `output_config` (Anthropic) and `generationConfig` (Gemini).
/// Structured-output schemas inside those objects remain billed.
const UNBILLED_CONFIG_FIELDS: &[&str] = &[
    "effort",
    "maxOutputTokens",
    "temperature",
    "topP",
    "stopSequences",
    "thinkingConfig",
    "responseMimeType",
];

/// Fields whose value is JSON the caller or model wrote (tool arguments, results and
/// schemas). Inside them a key such as `signature` is ordinary, billed content.
const CALLER_JSON: &[&str] = &[
    "args",
    "input",
    "input_schema",
    "parameters",
    "response",
    "responseJsonSchema",
    "schema",
];

/// Counts a final provider request body: decoded string values and keys through
/// `counter`, plus `framing` per request, message and tool. Message arrays are found
/// under `messages` (Anthropic, OpenAI Chat), `input` (OpenAI Responses) and
/// `contents` (Gemini); tools under `tools` (and Gemini's `functionDeclarations`).
/// A body that is not JSON is counted as plain text.
pub fn count_wire_body(counter: &dyn TokenCounter, framing: &WireFraming, body: &[u8]) -> u64 {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return counter.count_text(&String::from_utf8_lossy(body));
    };
    let mut total = u64::from(framing.per_request);
    let serde_json::Value::Object(top) = &value else {
        return total + count_value(counter, framing, &value, false);
    };
    for (key, v) in top {
        if UNBILLED_TOP_LEVEL.contains(&key.as_str()) {
            continue;
        }
        match (key.as_str(), v) {
            ("output_config" | "generationConfig", serde_json::Value::Object(map)) => {
                let inner: u64 = map
                    .iter()
                    .filter(|(k, _)| !UNBILLED_CONFIG_FIELDS.contains(&k.as_str()))
                    .map(|(k, v)| {
                        counter.count_text(k)
                            + u64::from(framing.per_key)
                            + count_value(counter, framing, v, CALLER_JSON.contains(&k.as_str()))
                    })
                    .sum();
                if inner > 0 {
                    total += counter.count_text(key) + u64::from(framing.per_key) + inner;
                }
                continue;
            }
            ("messages" | "input" | "contents", serde_json::Value::Array(items)) => {
                total += u64::from(framing.per_message) * items.len() as u64;
            }
            ("tools", serde_json::Value::Array(items)) if !items.is_empty() => {
                let decls: usize = items
                    .iter()
                    .map(|t| {
                        t.get("functionDeclarations")
                            .and_then(|d| d.as_array())
                            .map_or(1, Vec::len)
                    })
                    .sum();
                total += u64::from(framing.tools_present);
                total += u64::from(framing.per_tool) * decls as u64;
            }
            _ => {}
        }
        total += counter.count_text(key) + u64::from(framing.per_key);
        total += count_value(counter, framing, v, false);
    }
    total
}

/// `caller_json` is true inside a [`CALLER_JSON`] field, where every key is counted.
fn count_value(
    counter: &dyn TokenCounter,
    framing: &WireFraming,
    v: &serde_json::Value,
    caller_json: bool,
) -> u64 {
    match v {
        serde_json::Value::Null | serde_json::Value::Bool(_) => 1,
        serde_json::Value::Number(n) => counter.count_text(&n.to_string()).max(1),
        serde_json::Value::String(s) => counter.count_text(s),
        serde_json::Value::Array(items) => items
            .iter()
            .map(|i| count_value(counter, framing, i, caller_json))
            .sum(),
        serde_json::Value::Object(map) => map
            .iter()
            .filter(|(k, _)| caller_json || !UNBILLED_NESTED.contains(&k.as_str()))
            .map(|(k, v)| {
                // The length tracks the reasoning inside; tokenizing base64 as text would
                // count several times that.
                if let (true, false, Some(s)) =
                    (BILLED_STATE.contains(&k.as_str()), caller_json, v.as_str())
                {
                    return (s.len() as u64).div_ceil(4);
                }
                counter.count_text(k)
                    + u64::from(framing.per_key)
                    + count_value(
                        counter,
                        framing,
                        v,
                        caller_json || CALLER_JSON.contains(&k.as_str()),
                    )
            })
            .sum(),
    }
}

/// Zero-dependency vocabulary-injected greedy byte-pair encoding [`TokenCounter`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BpeCounter {
    pub vocab: std::collections::BTreeMap<String, u32>,
}

impl BpeCounter {
    /// Creates a [`BpeCounter`] from a merge table mapping concatenated token pairs to rank.
    pub fn new(vocab: std::collections::BTreeMap<String, u32>) -> Self {
        Self { vocab }
    }

    /// Counts tokens by greedily merging the lowest-rank adjacent pair present in `vocab`
    /// using an $O(N \log N)$ doubly-linked list and min-heap with lazy staleness checks.
    pub fn count_tokens(&self, text: &str) -> u64 {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let mut pieces: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        let n = pieces.len();
        if n <= 1 || self.vocab.is_empty() {
            return n as u64;
        }
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<Option<usize>> = (0..n)
            .map(|i| if i + 1 < n { Some(i + 1) } else { None })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
        let mut scratch = String::new();

        let pair_rank = |a: &str, b: &str, buf: &mut String| -> Option<u32> {
            buf.clear();
            buf.reserve(a.len() + b.len());
            buf.push_str(a);
            buf.push_str(b);
            self.vocab.get(buf).copied()
        };

        for i in 0..n - 1 {
            if let Some(rank) = pair_rank(&pieces[i], &pieces[i + 1], &mut scratch) {
                heap.push(Reverse((rank, i)));
            }
        }

        let mut count = n as u64;
        while let Some(Reverse((rank, i))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let Some(j) = next[i] else {
                continue;
            };
            if !alive[j] {
                continue;
            }
            if pair_rank(&pieces[i], &pieces[j], &mut scratch) != Some(rank) {
                continue;
            }
            let right = std::mem::take(&mut pieces[j]);
            pieces[i].push_str(&right);
            alive[j] = false;
            let nj = next[j];
            next[i] = nj;
            if let Some(nj_idx) = nj {
                prev[nj_idx] = Some(i);
            }
            count -= 1;

            if let Some(p_idx) = prev[i] {
                if alive[p_idx] {
                    if let Some(r) = pair_rank(&pieces[p_idx], &pieces[i], &mut scratch) {
                        heap.push(Reverse((r, p_idx)));
                    }
                }
            }
            if let Some(n_idx) = next[i] {
                if alive[n_idx] {
                    if let Some(r) = pair_rank(&pieces[i], &pieces[n_idx], &mut scratch) {
                        heap.push(Reverse((r, i)));
                    }
                }
            }
        }
        count
    }
}

impl TokenCounter for BpeCounter {
    fn count_text(&self, text: &str) -> u64 {
        self.count_tokens(text)
    }

    fn name(&self) -> &str {
        "bpe"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(profile: TokenizerProfile, text: &str) -> u64 {
        HeuristicCounter::new(profile).count_text(text)
    }

    #[test]
    fn english_prose_is_about_one_token_per_word() {
        // o200k: 10 tokens.
        let s = "The quick brown fox jumps over the lazy dog.";
        let n = count(TokenizerProfile::OpenAi, s);
        assert!((10..=12).contains(&n), "{n}");
        assert!(count(TokenizerProfile::Anthropic, s) >= n);
    }

    #[test]
    fn long_words_and_identifiers_split() {
        let c = HeuristicCounter::new(TokenizerProfile::OpenAi);
        assert_eq!(c.count_text("a"), 2); // 1 token, rounded up by the margin
        assert!(c.count_text("internationalization") >= 3);
        assert!(c.count_text("parseHttpRequestHeaders") >= 4);
    }

    #[test]
    fn digits_follow_the_family() {
        let n = "1234567890";
        // o200k groups digits by three; Gemini splits each digit.
        assert!(count(TokenizerProfile::OpenAi, n) <= 5);
        assert!(count(TokenizerProfile::Gemini, n) >= 10);
    }

    #[test]
    fn escaped_json_costs_more_per_byte_than_prose() {
        let prose = "The deployment finished and every check passed without errors today.";
        let json = r#"{"a":"&lt;b&gt;","c":[1,2,3],"d":{"e":"f&amp;g"}}"#;
        let c = HeuristicCounter::new(TokenizerProfile::OpenAi);
        let per_kb = |s: &str| c.count_text(s) * 1000 / s.len() as u64;
        assert!(
            per_kb(json) > 2 * per_kb(prose),
            "{} vs {}",
            per_kb(json),
            per_kb(prose)
        );
        // bytes/4 undercounts the JSON.
        assert!(c.count_text(json) > ByteRatioCounter::default().count_text(json));
    }

    #[test]
    fn cjk_counts_per_character() {
        let s = "数据压缩算法的性能比较";
        assert!(count(TokenizerProfile::OpenAi, s) >= 11);
        assert!(count(TokenizerProfile::Anthropic, s) > count(TokenizerProfile::OpenAi, s));
    }

    #[test]
    fn conservative_is_an_upper_bound() {
        let samples = [
            "Hello, world!",
            "fn main() {\n    println!(\"{}\", 42);\n}\n",
            r#"{"tool":"search","args":{"q":"rust &amp; wasm","limit":10}}"#,
            "Привет, как дела? Ça va très bien. 数据 🚀🚀",
            "a3f9c2e1b07d4f6a8e2c9b1d3f5a7c9e0b2d4f6a8c0e2a4c6e8f0a2b4c6d8e0f",
        ];
        for s in samples {
            let cons = count(TokenizerProfile::Conservative, s);
            for p in [
                TokenizerProfile::OpenAi,
                TokenizerProfile::Anthropic,
                TokenizerProfile::Gemini,
            ] {
                assert!(cons >= count(p, s), "{p:?} {s:?}");
            }
        }
    }

    #[test]
    fn empty_text_is_free() {
        assert_eq!(count(TokenizerProfile::Conservative, ""), 0);
    }

    #[test]
    fn scaled_counter_and_calibration() {
        let base: Arc<dyn TokenCounter> = Arc::new(HeuristicCounter::new(TokenizerProfile::OpenAi));
        let s = "Calibrate me against the usage the provider reports back.";
        let est = base.count_text(s);
        let k = calibration_permille(est, est * 3 / 2);
        let scaled = ScaledCounter::new(base, k);
        assert!(scaled.count_text(s) >= est * 3 / 2);
    }

    #[test]
    fn wire_body_skips_config_and_charges_framing() {
        let c = HeuristicCounter::new(TokenizerProfile::Anthropic);
        let f = WireFraming::for_provider(ProviderTarget::Anthropic);
        let base = br#"{"model":"claude-opus-5-5","max_tokens":4096,"messages":[{"role":"user","content":"hi"}]}"#;
        let with_tool = br#"{"model":"claude-opus-5-5","max_tokens":4096,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"t","description":"d","input_schema":{"type":"object"}}]}"#;
        let a = count_wire_body(&c, &f, base);
        let b = count_wire_body(&c, &f, with_tool);
        assert!(a < 40, "{a}");
        assert!(b >= a + 350, "{a} {b}");
        // A model name change does not change the count.
        let other = br#"{"model":"claude-haiku-5-5-very-long-name","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(a, count_wire_body(&c, &f, other));
    }

    #[test]
    fn wire_body_counts_decoded_strings_not_json_escapes() {
        let c = HeuristicCounter::new(TokenizerProfile::OpenAi);
        let f = WireFraming::for_provider(ProviderTarget::OpenAI);
        let plain = br#"{"messages":[{"role":"user","content":"line one line two"}]}"#;
        let escaped = br#"{"messages":[{"role":"user","content":"line one\nline two"}]}"#;
        let diff = count_wire_body(&c, &f, escaped) as i64 - count_wire_body(&c, &f, plain) as i64;
        assert!(diff.abs() <= 2, "{diff}");
    }
}

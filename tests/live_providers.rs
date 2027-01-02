//! Sends real requests to OpenAI, Anthropic and Gemini. **This costs money**, so every test
//! is `#[ignore]`d and also needs `CTX_IR_LIVE=1`; `cargo test` and CI never run them.
//!
//! ```bash
//! CTX_IR_LIVE=1 cargo test --test live_providers -- --ignored --nocapture --test-threads=1
//! CTX_IR_LIVE=1 cargo test --test live_providers gemini:: -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Keys come from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` (or
//! `GOOGLE_API_KEY`). A test whose key is missing fails, so a pass always means the
//! provider answered. See `docs/LIVE_TESTS.md` for the other settings.
//!
//! Requests go through the `curl` command, so the crate needs no HTTP dependency. The key
//! is given to curl on stdin: it is never in an argument, a file or the output.

use ctx_ir::{
    builder::ContextBuilder,
    l0::{ProviderTarget, SecurityLabel, TurnPartRole},
    reasoning::{Reasoning, ReasoningEffort},
    response::{ModelResponse, StopReason, ToolOutput},
    FramingAwareOracle, L3WireArtifact, Session,
};
use serde_json::{json, Value};
use std::{
    io::Write,
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

// ----- Settings and spend ------------------------------------------------------------------

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Billed so far in this process, in millionths of a dollar.
static SPENT: AtomicU64 = AtomicU64::new(0);

/// Dollars per million tokens: input, cached input, cache write, output (2026-12-23).
fn prices(model: &str) -> [f64; 4] {
    match model {
        "claude-sonnet-5-6" => [2.0, 0.10, 2.5, 10.0],
        "gpt-6-luna" => [0.10, 0.01, 0.125, 0.50],
        "gpt-5.6-luna" => [0.20, 0.02, 0.25, 1.20],
        "gemini-3.6-flash" | "gemini-3.8-flash" => [0.75, 0.075, 0.75, 3.75],
        // High on purpose, so that the spending cap still holds for a model not listed.
        _ => [10.0, 10.0, 12.5, 50.0],
    }
}

fn check_spend() {
    let cap: f64 = setting("CTX_IR_LIVE_MAX_USD").map_or(2.0, |v| v.parse().expect("a number"));
    let spent = SPENT.load(Ordering::SeqCst) as f64 / 1e6;
    assert!(
        spent < cap,
        "stopped at ${spent:.3}: the cap is ${cap} (CTX_IR_LIVE_MAX_USD)"
    );
}

fn record_spend(model: &str, r: &ModelResponse) -> f64 {
    let u = r.usage.expect("the provider reported no usage");
    let [input, cached, write, output] = prices(model);
    let plain = u
        .input_tokens
        .saturating_sub(u.cached_input_tokens + u.cache_write_tokens);
    let micros = plain as f64 * input
        + u.cached_input_tokens as f64 * cached
        + u.cache_write_tokens as f64 * write
        + u.output_tokens as f64 * output;
    SPENT.fetch_add(micros.ceil() as u64, Ordering::SeqCst);
    micros / 1e6
}

// ----- Providers ---------------------------------------------------------------------------

#[derive(Clone)]
struct Live {
    provider: ProviderTarget,
    model: String,
    key: String,
}

impl Live {
    fn new(provider: ProviderTarget) -> Self {
        assert_eq!(
            setting("CTX_IR_LIVE").as_deref(),
            Some("1"),
            "live tests cost money; set CTX_IR_LIVE=1 to run them"
        );
        let (model_var, model, key_vars): (_, _, &[&str]) = match provider {
            ProviderTarget::Anthropic => (
                "CTX_IR_LIVE_ANTHROPIC_MODEL",
                "claude-sonnet-5-6",
                &["ANTHROPIC_API_KEY"],
            ),
            ProviderTarget::Gemini => (
                "CTX_IR_LIVE_GEMINI_MODEL",
                "gemini-3.6-flash",
                &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            ),
            _ => (
                "CTX_IR_LIVE_OPENAI_MODEL",
                "gpt-6-luna",
                &["OPENAI_API_KEY"],
            ),
        };
        let key = key_vars
            .iter()
            .find_map(|k| setting(k))
            .unwrap_or_else(|| panic!("{} is not set", key_vars.join(" or ")));
        assert!(
            key.bytes()
                .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\'),
            "the API key has characters that cannot go in a header"
        );
        Self {
            provider,
            model: setting(model_var).unwrap_or_else(|| model.into()),
            key,
        }
    }

    fn builder(&self, stream: bool) -> ContextBuilder {
        let b = ContextBuilder::new(self.provider, &self.model)
            .tenant("ctx-ir-live-tests")
            .max_output_tokens(2_000);
        match (self.provider, stream) {
            // Gemini streams from another URL instead.
            (_, false) | (ProviderTarget::Gemini, true) => b,
            (ProviderTarget::OpenAI, true) => b
                .extra_param("stream", json!(true))
                .extra_param("stream_options", json!({"include_usage": true})),
            (_, true) => b.extra_param("stream", json!(true)),
        }
    }

    /// Sends `body` as it is and returns the HTTP status and the reply's bytes.
    fn post(&self, body: &[u8], stream: bool) -> (u16, Vec<u8>) {
        check_spend();
        let url = match self.provider {
            ProviderTarget::Anthropic => "https://api.anthropic.com/v1/messages".to_string(),
            ProviderTarget::OpenAI => "https://api.openai.com/v1/chat/completions".to_string(),
            ProviderTarget::OpenAiResponses => "https://api.openai.com/v1/responses".to_string(),
            ProviderTarget::Gemini => format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{}:{}",
                self.model,
                if stream {
                    "streamGenerateContent?alt=sse"
                } else {
                    "generateContent"
                }
            ),
            other => panic!("no live endpoint for {other:?}"),
        };
        let auth = match self.provider {
            ProviderTarget::Anthropic => format!(
                "header = \"x-api-key: {}\"\nheader = \"anthropic-version: 2023-06-01\"\n",
                self.key
            ),
            ProviderTarget::Gemini => format!("header = \"x-goog-api-key: {}\"\n", self.key),
            _ => format!("header = \"Authorization: Bearer {}\"\n", self.key),
        };
        // The body holds only this file's made-up prompts and what the model said to them.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "live-{}-{}.json",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::write(&path, body).unwrap();
        // `-q` first: a ~/.curlrc could turn on tracing, which would print the key.
        let mut curl = Command::new("curl")
            .args(["-q", "-sS", "--max-time", "300", "-K", "-"])
            .args(["-H", "content-type: application/json"])
            .args(["-w", "\n%{http_code}", "--data-binary"])
            .arg(format!("@{}", path.display()))
            .arg(url)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the live tests need the curl command");
        let mut stdin = curl.stdin.take().unwrap();
        stdin.write_all(auth.as_bytes()).unwrap();
        drop(stdin);
        let out = curl.wait_with_output().unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "curl failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let split = out.stdout.iter().rposition(|b| *b == b'\n').unwrap();
        let status = std::str::from_utf8(&out.stdout[split + 1..]).unwrap();
        (status.parse().unwrap(), out.stdout[..split].to_vec())
    }

    /// An error body that is safe to print. Providers may echo part of a rejected key.
    fn describe(&self, status: u16, body: &[u8]) -> String {
        if matches!(status, 401 | 403) {
            return format!("HTTP {status}: the provider refused the API key");
        }
        let text = String::from_utf8_lossy(body).replace(&self.key, "[key]");
        format!(
            "HTTP {status}: {}",
            text.chars().take(1_500).collect::<String>()
        )
    }

    /// Sends a body, retrying while the provider is overloaded.
    fn post_until_ok(&self, body: &[u8], stream: bool) -> Vec<u8> {
        let mut wait = 2;
        loop {
            let (status, bytes) = self.post(body, stream);
            if status == 200 {
                return bytes;
            }
            let error = self.describe(status, &bytes);
            assert!(matches!(status, 429 | 500..=599) && wait <= 16, "{error}");
            eprintln!("  retrying in {wait}s after HTTP {status}");
            std::thread::sleep(std::time::Duration::from_secs(wait));
            wait *= 2;
        }
    }

    /// Sends a request, retrying while the provider is overloaded, and parses the reply.
    fn send(&self, session: &Oracled, request: &L3WireArtifact, stream: bool) -> ModelResponse {
        let bytes = self.post_until_ok(&request.wire_body, stream);
        let context = session.response_context();
        let reply = if stream {
            let mut parser = context.stream();
            for piece in bytes.chunks(17) {
                parser.push(piece).unwrap();
            }
            parser.finish()
        } else {
            context.parse(&serde_json::from_slice(&bytes).unwrap())
        };
        reply.unwrap_or_else(|e| panic!("{e}\n{}", self.describe(200, &bytes)))
    }

    /// Sends a request, records its cost and prints the estimate next to the bill.
    fn step(
        &self,
        what: &str,
        session: &Oracled,
        request: &L3WireArtifact,
        estimated: u32,
        stream: bool,
    ) -> ModelResponse {
        let reply = self.send(session, request, stream);
        let cost = record_spend(&self.model, &reply);
        let u = reply.usage.unwrap();
        println!(
            "{what} [{:?} {}{}]: estimated {estimated}, billed {} in ({} cached, {} written), \
             {} out ({} reasoning), {:?}, ${cost:.5}, ${:.4} so far",
            self.provider,
            self.model,
            if stream { ", streamed" } else { "" },
            u.input_tokens,
            u.cached_input_tokens,
            u.cache_write_tokens,
            u.output_tokens,
            u.reasoning_tokens,
            reply.stop_reason,
            SPENT.load(Ordering::SeqCst) as f64 / 1e6,
        );
        assert!(u.input_tokens > 0 && u.output_tokens > 0, "{u:?}");
        // The budget relies on the estimate not falling short.
        assert!(
            u64::from(estimated) >= u.input_tokens,
            "estimated {estimated} tokens, billed {}",
            u.input_tokens
        );
        reply
    }
}

type Oracled = Session<FramingAwareOracle>;

/// Compiles the first request. Also returns its estimated size.
fn start(builder: ContextBuilder) -> (Oracled, L3WireArtifact, u32) {
    let input = builder.build().unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (session, request, receipt) = Session::start(&input, oracle).unwrap();
    (session, request, receipt.measured_wire_tokens)
}

fn render(session: &mut Oracled) -> (L3WireArtifact, u32) {
    let (request, receipt) = session.render().unwrap();
    (request, receipt.measured_wire_tokens)
}

/// Differs in every run, so nothing is in the provider's cache beforehand.
fn salt() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    format!("run {}", now.as_nanos())
}

// ----- The made-up task --------------------------------------------------------------------

/// Three parts that point to each other. The stocks add up to 48.
fn lookup(id: &str) -> Value {
    match id {
        "A7" => json!({"stock": 17, "next": "B2"}),
        "B2" => json!({"stock": 26, "next": "C9"}),
        "C9" => json!({"stock": 5, "next": null}),
        _ => json!({"error": "no such part"}),
    }
}

fn with_tool(builder: ContextBuilder) -> ContextBuilder {
    builder
        .system(
            "sys",
            "You are a stock clerk. Look parts up; never guess a stock.",
        )
        .tool(
            "lookup_part",
            "Returns the stock of one part and the ID of the next part in its chain.",
            json!({
                "type": "object",
                "properties": {"id": {"type": "string", "description": "Part ID, such as A7"}},
                "required": ["id"]
            }),
        )
}

const FOLLOW_CHAIN: &str = "Start at part A7 and follow `next` until it is null, one lookup \
    at a time. Then reply with three times the sum of all the stocks, as a number.";

/// The same task, with a sum that makes a model think before its first call.
const THINK_AND_FOLLOW_CHAIN: &str = "Take the remainder of 7919 * 6131 divided by 3. Work it out \
    carefully first: 0 means part C9, 1 means part A7, 2 means part B2. Start at that part \
    and follow `next` until it is null, one lookup at a time. Then reply with three times the sum of all the stocks, as a number.";

fn run_tools(reply: &ModelResponse) -> Vec<ToolOutput> {
    reply
        .tool_calls()
        .map(|c| ToolOutput::new(c.call_id, lookup(c.arguments["id"].as_str().unwrap_or(""))))
        .collect()
}

/// What must be in the next request for each piece of reasoning the provider gave us to
/// send back: a signature, or an item's encrypted content.
fn reasoning_state(reply: &ModelResponse) -> Vec<String> {
    let mut out = Vec::new();
    for part in &reply.parts {
        let TurnPartRole::AssistantReasoning { signature, .. } = &part.role else {
            continue;
        };
        let atom = serde_json::to_value(&part.atom).unwrap();
        let item = find_string(&atom, &["encrypted_content", "thoughtSignature"]);
        out.extend(signature.clone().filter(|s| s.len() > 40).or(item));
    }
    out
}

fn find_string(v: &Value, keys: &[&str]) -> Option<String> {
    match v {
        Value::Object(m) => keys
            .iter()
            .find_map(|k| m.get(*k)?.as_str().map(str::to_string))
            .or_else(|| m.values().find_map(|v| find_string(v, keys))),
        Value::Array(a) => a.iter().find_map(|v| find_string(v, keys)),
        _ => None,
    }
}

/// `effort`, except in Chat Completions: there OpenAI's reasoning models refuse tools
/// unless reasoning is off.
fn effort_with_tools(live: &Live, effort: ReasoningEffort) -> Reasoning {
    if live.provider == ProviderTarget::OpenAI {
        Reasoning::Off
    } else {
        Reasoning::Effort(effort)
    }
}

/// Runs the chain task to its answer, and checks that all reasoning goes back each time.
fn tool_loop(live: &Live, stream: bool) {
    let task = if live.provider == ProviderTarget::OpenAI {
        FOLLOW_CHAIN // reasoning is off
    } else {
        THINK_AND_FOLLOW_CHAIN
    };
    let builder = with_tool(live.builder(stream))
        .reasoning_mode(effort_with_tools(live, ReasoningEffort::Medium))
        .user(task);
    let (mut session, mut request, mut estimated) = start(builder);
    let mut state = Vec::new();
    let mut calls = 0;
    for step in 1..=8 {
        let body = String::from_utf8(request.wire_body.clone()).unwrap();
        for s in &state {
            let quoted = serde_json::to_string(s).unwrap();
            assert!(body.contains(&quoted), "step {step} left out reasoning");
        }
        let sent_back = state.len();
        let what = format!("tool loop, step {step}");
        let reply = live.step(&what, &session, &request, estimated, stream);
        state.extend(reasoning_state(&reply));
        let outputs = run_tools(&reply);
        calls += outputs.len();
        session.append_response(&reply, &outputs).unwrap();
        if outputs.is_empty() {
            assert_eq!(reply.stop_reason, StopReason::EndTurn);
            assert!(reply.text().contains("144"), "{:?}", reply.text());
            assert_eq!(calls, 3);
            if live.provider != ProviderTarget::OpenAI {
                assert!(sent_back > 0, "the model called tools without thinking");
            }
            println!("  {sent_back} pieces of reasoning state went back");
            return;
        }
        assert_eq!(reply.stop_reason, StopReason::ToolUse);
        (request, estimated) = render(&mut session);
    }
    panic!("no answer after 8 steps");
}

/// Several calls in one reply, then their results in one request, then a new question.
fn parallel_calls(live: &Live) {
    let builder = with_tool(live.builder(false))
        .reasoning_mode(effort_with_tools(live, ReasoningEffort::Low))
        .user("Look up parts A7, B2 and C9 in parallel, in one step. Which has most stock?");
    let (mut session, request, estimated) = start(builder);
    let reply = live.step("parallel calls", &session, &request, estimated, false);
    let outputs = run_tools(&reply);
    println!("  {} calls in one reply", outputs.len());
    assert!(!outputs.is_empty());
    session.append_response(&reply, &outputs).unwrap();
    let (request, estimated) = render(&mut session);
    let reply = live.step("parallel results", &session, &request, estimated, false);
    if reply.stop_reason == StopReason::EndTurn {
        assert!(reply.text().contains("B2"), "{:?}", reply.text());
        session.append_response(&reply, &[]).unwrap();
        let next = session
            .next_turn()
            .user("And the least? Reply with its ID.")
            .build();
        session.append(next, vec![]).unwrap();
        let (request, estimated) = render(&mut session);
        live.step("next question", &session, &request, estimated, false);
    }
}

/// Every reasoning setting ctx-ir says the model takes must be accepted.
fn reasoning_settings(live: &Live) {
    let mut settings = vec![Reasoning::ProviderDefault, Reasoning::Budget(1_024)];
    let target = live.builder(false).user("x").build().unwrap().target_model;
    let caps = target.effective_capabilities();
    settings.extend(caps.effort_levels.iter().map(|l| Reasoning::Effort(*l)));
    if caps.can_disable_reasoning {
        settings.push(Reasoning::Off);
    }
    for setting in settings {
        let builder = live
            .builder(false)
            .system("sys", "Answer in one word.")
            .reasoning_mode(setting)
            .user("What colour is a ripe banana?");
        let (session, request, estimated) = start(builder);
        let reply = live.step(
            &format!("{setting:?}"),
            &session,
            &request,
            estimated,
            false,
        );
        assert!(reply.text().to_lowercase().contains("yellow"));
        if setting == Reasoning::Off {
            assert_eq!(reply.usage.unwrap().reasoning_tokens, 0);
        }
    }
}

/// A reply cut off by the output limit still parses, whole and streamed.
fn output_limit(live: &Live) {
    for stream in [false, true] {
        let mut builder = live.builder(stream);
        if live.provider == ProviderTarget::OpenAI {
            // With no text before the limit, Chat Completions answers with a 400.
            builder = builder.reasoning_mode(Reasoning::Off);
        }
        let builder = builder
            .max_output_tokens(64)
            .system("sys", "You are a storyteller.")
            .user("Tell me a story of about a thousand words.");
        let (session, request, estimated) = start(builder);
        let reply = live.step("output limit", &session, &request, estimated, stream);
        assert_eq!(reply.stop_reason, StopReason::MaxTokens);
        assert!(reply.usage.unwrap().output_tokens <= 64 + 16);
    }
}

/// Sends a long prefix twice and returns the cached tokens of the later requests.
fn cached_after_repeat(live: &Live) -> u64 {
    let rules: String = (1..=420)
        .map(|i| format!("Rule {i}: shelf {i} holds part number {}.\n", i * 7))
        .collect();
    let builder = live
        .builder(false)
        .system("rules", format!("{}\n{rules}", salt()))
        .reasoning_effort(ReasoningEffort::Low)
        .user("Which part number is on shelf 3? Reply with the number.");
    let (mut session, request, estimated) = start(builder);
    let reply = live.step("cache, first", &session, &request, estimated, false);
    assert!(reply.text().contains("21"), "{:?}", reply.text());
    assert_eq!(reply.usage.unwrap().cached_input_tokens, 0);
    session.append_response(&reply, &[]).unwrap();
    let mut best = 0;
    for shelf in [4, 5, 6] {
        // Caches are written shortly after the reply.
        std::thread::sleep(std::time::Duration::from_secs(3));
        let next = session
            .next_turn()
            .user(format!("And on shelf {shelf}?"))
            .build();
        session.append(next, vec![]).unwrap();
        let (request, estimated) = render(&mut session);
        let reply = live.step("cache, again", &session, &request, estimated, false);
        best = best.max(reply.usage.unwrap().cached_input_tokens);
        if best > 0 {
            break;
        }
        session.append_response(&reply, &[]).unwrap();
    }
    best
}

// ----- ctx-ir against a careful handwritten prompt -----------------------------------------

/// One user message per chain, each with the answer it must lead to.
const CHAINS: [(&str, &str); 3] = [("A7", "144"), ("B2", "93"), ("C9", "15")];

#[derive(Default)]
struct Tally {
    requests: u64,
    input: u64,
    cached: u64,
    written: u64,
    solved: usize,
    usd: f64,
}

impl Tally {
    fn add(&mut self, live: &Live, reply: &ModelResponse) {
        let usage = reply.usage.expect("the provider reported no usage");
        self.requests += 1;
        self.input += usage.input_tokens;
        self.cached += usage.cached_input_tokens;
        self.written += usage.cache_write_tokens;
        self.usd += record_spend(&live.model, reply);
    }

    fn print(&self, name: &str, tasks: usize) {
        println!(
            "{name:<28} {}/{tasks} solved, {} requests, {} input tokens, {} cached ({:.1}%), {} written, ${:.4}",
            self.solved,
            self.requests,
            self.input,
            self.cached,
            100.0 * self.cached as f64 / self.input as f64,
            self.written,
            self.usd,
        );
    }
}

/// The clock goes in the newest message, where a careful author puts it.
fn chain_question(round: u32, n: usize) -> String {
    format!(
        "Current time: 2027-01-01T1{round}:{n:02}:00Z\nStart at part {} and follow `next` until \
         it is null, one lookup at a time. Look every part up again, even if you saw it \
         before. Then reply with three times the sum of all the stocks, as a number only.",
        CHAINS[n].0
    )
}

fn has_number(text: &str, number: &str) -> bool {
    text.split(|c: char| !c.is_ascii_digit())
        .any(|word| word == number)
}

fn comparison_rules() -> String {
    let rules: String = (1..=240)
        .map(|i| format!("Rule {i}: shelf {i} holds part number {}.\n", i * 7))
        .collect();
    format!("{}\n{rules}", salt())
}

/// Claude Sonnet 5.6 cannot turn reasoning off, so it gets its lowest level.
fn comparison_builder(live: &Live, rules: &str, round: u32) -> ContextBuilder {
    with_tool(live.builder(false))
        .system("rules", rules)
        .reasoning_mode(effort_with_tools(live, ReasoningEffort::Low))
        .user(chain_question(round, 0))
}

fn run_ctx_ir(live: &Live, round: u32, tally: &mut Tally) {
    let builder = comparison_builder(live, &comparison_rules(), round);
    let (mut session, mut request, _) = start(builder);
    for (n, (_, answer)) in CHAINS.iter().enumerate() {
        if n > 0 {
            let next = session.next_turn().user(chain_question(round, n)).build();
            session.append(next, vec![]).unwrap();
            request = render(&mut session).0;
        }
        for _ in 0..8 {
            let reply = live.send(&session, &request, false);
            tally.add(live, &reply);
            let outputs = run_tools(&reply);
            session.append_response(&reply, &outputs).unwrap();
            if outputs.is_empty() {
                tally.solved += usize::from(has_number(&reply.text(), answer));
                break;
            }
            request = render(&mut session).0;
        }
    }
}

/// The same conversation as plain provider JSON, appended in order and with the provider's
/// recommended cache settings. Model settings are copied from a ctx-ir request so that only
/// the prompt differs.
fn run_handwritten(live: &Live, round: u32, tally: &mut Tally) {
    let anthropic = live.provider == ProviderTarget::Anthropic;
    let rules = comparison_rules();
    let (session, request, _) = start(comparison_builder(live, &rules, round));
    let mut body: Value = serde_json::from_slice(&request.wire_body).unwrap();
    let description = "Returns the stock of one part and the ID of the next part in its chain.";
    let schema = json!({
        "type": "object",
        "properties": {"id": {"type": "string", "description": "Part ID, such as A7"}},
        "required": ["id"]
    });
    let system = format!("You are a stock clerk. Look parts up; never guess a stock.\n\n{rules}");
    let mut messages = Vec::new();
    if anthropic {
        // One breakpoint after the system prompt, and one that follows the newest message.
        let cache = json!({"type": "ephemeral"});
        body["cache_control"] = cache.clone();
        body["system"] = json!([{"type": "text", "text": system, "cache_control": cache}]);
        body["tools"] = json!([{"name": "lookup_part", "description": description,
            "input_schema": schema}]);
    } else {
        body["prompt_cache_key"] = json!(rules.lines().next().unwrap());
        body["tools"] = json!([{"type": "function", "function": {"name": "lookup_part",
            "description": description, "parameters": schema}}]);
        messages.push(json!({"role": "system", "content": system}));
    }
    for (n, (_, answer)) in CHAINS.iter().enumerate() {
        messages.push(json!({"role": "user", "content": chain_question(round, n)}));
        for _ in 0..8 {
            body["messages"] = json!(messages);
            let bytes = live.post_until_ok(&serde_json::to_vec(&body).unwrap(), false);
            let raw: Value = serde_json::from_slice(&bytes).unwrap();
            let reply = session.response_context().parse(&raw).unwrap();
            tally.add(live, &reply);
            // The model's own message goes back as it came, thinking included.
            messages.push(if anthropic {
                json!({"role": "assistant", "content": raw["content"]})
            } else {
                let message = &raw["choices"][0]["message"];
                let mut back = json!({"role": "assistant", "content": message["content"]});
                if let Some(calls) = message.get("tool_calls") {
                    back["tool_calls"] = calls.clone();
                }
                back
            });
            let results: Vec<(&str, String)> = reply
                .tool_calls()
                .map(|c| {
                    let part = lookup(c.arguments["id"].as_str().unwrap_or(""));
                    (c.call_id, part.to_string())
                })
                .collect();
            if results.is_empty() {
                tally.solved += usize::from(has_number(&reply.text(), answer));
                break;
            }
            if anthropic {
                let blocks: Vec<Value> = results
                    .iter()
                    .map(|(id, part)| {
                        json!({"type": "tool_result", "tool_use_id": id, "content": part})
                    })
                    .collect();
                messages.push(json!({"role": "user", "content": blocks}));
            } else {
                messages.extend(results.iter().map(
                    |(id, part)| json!({"role": "tool", "tool_call_id": id, "content": part}),
                ));
            }
        }
    }
}

/// Reports billed cache reads and solved tasks; see `docs/BENCHMARKS.md`. It asserts no
/// winner, because caching and answers vary between runs.
fn compare_with_handwritten(live: &Live) {
    let rounds: u32 = setting("CTX_IR_LIVE_ROUNDS").map_or(3, |v| v.parse().expect("a number"));
    assert!(
        (1..=9).contains(&rounds),
        "CTX_IR_LIVE_ROUNDS must be 1 to 9"
    );
    let (mut handwritten, mut ctx_ir) = (Tally::default(), Tally::default());
    for round in 0..rounds {
        // Alternate who goes first.
        if round % 2 == 0 {
            run_handwritten(live, round, &mut handwritten);
            run_ctx_ir(live, round, &mut ctx_ir);
        } else {
            run_ctx_ir(live, round, &mut ctx_ir);
            run_handwritten(live, round, &mut handwritten);
        }
    }
    let tasks = rounds as usize * CHAINS.len();
    println!("model {}, {rounds} rounds", live.model);
    handwritten.print("careful handwritten prompt", tasks);
    ctx_ir.print("ctx-ir", tasks);
}

mod openai_chat {
    use super::*;

    fn live() -> Live {
        Live::new(ProviderTarget::OpenAI)
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn comparison_with_handwritten_prompt() {
        compare_with_handwritten(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_whole() {
        tool_loop(&live(), false);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_streamed() {
        tool_loop(&live(), true);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn parallel_calls() {
        super::parallel_calls(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn reasoning_settings() {
        super::reasoning_settings(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn output_limit() {
        super::output_limit(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn repeated_prefix_is_cached() {
        assert!(cached_after_repeat(&live()) > 0);
    }
}

mod openai_responses {
    use super::*;

    fn live() -> Live {
        Live::new(ProviderTarget::OpenAiResponses)
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_whole() {
        tool_loop(&live(), false);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_streamed() {
        tool_loop(&live(), true);
    }

    /// `docs/ADOPTING.md` says encrypted reasoning comes back whether or not OpenAI
    /// stores the reply.
    #[test]
    #[ignore = "sends paid requests"]
    fn reasoning_is_encrypted_with_and_without_storage() {
        let live = live();
        for store in [None, Some(false)] {
            let mut builder = with_tool(live.builder(false))
                .reasoning_effort(ReasoningEffort::High)
                .user(
                    "One of the parts A7, B2 and C9 is the answer. Take the remainder of \
                     7919 * 6131 divided by 3: 0 means A7, 1 means B2, 2 means C9. Work it \
                     out first, then look up only that part.",
                );
            if let Some(store) = store {
                builder = builder.extra_param("store", json!(store));
            }
            let (session, request, estimated) = start(builder);
            let what = format!("store {store:?}");
            let reply = live.step(&what, &session, &request, estimated, false);
            assert!(!reasoning_state(&reply).is_empty(), "store {store:?}");
        }
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn parallel_calls() {
        super::parallel_calls(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn reasoning_settings() {
        super::reasoning_settings(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn output_limit() {
        super::output_limit(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn repeated_prefix_is_cached() {
        assert!(cached_after_repeat(&live()) > 0);
    }
}

mod anthropic {
    use super::*;

    fn live() -> Live {
        Live::new(ProviderTarget::Anthropic)
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn comparison_with_handwritten_prompt() {
        compare_with_handwritten(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_whole() {
        tool_loop(&live(), false);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_streamed() {
        tool_loop(&live(), true);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn parallel_calls() {
        super::parallel_calls(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn reasoning_settings() {
        super::reasoning_settings(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn output_limit() {
        super::output_limit(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn repeated_prefix_is_cached() {
        assert!(cached_after_repeat(&live()) > 0);
    }

    /// Compacts in the middle of a tool loop. The kept turn's thinking is bound to the
    /// history the summary replaced, so ctx-ir has to leave it out.
    #[test]
    #[ignore = "sends paid requests"]
    fn request_after_compaction() {
        let live = live();
        let builder = with_tool(live.builder(false))
            .reasoning_effort(ReasoningEffort::High)
            .user("Hello! What can you do? One sentence.");
        let (mut session, request, estimated) = start(builder);
        let reply = live.step("before compaction", &session, &request, estimated, false);
        session.append_response(&reply, &[]).unwrap();
        let question = session.next_turn().user(THINK_AND_FOLLOW_CHAIN).build();
        session.append(question, vec![]).unwrap();

        // Go on until the open loop holds thinking.
        let thinking = loop {
            let (request, estimated) = render(&mut session);
            let reply = live.step("open tool loop", &session, &request, estimated, false);
            let outputs = run_tools(&reply);
            assert!(!outputs.is_empty(), "the model answered without thinking");
            session.append_response(&reply, &outputs).unwrap();
            if let Some(signature) = reasoning_state(&reply).pop() {
                break signature;
            }
        };
        let (before, _) = render(&mut session);
        assert!(String::from_utf8_lossy(&before.wire_body).contains(&thinking));

        // The greeting and its answer become a summary.
        let none = SecurityLabel::bottom();
        session
            .compact(2, "summary", "The user said hello.", &none, vec![])
            .unwrap();
        let (after, estimated) = render(&mut session);
        assert!(!String::from_utf8_lossy(&after.wire_body).contains(&thinking));
        let reply = live.step("after compaction", &session, &after, estimated, false);
        session.append_response(&reply, &run_tools(&reply)).unwrap();

        // The control: the same request with the thinking left in is refused, on the
        // models that always check.
        let before: Value = serde_json::from_slice(&before.wire_body).unwrap();
        let mut unsafe_body: Value = serde_json::from_slice(&after.wire_body).unwrap();
        let kept = |m: &&Value| m.to_string().contains(&thinking);
        let with_thinking = before["messages"].as_array().unwrap().iter().find(kept);
        let messages = unsafe_body["messages"].as_array_mut().unwrap();
        let at = messages
            .iter()
            .rposition(|m| m["role"] == "assistant")
            .unwrap();
        messages[at] = with_thinking.unwrap().clone();
        let (status, body) = live.post(unsafe_body.to_string().as_bytes(), false);
        println!("  thinking kept across a summary: HTTP {status}");
        if live.model.ends_with("-5-6") {
            assert_eq!(status, 400);
            let error = live.describe(status, &body);
            assert!(error.contains("different conversation"), "{error}");
        }
    }
}

mod gemini {
    use super::*;

    fn live() -> Live {
        Live::new(ProviderTarget::Gemini)
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_whole() {
        tool_loop(&live(), false);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn tool_loop_streamed() {
        tool_loop(&live(), true);
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn parallel_calls() {
        super::parallel_calls(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn reasoning_settings() {
        super::reasoning_settings(&live());
    }

    #[test]
    #[ignore = "sends paid requests"]
    fn output_limit() {
        super::output_limit(&live());
    }

    /// Google does not promise implicit cache hits, so a miss is only reported.
    #[test]
    #[ignore = "sends paid requests"]
    fn repeated_prefix_is_cached() {
        if cached_after_repeat(&live()) == 0 {
            println!("  no implicit cache hit in three requests");
        }
    }

    /// A call that Gemini did not make has no signature. The stand-in ctx-ir writes is
    /// accepted, and the same request without it is refused.
    #[test]
    #[ignore = "sends paid requests"]
    fn call_without_a_signature() {
        let live = live();
        let builder = with_tool(live.builder(false))
            .user("What is the stock of part C9?")
            .tool_call("call_1", "lookup_part", json!({"id": "C9"}))
            .tool_result("call_1", "lookup_part", lookup("C9"), false);
        let (session, request, estimated) = start(builder);
        let reply = live.step("stand-in signature", &session, &request, estimated, false);
        assert!(reply.text().contains('5'), "{:?}", reply.text());

        let mut bare: Value = serde_json::from_slice(&request.wire_body).unwrap();
        for content in bare["contents"].as_array_mut().unwrap() {
            for part in content["parts"].as_array_mut().unwrap() {
                part.as_object_mut().unwrap().remove("thoughtSignature");
            }
        }
        let (status, body) = live.post(bare.to_string().as_bytes(), false);
        assert_eq!(status, 400, "{}", live.describe(status, &body));
    }
}

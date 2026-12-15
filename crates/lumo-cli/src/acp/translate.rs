//! The engine's [`Event`]s as ACP `session/update`s, and the session's mode and model as ACP
//! config options. No I/O: the server sends what this returns.

use std::path::{Path, PathBuf};

use lumo_core::{Event, Mode, ToolCallView};
use lumo_llm::ModelInfo;
use lumo_tools::{Detail, Effect, ToolOutput};
use serde_json::{Value, json};

/// Tool output shown in the client is cut at this many bytes; the model still gets all of it.
/// A long build log is unreadable in a tool card anyway, and every byte goes over the pipe.
const MAX_SHOWN: usize = 64 * 1024;

pub struct Translator {
    root: PathBuf,
    pub mode: Mode,
    pub model: String,
    pub models: Vec<ModelInfo>,
    pub terse: bool,
    pub privacy: bool,
    /// Tool calls the client has been told about that haven't finished, in order.
    open: Vec<String>,
    /// Tool calls replayed from history, for their ids.
    replayed: usize,
}

impl Translator {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            mode: Mode::default(),
            model: String::new(),
            models: vec![],
            terse: false,
            privacy: false,
            open: vec![],
            replayed: 0,
        }
    }

    /// The updates `ev` makes, each the `update` of a `session/update`.
    pub fn on(&mut self, ev: &Event) -> Vec<Value> {
        match ev {
            Event::Session { info } => {
                self.mode = info.mode;
                self.model.clone_from(&info.model);
                self.terse = info.terse;
                self.privacy = info.privacy_guard;
                info.name.iter().map(|n| title(Some(n))).collect()
            }
            Event::History { role, text } => match role.as_str() {
                "user" => vec![chunk("user_message_chunk", text)],
                "assistant" => vec![chunk("agent_message_chunk", text)],
                _ => vec![],
            },
            Event::HistoryTool {
                name,
                title,
                summary,
                is_error,
                files,
            } => {
                self.replayed += 1;
                let locations: Vec<Value> = files
                    .iter()
                    .map(|f| json!({ "path": self.abs(f) }))
                    .collect();
                vec![json!({
                    "sessionUpdate": "tool_call",
                    "toolCallId": format!("history-{}", self.replayed),
                    "title": if title.is_empty() { name } else { title },
                    "kind": kind(name, None),
                    "status": if *is_error { "failed" } else { "completed" },
                    "content": text_content(summary),
                    "locations": locations,
                })]
            }
            Event::Text { delta } => vec![chunk("agent_message_chunk", delta)],
            Event::Reasoning { delta } => vec![chunk("agent_thought_chunk", delta)],
            Event::ToolStreaming { id, name } if !self.open.contains(id) => {
                self.open.push(id.clone());
                vec![json!({
                    "sessionUpdate": "tool_call",
                    "toolCallId": id,
                    "title": name,
                    "kind": kind(name, None),
                    "status": "pending",
                })]
            }
            Event::ToolPending {
                call,
                preview,
                warning,
                ..
            } => {
                let content = self.pending_content(preview.as_ref(), warning.as_deref());
                vec![self.call(call, "pending", Some(content), None)]
            }
            Event::ToolStarted { call, .. } => vec![self.call(call, "in_progress", None, None)],
            Event::ToolProgress { id, text } if self.open.contains(id) => vec![json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": id,
                "content": text_content(text),
            })],
            Event::ToolFinished { call, output, .. } => {
                let status = if output.is_error {
                    "failed"
                } else {
                    "completed"
                };
                let raw = json!({ "summary": output.summary, "isError": output.is_error });
                let content = self.output_content(output);
                let update = self.call(call, status, Some(content), Some(raw));
                self.open.retain(|id| *id != call.id);
                vec![update]
            }
            Event::ToolDenied { call, reason } => {
                let update = self.call(call, "failed", Some(text_content(reason)), None);
                self.open.retain(|id| *id != call.id);
                vec![update]
            }
            Event::ModeChanged { mode } => {
                self.mode = *mode;
                vec![
                    json!({ "sessionUpdate": "current_mode_update", "currentModeId": mode.as_str() }),
                    self.config_update(),
                ]
            }
            Event::ModelChanged { model } => {
                self.model.clone_from(model);
                vec![self.config_update()]
            }
            Event::Models { models } => {
                self.models.clone_from(models);
                vec![self.config_update()]
            }
            Event::TerseChanged { terse } => {
                self.terse = *terse;
                vec![]
            }
            Event::PrivacyChanged { on } => {
                self.privacy = *on;
                vec![]
            }
            Event::Renamed { name } => vec![title(name.as_deref())],
            Event::Usage { usage } => match usage.prompt_tokens {
                Some(prompt) => {
                    let reported = (self.models.iter())
                        .find(|m| m.id == self.model)
                        .and_then(|m| m.context_length);
                    vec![json!({
                        "sessionUpdate": "usage_update",
                        "used": prompt + usage.completion_tokens.unwrap_or(0),
                        "size": lumo_core::compaction::window(reported),
                    })]
                }
                None => vec![],
            },
            Event::Compacted {
                trigger: lumo_core::CompactTrigger::Manual,
                tokens_before,
                tokens_after,
                ..
            } => vec![chunk(
                "agent_message_chunk",
                &format!(
                    "Compacted the conversation from about {tokens_before} to about \
                     {tokens_after} tokens."
                ),
            )],
            _ => vec![],
        }
    }

    /// Fail the tool calls still open, as a turn ends without finishing them (an interrupt
    /// while one waited for approval, say).
    pub fn close_open(&mut self, why: &str) -> Vec<Value> {
        std::mem::take(&mut self.open)
            .into_iter()
            .map(|id| {
                json!({
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": id,
                    "status": "failed",
                    "content": text_content(why),
                })
            })
            .collect()
    }

    /// The `toolCall` of a `session/request_permission` for `call`.
    pub fn permission_call(
        &self,
        call: &ToolCallView,
        preview: Option<&Detail>,
        warning: Option<&str>,
    ) -> Value {
        let mut v = self.call_fields(call);
        v["toolCallId"] = json!(call.id);
        v["status"] = json!("pending");
        v["content"] = Value::Array(self.pending_content(preview, warning));
        v
    }

    pub fn modes(&self) -> Value {
        json!({
            "currentModeId": self.mode.as_str(),
            "availableModes": Mode::ALL.iter().map(|m| json!({
                "id": m.as_str(),
                "name": mode_name(*m),
                "description": mode_description(*m),
            })).collect::<Vec<_>>(),
        })
    }

    pub fn config_options(&self) -> Value {
        let mut models: Vec<Value> = (self.models.iter())
            .map(|m| {
                let mut o = json!({ "value": m.id, "name": m.label() });
                if let Some(d) = &m.description {
                    o["description"] = json!(d);
                }
                o
            })
            .collect();
        if !self.models.iter().any(|m| m.id == self.model) {
            models.insert(0, json!({ "value": self.model, "name": self.model }));
        }
        json!([
            {
                "id": "mode",
                "name": "Mode",
                "description": "When Lumo asks before acting",
                "category": "mode",
                "type": "select",
                "currentValue": self.mode.as_str(),
                "options": Mode::ALL.iter().map(|m| json!({
                    "value": m.as_str(),
                    "name": mode_name(*m),
                    "description": mode_description(*m),
                })).collect::<Vec<_>>(),
            },
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": self.model,
                "options": models,
            },
        ])
    }

    fn config_update(&self) -> Value {
        json!({ "sessionUpdate": "config_option_update", "configOptions": self.config_options() })
    }

    /// `call` announced as a `tool_call` the first time it's seen, and as a `tool_call_update`
    /// after that.
    fn call(
        &mut self,
        call: &ToolCallView,
        status: &str,
        content: Option<Vec<Value>>,
        raw_output: Option<Value>,
    ) -> Value {
        let mut v = self.call_fields(call);
        let known = self.open.contains(&call.id);
        v["sessionUpdate"] = json!(if known {
            "tool_call_update"
        } else {
            "tool_call"
        });
        v["toolCallId"] = json!(call.id);
        v["status"] = json!(status);
        if let Some(c) = content {
            v["content"] = Value::Array(c);
        }
        if let Some(r) = raw_output {
            v["rawOutput"] = r;
        }
        if !known && matches!(status, "pending" | "in_progress") {
            self.open.push(call.id.clone());
        }
        v
    }

    fn call_fields(&self, call: &ToolCallView) -> Value {
        json!({
            // Hidden and control characters spelled out: the title says what runs.
            "title": lumo_tools::reveal(if call.title.is_empty() { &call.name } else { &call.title }),
            "kind": kind(&call.name, call.effect),
            "rawInput": call.args,
            "locations": self.locations(&call.args),
        })
    }

    /// The files a call's arguments name, so the client can follow along.
    fn locations(&self, args: &Value) -> Vec<Value> {
        let one = |v: &Value| {
            let path = ["path", "file_path", "file"]
                .iter()
                .find_map(|k| v.get(k).and_then(Value::as_str))?;
            let mut l = json!({ "path": self.abs(path) });
            if let Some(line) = v.get("offset").and_then(Value::as_u64) {
                l["line"] = json!(line);
            }
            Some(l)
        };
        let many = (args.get("reads").and_then(Value::as_array))
            .into_iter()
            .flatten()
            .filter_map(one);
        one(args).into_iter().chain(many).collect()
    }

    fn abs(&self, path: &str) -> PathBuf {
        let p = Path::new(path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }

    fn pending_content(&self, preview: Option<&Detail>, warning: Option<&str>) -> Vec<Value> {
        let mut out = vec![];
        if let Some(why) = warning {
            out.extend(text_content(&format!(
                "This command {why}, so it needs confirming."
            )));
        }
        match preview {
            Some(Detail::Diff(d)) => out.extend(self.diffs(d)),
            Some(Detail::Output(o)) => out.extend(text_content(&fence(o))),
            None => {}
        }
        out
    }

    fn output_content(&self, out: &ToolOutput) -> Vec<Value> {
        match &out.detail {
            Some(Detail::Diff(d)) => self.diffs(d),
            Some(Detail::Output(o)) => text_content(&fence(o)),
            None if out.is_error => text_content(&out.content),
            None => text_content(&out.summary),
        }
    }

    /// A unified diff as ACP diffs, one per hunk: the hunk's lines before and after, which the
    /// client shows as a diff of that part of the file.
    fn diffs(&self, unified: &str) -> Vec<Value> {
        struct Hunk {
            created: bool,
            old: String,
            new: String,
        }
        let mut out = vec![];
        let mut path: Option<PathBuf> = None;
        let mut hunk: Option<Hunk> = None;
        let mut flush = |path: &Option<PathBuf>, hunk: Option<Hunk>| {
            if let (Some(p), Some(h)) = (path, hunk) {
                out.push(json!({
                    "type": "diff",
                    "path": p,
                    "oldText": if h.created { Value::Null } else { json!(h.old) },
                    "newText": h.new,
                }));
            }
        };
        // Hidden and control characters spelled out, as the terminal shows them.
        let revealed = lumo_tools::reveal(unified);
        // Only the lines before the first hunk are headers: after it, an added "++x" or a
        // removed "-- x" reads "+++x" or "--- x", and is content like any other line.
        let (mut in_hunks, mut unexpected) = (false, false);
        for line in revealed.lines() {
            if !in_hunks && line.starts_with("--- ") {
                flush(&path, hunk.take());
            } else if let Some(p) = line.strip_prefix("+++ ").filter(|_| !in_hunks) {
                path = Some(self.abs(p.strip_prefix("b/").unwrap_or(p)));
            } else if line.starts_with("@@") {
                in_hunks = true;
                flush(&path, hunk.take());
                hunk = Some(Hunk {
                    created: line.starts_with("@@ -0,0 "),
                    old: String::new(),
                    new: String::new(),
                });
            } else if let Some(h) = &mut hunk {
                let tag = line.chars().next();
                let text = line.get(1..).unwrap_or("");
                match tag {
                    None | Some(' ' | '-' | '+') => {}
                    // "\ No newline at end of file".
                    Some('\\') => continue,
                    Some(_) => unexpected = true,
                }
                if matches!(tag, None | Some(' ' | '-')) {
                    h.old.push_str(text);
                    h.old.push('\n');
                }
                if matches!(tag, None | Some(' ' | '+')) {
                    h.new.push_str(text);
                    h.new.push('\n');
                }
            } else {
                unexpected = true;
            }
        }
        flush(&path, hunk);
        // Anything the hunks don't account for: the whole text, never a shorter diff.
        if unexpected || (out.is_empty() && !unified.trim().is_empty()) {
            return text_content(&fence(&revealed));
        }
        out
    }
}

fn chunk(kind: &str, text: &str) -> Value {
    json!({ "sessionUpdate": kind, "content": { "type": "text", "text": text } })
}

fn title(name: Option<&str>) -> Value {
    json!({ "sessionUpdate": "session_info_update", "title": name })
}

fn text_content(text: &str) -> Vec<Value> {
    if text.is_empty() {
        return vec![];
    }
    vec![json!({ "type": "content", "content": { "type": "text", "text": shorten(text) } })]
}

fn shorten(text: &str) -> String {
    if text.len() <= MAX_SHOWN {
        return text.to_string();
    }
    let mut end = MAX_SHOWN;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n… {} more bytes", &text[..end], text.len() - end)
}

/// `text` as a fenced code block, with a fence longer than any backtick run inside it.
fn fence(text: &str) -> String {
    let text = shorten(text);
    let longest = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let ticks = "`".repeat(longest.max(2) + 1);
    format!("{ticks}\n{}\n{ticks}", text.trim_end_matches('\n'))
}

/// ACP's tool kind, for the icon and how the client shows the call.
fn kind(name: &str, effect: Option<Effect>) -> &'static str {
    let n = name.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
    if has(&["search", "grep", "glob", "find"]) {
        "search"
    } else if has(&["fetch", "web"]) {
        "fetch"
    } else {
        match effect {
            Some(Effect::Read) => "read",
            Some(Effect::Write) => "edit",
            Some(Effect::Execute) => "execute",
            None if has(&["read"]) => "read",
            None if has(&["write", "edit"]) => "edit",
            None if has(&["bash", "shell", "run"]) => "execute",
            None => "other",
        }
    }
}

fn mode_name(m: Mode) -> &'static str {
    match m {
        Mode::Ask => "Ask",
        Mode::AutoEdit => "Auto-edit",
        Mode::Plan => "Plan",
        Mode::Yolo => "Yolo",
    }
}

fn mode_description(m: Mode) -> &'static str {
    match m {
        Mode::Ask => "Reads run freely; edits and commands ask",
        Mode::AutoEdit => "Reads and edits run freely; commands ask",
        Mode::Plan => "Read-only: edits and commands are refused",
        Mode::Yolo => "Everything runs without asking",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(id: &str, name: &str, effect: Option<Effect>, args: Value) -> ToolCallView {
        ToolCallView {
            id: id.into(),
            name: name.into(),
            title: "a.txt".into(),
            effect,
            args,
        }
    }

    #[test]
    fn a_tool_call_is_announced_once_then_updated_and_closed() {
        let mut t = Translator::new("/w".into());
        let call = view(
            "c1",
            "filesystem__fs_edit",
            Some(Effect::Write),
            json!({"path": "a.txt"}),
        );
        let started = t.on(&Event::ToolStreaming {
            id: "c1".into(),
            name: call.name.clone(),
        });
        assert_eq!(started[0]["sessionUpdate"], "tool_call");
        assert_eq!(started[0]["status"], "pending");
        let running = t.on(&Event::ToolStarted {
            call: call.clone(),
            auto: true,
        });
        assert_eq!(running[0]["sessionUpdate"], "tool_call_update");
        assert_eq!(running[0]["kind"], "edit");
        assert_eq!(running[0]["locations"], json!([{"path": "/w/a.txt"}]));
        let out = ToolOutput::ok("done", "+1 −1").with_detail(Detail::Diff(
            "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n keep\n-old\n+new\n".into(),
        ));
        let done = t.on(&Event::ToolFinished {
            call,
            output: out,
            duration_ms: 1,
        });
        assert_eq!(done[0]["status"], "completed");
        assert_eq!(
            done[0]["content"],
            json!([{"type": "diff", "path": "/w/a.txt", "oldText": "keep\nold\n", "newText": "keep\nnew\n"}])
        );
        assert!(t.close_open("stopped").is_empty());
    }

    #[test]
    fn a_new_file_has_no_old_text_and_each_hunk_is_its_own_diff() {
        let t = Translator::new("/w".into());
        let created = t.diffs("--- a/n.rs\n+++ b/n.rs\n@@ -0,0 +1 @@\n+fn main() {}\n");
        assert_eq!(created[0]["oldText"], Value::Null);
        assert_eq!(created[0]["newText"], "fn main() {}\n");
        let two = t.diffs(
            "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n@@ -9 +9 @@\n-c\n+d\n\\ No newline at end of file\n",
        );
        assert_eq!(two.len(), 2);
        assert_eq!(two[1]["oldText"], "c\n");
    }

    #[test]
    fn hunk_lines_that_look_like_headers_stay_in_the_hunk() {
        let t = Translator::new("/w".into());
        // A removed "-- note" reads "--- note": it ended the hunk, and the payload went unseen.
        let sql = t.diffs(
            "--- a/q.sql\n+++ b/q.sql\n@@ -1,3 +1,4 @@\n SELECT 1;\n--- note\n+DROP TABLE users;\n+-- note\n SELECT 2;\n",
        );
        assert_eq!(sql.len(), 1, "{sql:#?}");
        assert_eq!(sql[0]["path"], "/w/q.sql");
        assert_eq!(sql[0]["oldText"], "SELECT 1;\n-- note\nSELECT 2;\n");
        assert_eq!(
            sql[0]["newText"],
            "SELECT 1;\nDROP TABLE users;\n-- note\nSELECT 2;\n"
        );
        // An added "++ b/README.md" reads "+++ b/README.md": it took over the path.
        let readme = t.diffs("--- a/x.md\n+++ b/x.md\n@@ -1 +1,2 @@\n a\n+++ b/README.md\n");
        assert_eq!(readme.len(), 1, "{readme:#?}");
        assert_eq!(readme[0]["path"], "/w/x.md");
        assert_eq!(readme[0]["newText"], "a\n++ b/README.md\n");
    }

    #[test]
    fn a_diff_with_lines_outside_its_hunks_is_shown_whole_and_controls_spelled_out() {
        let t = Translator::new("/w".into());
        let odd = t.diffs("--- a/x\n+++ b/x\nstray\n@@ -1 +1 @@\n-a\n+b\u{1b}]; id\u{7}\n");
        assert_eq!(odd.len(), 1, "{odd:#?}");
        let text = odd[0]["content"]["text"].as_str().unwrap();
        assert!(
            text.contains("stray") && text.contains("b[U+001B]]; id[U+0007]"),
            "{text}"
        );
        let esc = t.diffs("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\u{1b}]; id\u{7}\n");
        assert_eq!(esc[0]["newText"], "b[U+001B]]; id[U+0007]\n");
    }

    #[test]
    fn calls_still_open_when_the_turn_ends_are_failed() {
        let mut t = Translator::new("/w".into());
        let call = view(
            "c2",
            "bash__run",
            Some(Effect::Execute),
            json!({"command": "ls"}),
        );
        let pending = t.on(&Event::ToolPending {
            call,
            preview: None,
            warning: Some("deletes files".into()),
            trust: false,
        });
        assert_eq!(pending[0]["sessionUpdate"], "tool_call");
        assert_eq!(pending[0]["kind"], "execute");
        assert!(
            pending[0]["content"][0]["content"]["text"]
                .as_str()
                .unwrap()
                .contains("deletes files")
        );
        let closed = t.close_open("Cancelled.");
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0]["status"], "failed");
        assert!(t.close_open("again").is_empty());
    }

    #[test]
    fn mode_and_models_become_config_options() {
        let mut t = Translator::new("/w".into());
        t.model = "lumo-max".into();
        let opts = t.config_options();
        assert_eq!(opts[0]["currentValue"], "ask");
        assert_eq!(
            opts[1]["options"],
            json!([{"value": "lumo-max", "name": "lumo-max"}])
        );
        let ups = t.on(&Event::ModeChanged {
            mode: Mode::AutoEdit,
        });
        assert_eq!(ups[0]["currentModeId"], "auto-edit");
        assert_eq!(ups[1]["configOptions"][0]["currentValue"], "auto-edit");
        let models: Vec<ModelInfo> = serde_json::from_value(
            json!([{"id": "lumo-max", "name": "Lumo Max"}, {"id": "lumo-lite"}]),
        )
        .unwrap();
        let ups = t.on(&Event::Models { models });
        let options = &ups[0]["configOptions"][1]["options"];
        assert_eq!(options[0], json!({"value": "lumo-max", "name": "Lumo Max"}));
        assert_eq!(options.as_array().unwrap().len(), 2);
    }

    #[test]
    fn long_output_is_cut_and_fenced_safely() {
        assert_eq!(fence("a ``` b"), "````\na ``` b\n````");
        let long = "é".repeat(MAX_SHOWN);
        let s = shorten(&long);
        assert!(s.len() < long.len() && s.contains("more bytes"));
    }

    #[test]
    fn tool_kinds_follow_the_effect_and_the_name() {
        assert_eq!(kind("filesystem__fs_search", Some(Effect::Read)), "search");
        assert_eq!(kind("web__fetch", Some(Effect::Read)), "fetch");
        assert_eq!(kind("filesystem__fs_read", Some(Effect::Read)), "read");
        assert_eq!(kind("filesystem__fs_write", None), "edit");
        assert_eq!(kind("mcp-x__thing", None), "other");
    }
}

//! `lumo acp`: Lumo Code as an Agent Client Protocol agent (<https://agentclientprotocol.com>),
//! for editors such as Zed to run over stdin and stdout. Each ACP session is an engine of its
//! own, built as `lumo` builds one for the terminal, and driven with the same [`Control`]s; its
//! [`Event`]s go back as `session/update`s, and tool calls that need approval as
//! `session/request_permission`.
//!
//! Stdout carries the protocol, so nothing else may write there: notes go to stderr, which
//! clients keep as the agent's log.

mod rpc;
mod translate;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use base64::Engine as _;
use lumo_core::{Control, Event, ImageRef, Mode, Session};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::{Chosen, Cli, Engine, account, telemetry};
use rpc::{Incoming, Peer, RpcError};
use translate::Translator;

const PROTOCOL_VERSION: u64 = 1;
const LOGIN_METHOD: &str = "lumo-login";
/// How long a new session waits for the provider's model list, so the client's model picker
/// starts out with all of them rather than just the current one.
const MODELS_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// Serve ACP on stdin and stdout until the client closes stdin.
pub async fn run(cli: Cli, root: PathBuf) -> Result<()> {
    serve(cli, root, tokio::io::stdin(), tokio::io::stdout()).await
}

pub async fn serve(
    cli: Cli,
    root: PathBuf,
    input: impl AsyncRead + Unpin + Send + 'static,
    output: impl AsyncWrite + Unpin + Send + 'static,
) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    let writer = tokio::spawn(async move {
        let mut output = output;
        while let Some(line) = rx.recv().await {
            output.write_all(line.as_bytes()).await?;
            output.write_all(b"\n").await?;
            output.flush().await?;
        }
        std::io::Result::Ok(())
    });
    let peer = Arc::new(Peer::new(tx));
    let server = Arc::new(Server {
        cli,
        root,
        peer: peer.clone(),
        account: Default::default(),
        models: Mutex::default(),
        notices: AtomicBool::new(false),
        sessions: Mutex::default(),
        loading: Mutex::default(),
        usage: Mutex::default(),
    });
    let mut lines = BufReader::new(input).lines();
    // Sessions being started, which a hang-up waits for so it can stop them too.
    let mut opening: Vec<JoinHandle<()>> = vec![];
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        match rpc::parse(&line) {
            // A prompt's turn starts here, in order, so a cancel sent after it finds the turn.
            Ok(Incoming::Request { id, method, params }) if method == "session/prompt" => {
                let begun = server.begin(&params);
                let peer = peer.clone();
                tokio::spawn(async move { peer.respond(id, Server::finish(begun).await) });
            }
            Ok(Incoming::Request { id, method, params }) => {
                let server = server.clone();
                let opens = matches!(method.as_str(), "session/new" | "session/load");
                let task = tokio::spawn(async move { server.request(id, &method, params).await });
                if opens {
                    opening.retain(|t| !t.is_finished());
                    opening.push(task);
                }
            }
            Ok(Incoming::Notification { method, params }) => server.notification(&method, &params),
            Ok(Incoming::Response { id, result }) => peer.resolve(&id, result),
            Err((id, e)) => peer.respond(id, Err(e)),
        }
    }
    // The client hung up: nobody will answer a permission prompt now, and every session ends.
    peer.close();
    futures::future::join_all(opening).await;
    let live: Vec<_> = server
        .sessions
        .lock()
        .unwrap()
        .drain()
        .map(|(_, l)| l)
        .collect();
    futures::future::join_all(live.iter().map(|l| l.stop("disconnected"))).await;
    let usage = server
        .usage
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|(u, _)| u.clone());
    if let Some(usage) = usage {
        usage.finish(telemetry::FLUSH).await;
    }
    peer.finish();
    writer.await??;
    Ok(())
}

struct Server {
    cli: Cli,
    /// Where `lumo acp` started: the sessions `session/list` shows without a `cwd`.
    root: PathBuf,
    peer: Arc<Peer>,
    /// The signed-in account, once looked up (`None` inside: none is needed).
    account: tokio::sync::Mutex<Option<Option<lumo_auth::Account>>>,
    /// The provider's models, once a session has listed them (empty until then).
    models: Mutex<Vec<lumo_llm::ModelInfo>>,
    /// The client shows `notice` updates; otherwise notices go to stderr.
    notices: AtomicBool,
    sessions: Mutex<HashMap<String, Arc<Live>>>,
    /// Sessions being loaded: a second load of one waits for nothing and fails instead.
    loading: Mutex<HashSet<String>>,
    /// Telemetry, from the first session on (it needs the account), and whether it was started
    /// with one: signing in later starts it again.
    usage: Mutex<Option<(lumo_telemetry::Telemetry, bool)>>,
}

/// A session id being loaded, until dropped.
struct Loading<'a>(&'a Mutex<HashSet<String>>, String);

impl Drop for Loading<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap().remove(&self.1);
    }
}

/// A running session.
struct Live {
    id: String,
    root: PathBuf,
    controls: mpsc::UnboundedSender<Control>,
    view: Mutex<Translator>,
    /// The `session/prompt` waiting for the turn to end.
    turn: Mutex<Option<Turn>>,
    /// The client cancelled the running turn.
    cancelled: AtomicBool,
    templates: Vec<lumo_core::context::Template>,
    setup: Arc<crate::setup::Setup>,
    syncer: Option<Arc<account::Syncer>>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
    usage: lumo_telemetry::Telemetry,
    tally: telemetry::Tally,
}

/// How a prompt's turn ends.
type Ending = oneshot::Receiver<Result<&'static str, RpcError>>;

struct Turn {
    done: oneshot::Sender<Result<&'static str, RpcError>>,
    errors: Vec<String>,
}

/// What a session tells the client once it's ready.
struct Ready {
    /// Replayed history (for `session/load`) and anything else from before the first idle.
    updates: Vec<Value>,
    notices: Vec<String>,
}

impl Server {
    async fn request(self: Arc<Self>, id: Value, method: &str, params: Value) {
        let result = match method {
            "initialize" => Ok(self.initialize(&params)),
            "authenticate" => self.authenticate(&params).await,
            // These answer themselves: history goes before a load's answer, but after a new
            // session's, whose id the client doesn't know until then.
            "session/new" | "session/load" => {
                return self.open(id, method == "session/load", &params).await;
            }
            "session/set_mode" => self.set_mode(&params),
            "session/set_config_option" => self.set_config_option(&params),
            "session/list" => self.list(&params),
            "session/close" => self.close(&params).await,
            _ => Err(RpcError::new(
                RpcError::METHOD_NOT_FOUND,
                format!("`{method}` isn't supported"),
            )),
        };
        self.peer.respond(id, result);
    }

    fn notification(&self, method: &str, params: &Value) {
        if method == "session/cancel"
            && let Some(live) = self.live(params).ok()
            && live.turn.lock().unwrap().is_some()
        {
            live.cancelled.store(true, Ordering::SeqCst);
            let _ = live.controls.send(Control::Interrupt);
        }
    }

    fn initialize(&self, params: &Value) -> Value {
        let session = &params["clientCapabilities"]["session"];
        self.notices
            .store(session.get("notices").is_some(), Ordering::SeqCst);
        json!({
            "protocolVersion": PROTOCOL_VERSION,
            "agentCapabilities": {
                "loadSession": true,
                "promptCapabilities": { "image": true, "audio": false, "embeddedContext": true },
                "mcpCapabilities": { "http": true, "sse": false },
                "sessionCapabilities": { "list": {}, "close": {} },
            },
            "agentInfo": {
                "name": "lumo-code",
                "title": "Lumo Code",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "authMethods": [{
                "id": LOGIN_METHOD,
                "name": "Sign in with Proton",
                "description": "Opens your browser to sign in to your Proton account, as `lumo login` does",
            }],
        })
    }

    async fn authenticate(&self, params: &Value) -> Result<Value, RpcError> {
        if params["methodId"] != LOGIN_METHOD {
            return Err(RpcError::invalid_params(format!(
                "no sign-in method {}",
                params["methodId"]
            )));
        }
        for line in account::login_lines(true).await? {
            eprintln!("{line}");
        }
        *self.account.lock().await = None;
        self.models.lock().unwrap().clear();
        Ok(json!({}))
    }

    /// The account requests go out with, as `lumo` checks it in a terminal but without
    /// prompting: there, stdin is the protocol.
    async fn signed_in(&self) -> Result<Option<lumo_auth::Account>, RpcError> {
        let mut cached = self.account.lock().await;
        if let Some(a) = &*cached {
            return Ok(a.clone());
        }
        let found = if self.cli.provider.as_deref() == Some("mock") {
            None
        } else if let Some(a) = account::signed_in().await {
            match account::require_plan(&a).await {
                Ok(_) => Some(a),
                Err(_) if !crate::uses_lumo(&self.cli) => None,
                Err(e) => return Err(e.into()),
            }
        } else if crate::needs_no_account(&self.cli) {
            None
        } else {
            return Err(RpcError::new(
                RpcError::AUTH_REQUIRED,
                "Lumo Code with Lumo needs your Lumo account: sign in, or run `lumo login` in a \
                 terminal. Or run `lumo setup` to use your own API key for another provider.",
            ));
        };
        *cached = Some(found.clone());
        Ok(found)
    }

    /// Telemetry for a session about to start, started with the first one: that's when the
    /// account is known.
    fn usage(
        &self,
        account: Option<&lumo_auth::Account>,
        provider: &str,
    ) -> lumo_telemetry::Telemetry {
        let mut usage = self.usage.lock().unwrap();
        if let Some((u, with_account)) = &*usage
            && (*with_account || account.is_none())
        {
            return u.clone();
        }
        let u = telemetry::start_sessions(account.cloned(), lumo_telemetry::Surface::Acp, provider);
        *usage = Some((u.clone(), account.is_some()));
        u
    }

    fn live(&self, params: &Value) -> Result<Arc<Live>, RpcError> {
        let id = params["sessionId"]
            .as_str()
            .ok_or_else(|| RpcError::invalid_params("sessionId is missing"))?;
        (self.sessions.lock().unwrap().get(id).cloned()).ok_or_else(|| RpcError::no_session(id))
    }

    async fn open(self: Arc<Self>, id: Value, load: bool, params: &Value) {
        let started = self.start(load, params).await;
        let (live, ready, go) = match started {
            Ok(s) => s,
            Err(e) => return self.peer.respond(id, Err(e)),
        };
        let answer = {
            let view = live.view.lock().unwrap();
            let mut a = json!({ "modes": view.modes(), "configOptions": view.config_options() });
            if !load {
                a["sessionId"] = json!(live.id);
            }
            a
        };
        let send = |updates: Vec<Value>| {
            for u in updates {
                self.update(&live.id, u);
            }
        };
        if load {
            send(ready.updates);
            self.peer.respond(id, Ok(answer));
        } else {
            self.peer.respond(id, Ok(answer));
            send(ready.updates);
        }
        send(vec![commands(&live.templates)]);
        for n in ready.notices {
            self.notice(&live.id, &n);
        }
        let _ = go.send(());
    }

    /// The provider's models: the ones listed before, or a fresh list if it comes in time.
    async fn models(&self, provider: Arc<dyn lumo_llm::Provider>) -> Vec<lumo_llm::ModelInfo> {
        let known = self.models.lock().unwrap().clone();
        if !known.is_empty() {
            return known;
        }
        match tokio::time::timeout(MODELS_WAIT, provider.models()).await {
            Ok(Ok(models)) => {
                self.models.lock().unwrap().clone_from(&models);
                models
            }
            _ => vec![],
        }
    }

    /// Start a session's engine, and wait until it's ready for a prompt.
    async fn start(
        self: &Arc<Self>,
        load: bool,
        params: &Value,
    ) -> Result<(Arc<Live>, Ready, oneshot::Sender<()>), RpcError> {
        let cwd = params["cwd"]
            .as_str()
            .ok_or_else(|| RpcError::invalid_params("cwd is missing"))?;
        let root = Path::new(cwd)
            .canonicalize()
            .map_err(|e| RpcError::invalid_params(format!("cwd {cwd}: {e}")))?;
        let mcp = mcp_servers(&params["mcpServers"])?;
        let mut _loading = None;
        let resume = if load {
            let id = params["sessionId"]
                .as_str()
                .ok_or_else(|| RpcError::invalid_params("sessionId is missing"))?;
            // Two loads at once would each start an engine on the same trace.
            if !self.loading.lock().unwrap().insert(id.to_string()) {
                return Err(RpcError::invalid_params(format!(
                    "session `{id}` is already being loaded"
                )));
            }
            _loading = Some(Loading(&self.loading, id.to_string()));
            // Loading a session that's open here starts it afresh, from its trace.
            let open = (self.sessions.lock().unwrap_or_else(|e| e.into_inner())).remove(id);
            if let Some(old) = open {
                old.stop("reloaded").await;
            }
            let summary = (lumo_core::session::list(&root).into_iter())
                .find(|s| s.id == id)
                .ok_or_else(|| RpcError::no_session(id))?;
            Some(Session::open(&summary.path)?)
        } else {
            None
        };
        let account = self.signed_in().await?;
        let Chosen {
            provider, model, ..
        } = crate::provider(&self.cli, account.as_ref())?;
        let usage = self.usage(account.as_ref(), provider.id());
        let (models, engine) = tokio::join!(
            self.models(provider.clone()),
            crate::engine(
                &self.cli,
                &root,
                provider,
                model,
                account.as_ref().map(|a| a.user_id.clone()),
                resume.as_ref(),
                false,
                mcp,
            )
        );
        let Engine {
            cfg,
            setup,
            notices,
            ..
        } = engine?;
        let mut handle = lumo_core::spawn(cfg, resume)?;
        let tally = telemetry::attach(
            &usage,
            &mut handle,
            telemetry::Launch {
                forked: false,
                first_run: false,
            },
        );
        let offline = self.cli.provider.as_deref() == Some("mock");
        let syncer = match account {
            Some(a) if !self.cli.no_sync && !offline => {
                Some(account::Syncer::attach(a, &root, &mut handle))
            }
            _ => None,
        };
        let mut view = Translator::new(root.clone());
        view.models = models;
        let mut updates = vec![];
        // The engine says which session it is first.
        let id = loop {
            match handle.events.recv().await {
                Some(Event::Session { info }) => {
                    let id = info.id.clone();
                    updates.extend(view.on(&Event::Session { info }));
                    break id;
                }
                Some(_) => {}
                None => return Err(RpcError::internal("the session stopped as it started")),
            }
        };
        let live = Arc::new(Live {
            id: id.clone(),
            templates: lumo_core::context::discover(&root).templates,
            root,
            controls: handle.controls,
            view: Mutex::new(view),
            turn: Mutex::default(),
            cancelled: AtomicBool::new(false),
            setup,
            syncer,
            tasks: Mutex::default(),
            usage,
            tally,
        });
        let (ready_tx, ready_rx) = oneshot::channel();
        let (go_tx, go_rx) = oneshot::channel();
        let pump =
            tokio::spawn(
                self.clone()
                    .pump(live.clone(), handle.events, updates, ready_tx, go_rx),
            );
        (live.tasks.lock().unwrap_or_else(|e| e.into_inner())).extend([pump, handle.task]);
        let Ok(mut ready) = ready_rx.await else {
            live.stop("failed").await;
            return Err(RpcError::internal("the session stopped as it started"));
        };
        ready.notices.splice(0..0, notices);
        self.sessions.lock().unwrap().insert(id, live.clone());
        Ok((live, ready, go_tx))
    }

    /// Carry a session's events to the client until the engine stops. Until the first idle
    /// they're collected for [`Server::open`], which says when to go on.
    async fn pump(
        self: Arc<Self>,
        live: Arc<Live>,
        mut events: mpsc::UnboundedReceiver<Event>,
        mut early: Vec<Value>,
        ready: oneshot::Sender<Ready>,
        go: oneshot::Receiver<()>,
    ) {
        let mut notices = vec![];
        loop {
            let Some(ev) = events.recv().await else {
                return;
            };
            early.extend(live.view.lock().unwrap().on(&ev));
            match ev {
                Event::Idle => break,
                Event::Notice { message } | Event::Error { message, .. } => notices.push(message),
                _ => {}
            }
        }
        let _ = ready.send(Ready {
            updates: early,
            notices,
        });
        let _ = go.await;
        while let Some(ev) = events.recv().await {
            let updates = live.view.lock().unwrap().on(&ev);
            for u in updates {
                self.update(&live.id, u);
            }
            match ev {
                Event::ToolPending {
                    call,
                    preview,
                    warning,
                    trust,
                } => {
                    let tool_call = (live.view.lock().unwrap()).permission_call(
                        &call,
                        preview.as_ref(),
                        warning.as_deref(),
                    );
                    let ask = self.clone().permission(
                        live.clone(),
                        call.id,
                        tool_call,
                        match (&warning, trust) {
                            (None, _) => Always::Tool,
                            (Some(_), true) => Always::Trust,
                            (Some(_), false) => Always::No,
                        },
                    );
                    tokio::spawn(ask);
                }
                // No question tool is offered over ACP, which has no way to ask; just in case.
                Event::Question { call, .. } => {
                    let _ = live.controls.send(Control::Answer {
                        call_id: call.id,
                        answers: vec![],
                    });
                }
                Event::Error { message, .. } => match live.turn.lock().unwrap().as_mut() {
                    Some(t) => t.errors.push(message),
                    None => self.notice(&live.id, &message),
                },
                Event::Notice { message } | Event::Note { text: message } => {
                    if live.turn.lock().unwrap().is_some() {
                        self.update(&live.id, text_chunk(&format!("\n\n_{message}_\n\n")));
                    } else {
                        self.notice(&live.id, &message);
                    }
                }
                Event::Interrupted => live.cancelled.store(true, Ordering::SeqCst),
                Event::Idle => self.end_turn(&live, None),
                _ => {}
            }
        }
        self.end_turn(&live, Some("The session stopped.".into()));
    }

    /// The turn is over: close what it left open and answer its `session/prompt`.
    fn end_turn(&self, live: &Live, failed: Option<String>) {
        let cancelled = live.cancelled.swap(false, Ordering::SeqCst);
        let why = if cancelled { "Cancelled." } else { "Stopped." };
        let updates = live.view.lock().unwrap().close_open(why);
        for u in updates {
            self.update(&live.id, u);
        }
        let Some(turn) = live.turn.lock().unwrap().take() else {
            return;
        };
        let mut errors = turn.errors;
        errors.extend(failed);
        let result = if cancelled {
            Ok("cancelled")
        } else if errors.is_empty() {
            Ok("end_turn")
        } else {
            Err(RpcError::internal(errors.join("\n")))
        };
        let _ = turn.done.send(result);
    }

    async fn permission(
        self: Arc<Self>,
        live: Arc<Live>,
        call_id: String,
        tool_call: Value,
        always: Always,
    ) {
        let mut options =
            vec![json!({ "optionId": "allow", "name": "Allow", "kind": "allow_once" })];
        let name = match always {
            Always::Tool => Some("Always allow this tool"),
            Always::Trust => Some("Trust what was read; stop asking in yolo this session"),
            Always::No => None,
        };
        if let Some(name) = name {
            options.push(json!({
                "optionId": "always",
                "name": name,
                "kind": "allow_always",
            }));
        }
        options.push(json!({ "optionId": "deny", "name": "Deny", "kind": "reject_once" }));
        let answer = self
            .peer
            .request(
                "session/request_permission",
                json!({ "sessionId": live.id, "toolCall": tool_call, "options": options }),
            )
            .await;
        let picked = answer
            .ok()
            .filter(|a| a["outcome"]["outcome"] == "selected")
            .and_then(|a| a["outcome"]["optionId"].as_str().map(String::from));
        let control = match picked.as_deref() {
            Some("allow") => Control::Approve {
                call_id,
                always: false,
            },
            Some("always") => Control::Approve {
                call_id,
                always: true,
            },
            // Denied, cancelled, or an answer this doesn't know: never taken as approval.
            _ => Control::Deny {
                call_id,
                reason: None,
            },
        };
        let _ = live.controls.send(control);
    }

    /// Start a prompt's turn; [`Server::finish`] waits for it to end.
    fn begin(&self, params: &Value) -> Result<Ending, RpcError> {
        let live = self.live(params)?;
        let blocks = params["prompt"]
            .as_array()
            .ok_or_else(|| RpcError::invalid_params("prompt is missing"))?;
        let (text, images) = input(blocks, &live.root)?;
        let control = match command(&live, &text) {
            Some(Command::Now(control, said)) => {
                let _ = live.controls.send(control);
                self.update(&live.id, text_chunk(&said));
                let (done, rx) = oneshot::channel();
                let _ = done.send(Ok("end_turn"));
                return Ok(rx);
            }
            Some(Command::Turn(control)) => control,
            Some(Command::Prompt(text)) => Control::Send { text, images },
            None => Control::Send { text, images },
        };
        let (done, rx) = oneshot::channel();
        {
            let mut turn = live.turn.lock().unwrap();
            if turn.is_some() {
                return Err(RpcError::invalid_params(
                    "this session is still working on the last prompt",
                ));
            }
            *turn = Some(Turn {
                done,
                errors: vec![],
            });
        }
        live.cancelled.store(false, Ordering::SeqCst);
        let _ = live.controls.send(control);
        Ok(rx)
    }

    /// A prompt's answer, once its turn ends.
    async fn finish(begun: Result<Ending, RpcError>) -> Result<Value, RpcError> {
        let stop = begun?
            .await
            .unwrap_or_else(|_| Err(RpcError::internal("the session stopped")))?;
        Ok(json!({ "stopReason": stop }))
    }

    fn set_mode(&self, params: &Value) -> Result<Value, RpcError> {
        let live = self.live(params)?;
        let mode = parse_mode(&params["modeId"])?;
        live.view.lock().unwrap().mode = mode;
        let _ = live.controls.send(Control::SetMode { mode });
        Ok(json!({}))
    }

    fn set_config_option(&self, params: &Value) -> Result<Value, RpcError> {
        let live = self.live(params)?;
        let mut view = live.view.lock().unwrap();
        let control = match params["configId"].as_str() {
            Some("mode") => {
                let mode = parse_mode(&params["value"])?;
                view.mode = mode;
                Control::SetMode { mode }
            }
            Some("model") => {
                let model = params["value"]
                    .as_str()
                    .ok_or_else(|| RpcError::invalid_params("the model must be a string"))?;
                if !view.models.is_empty() && !view.models.iter().any(|m| m.id == model) {
                    return Err(RpcError::invalid_params(format!("no model `{model}`")));
                }
                view.model = model.to_string();
                Control::SetModel {
                    model: model.to_string(),
                }
            }
            other => {
                return Err(RpcError::invalid_params(format!(
                    "no option {}",
                    other.unwrap_or("(none)")
                )));
            }
        };
        let _ = live.controls.send(control);
        Ok(json!({ "configOptions": view.config_options() }))
    }

    fn list(&self, params: &Value) -> Result<Value, RpcError> {
        let root = match params["cwd"].as_str() {
            Some(cwd) => PathBuf::from(cwd),
            None => self.root.clone(),
        };
        let sessions: Vec<Value> = lumo_core::session::list(&root)
            .into_iter()
            .map(|s| {
                let ms = (s.modified.duration_since(std::time::UNIX_EPOCH))
                    .map_or(0, |d| d.as_millis() as u64);
                json!({
                    "sessionId": s.id,
                    "cwd": root,
                    "title": s.title,
                    "updatedAt": lumo_auth::time::iso(ms),
                })
            })
            .collect();
        Ok(json!({ "sessions": sessions }))
    }

    async fn close(&self, params: &Value) -> Result<Value, RpcError> {
        let id = params["sessionId"].as_str().unwrap_or_default();
        let live = (self.sessions.lock().unwrap_or_else(|e| e.into_inner())).remove(id);
        if let Some(live) = live {
            live.stop("closed").await;
        }
        Ok(json!({}))
    }

    fn update(&self, session: &str, update: Value) {
        self.peer.notify(
            "session/update",
            json!({ "sessionId": session, "update": update }),
        );
    }

    fn notice(&self, session: &str, message: &str) {
        if self.notices.load(Ordering::SeqCst) {
            self.update(
                session,
                json!({ "sessionUpdate": "notice", "severity": "info", "title": message }),
            );
        } else {
            eprintln!("note: {message}");
        }
    }
}

impl Live {
    /// End the session: the engine signs its trace, the sync catches up, MCP servers stop.
    /// `exit` is how it ended, for telemetry.
    async fn stop(&self, exit: &'static str) {
        let _ = self.controls.send(Control::Shutdown);
        let tasks = std::mem::take(&mut *self.tasks.lock().unwrap());
        futures::future::join_all(tasks).await;
        // Once the engine's last events went through the tally.
        self.tally.end(&self.usage, exit);
        if let Some(s) = &self.syncer {
            s.finish().await;
        }
        self.setup.shutdown().await;
    }
}

fn text_chunk(text: &str) -> Value {
    json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": text } })
}

fn parse_mode(v: &Value) -> Result<Mode, RpcError> {
    v.as_str()
        .unwrap_or_default()
        .parse()
        .map_err(RpcError::invalid_params)
}

/// The client's MCP servers, as Lumo Code's.
fn mcp_servers(list: &Value) -> Result<Vec<lumo_mcp::Server>, RpcError> {
    use lumo_core::mcp::{Auth, Transport};
    let pairs = |v: &Value| -> std::collections::BTreeMap<String, String> {
        (v.as_array().into_iter().flatten())
            .filter_map(|p| Some((p["name"].as_str()?.into(), p["value"].as_str()?.into())))
            .collect()
    };
    let mut out = vec![];
    for s in list.as_array().into_iter().flatten() {
        let display = s["name"].as_str().unwrap_or("mcp");
        let transport = match s["type"].as_str() {
            None | Some("stdio") => Transport::Stdio {
                command: (s["command"].as_str())
                    .ok_or_else(|| RpcError::invalid_params(format!("{display}: no command")))?
                    .into(),
                args: (s["args"].as_array().into_iter().flatten())
                    .filter_map(|a| a.as_str().map(String::from))
                    .collect(),
                env: pairs(&s["env"]),
                cwd: None,
                secret_env: vec![],
            },
            Some("http") => Transport::Http {
                url: (s["url"].as_str())
                    .ok_or_else(|| RpcError::invalid_params(format!("{display}: no url")))?
                    .into(),
                headers: pairs(&s["headers"]),
                auth: Auth::default(),
            },
            Some(other) => {
                return Err(RpcError::invalid_params(format!(
                    "{display}: {other} MCP servers aren't supported"
                )));
            }
        };
        out.push(lumo_mcp::Server {
            name: (display.chars())
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect(),
            display_name: display.into(),
            origin: lumo_mcp::Origin::User,
            source: PathBuf::from("ACP client"),
            transport,
            desktop: None,
            tools: Default::default(),
        });
    }
    Ok(out)
}

/// A prompt's content as a message: text as it is, files as `@path` mentions (the engine reads
/// them, as when typed in the terminal), embedded text as quoted blocks, and images.
fn input(blocks: &[Value], root: &Path) -> Result<(String, Vec<ImageRef>), RpcError> {
    let mut text = String::new();
    let mut images = vec![];
    let mut image = |data: &str| -> Result<(), RpcError> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|e| RpcError::invalid_params(format!("image: {e}")))?;
        let r = lumo_core::images::store(&bytes)
            .map_err(|e| RpcError::invalid_params(format!("image: {e:#}")))?;
        images.push(r);
        Ok(())
    };
    for b in blocks {
        match b["type"].as_str() {
            Some("text") => text.push_str(b["text"].as_str().unwrap_or_default()),
            Some("image") => image(b["data"].as_str().unwrap_or_default())?,
            Some("resource_link") => {
                let uri = b["uri"].as_str().unwrap_or_default();
                match mention(uri, root) {
                    Some(m) => text.push_str(&m),
                    None => text.push_str(&format!(" {uri} ")),
                }
            }
            Some("resource") => {
                let r = &b["resource"];
                let uri = r["uri"].as_str().unwrap_or_default();
                if let Some(body) = r["text"].as_str() {
                    let ticks = "`".repeat(3.max(longest_backticks(body) + 1));
                    text.push_str(&format!("\n\n{uri}:\n{ticks}\n{body}\n{ticks}\n"));
                } else if r["mimeType"]
                    .as_str()
                    .is_some_and(|m| m.starts_with("image/"))
                {
                    image(r["blob"].as_str().unwrap_or_default())?;
                } else if let Some(m) = mention(uri, root) {
                    text.push_str(&m);
                }
            }
            other => {
                return Err(RpcError::invalid_params(format!(
                    "{} content isn't supported",
                    other.unwrap_or("untyped")
                )));
            }
        }
    }
    Ok((text, images))
}

fn longest_backticks(s: &str) -> usize {
    s.split(|c| c != '`').map(str::len).max().unwrap_or(0)
}

/// A `file://` URI inside `root` as an `@path` mention.
fn mention(uri: &str, root: &Path) -> Option<String> {
    let path = url::Url::parse(uri).ok()?.to_file_path().ok()?;
    let path = path.canonicalize().unwrap_or(path);
    let rel = path.strip_prefix(root).ok()?;
    let rel = rel.to_str()?;
    Some(if rel.is_empty() {
        " @. ".into()
    } else {
        format!(" @\"{rel}\" ")
    })
}

enum Command {
    /// Takes effect at once, with this to say.
    Now(Control, String),
    /// Runs like a turn: the prompt is answered once the engine is idle again.
    Turn(Control),
    /// A prompt template, expanded.
    Prompt(String),
}

/// Slash commands, as the client offers them.
const COMMANDS: &[(&str, &str, Option<&str>)] = &[
    (
        "compact",
        "Summarise the older part of the conversation now",
        Some("what to keep (optional)"),
    ),
    (
        "reload",
        "Re-read plugins, hooks, MCP servers, skills and permissions",
        None,
    ),
    (
        "rename",
        "Name the session (- to go back to its first prompt)",
        Some("name"),
    ),
    (
        "terse",
        "Ask for short replies, or full ones",
        Some("on or off"),
    ),
    (
        "privacy",
        "Mask personal data before it leaves this machine",
        Some("on or off"),
    ),
];

fn commands(templates: &[lumo_core::context::Template]) -> Value {
    let builtin = COMMANDS.iter().map(|(name, description, hint)| {
        json!({ "name": name, "description": description, "input": hint.map(|h| json!({ "hint": h })) })
    });
    let templates = (templates.iter())
        .filter(|t| !COMMANDS.iter().any(|(n, ..)| *n == t.name))
        .map(|t| {
            let hint = t.takes_arguments().then(|| json!({ "hint": "arguments" }));
            json!({ "name": t.name, "description": t.description, "input": hint })
        });
    json!({
        "sessionUpdate": "available_commands_update",
        "availableCommands": builtin.chain(templates).collect::<Vec<_>>(),
    })
}

/// `text` as one of [`COMMANDS`] or a prompt template, if it is one.
fn command(live: &Live, text: &str) -> Option<Command> {
    let text = text.trim();
    let rest = text.strip_prefix('/')?;
    let (name, arg) = rest.split_once(' ').unwrap_or((rest, ""));
    let arg = arg.trim();
    let switch = |current: bool| match arg {
        "on" => Some(true),
        "off" => Some(false),
        "" => Some(!current),
        _ => None,
    };
    let (terse, privacy) = {
        let view = live.view.lock().unwrap();
        (view.terse, view.privacy)
    };
    Some(match name {
        "compact" => Command::Turn(Control::Compact {
            instructions: (!arg.is_empty()).then(|| arg.to_string()),
        }),
        "reload" => Command::Turn(Control::Reload),
        "rename" => {
            let name = (!arg.is_empty() && arg != "-").then(|| arg.to_string());
            let said = match &name {
                Some(n) => format!("Renamed the session to {n}."),
                None => "The session goes by its first prompt again.".into(),
            };
            Command::Now(Control::Rename { name }, said)
        }
        "terse" => {
            let terse = switch(terse)?;
            let said = if terse {
                "Short replies from now on."
            } else {
                "Full replies from now on."
            };
            Command::Now(Control::SetTerse { terse }, said.into())
        }
        "privacy" => {
            let on = switch(privacy)?;
            let said = if on {
                "Privacy guard on: personal data is masked before it leaves this machine."
            } else {
                "Privacy guard off."
            };
            Command::Now(Control::SetPrivacy { on }, said.into())
        }
        _ => {
            let t = live.templates.iter().find(|t| t.name == name)?;
            Command::Prompt(t.expand(arg))
        }
    })
}

/// What "always" means for an approval, if it's offered.
#[derive(Clone, Copy)]
enum Always {
    /// Allow the tool for the rest of the session.
    Tool,
    /// Trust the untrusted content the session read, so yolo stops asking.
    Trust,
    /// Not offered: the call is being double-checked.
    No,
}

#[cfg(test)]
mod tests;

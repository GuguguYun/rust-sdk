//! Probes for hangs and leaks on the stdio and child process transports.
//!
//! Linux only: descriptor and process counts come from `/proc`. Every probe
//! prints `PROBE|name|key=value|...` lines and only fails on a panic, so one
//! run collects every number. Run with `--test-threads 1 --nocapture`.
#![cfg(all(
    target_os = "linux",
    feature = "client",
    feature = "server",
    feature = "transport-child-process",
    feature = "transport-io",
    not(feature = "local")
))]

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use rmcp::{
    ErrorData as McpError, Peer, RoleClient, RoleServer, ServerHandler, ServiceExt,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ClientRequest, ContentBlock,
        Request, ServerCapabilities, ServerConfig,
    },
    service::{PeerRequestOptions, RequestContext, RunningService, serve_directly},
    transport::TokioChildProcess,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
};

const HELPER_ENV: &str = "RMCP_PROBE_HELPER";
const STATS_ENV: &str = "RMCP_PROBE_STATS";
const CAP: Duration = Duration::from_secs(20);

// ---------------------------------------------------------------------------
// output helpers

fn probe(name: &str, fields: &[(&str, String)]) {
    let mut line = format!("PROBE|{name}");
    for (key, value) in fields {
        line.push_str(&format!("|{key}={value}"));
    }
    println!("{line}");
}

fn ms(d: Duration) -> String {
    d.as_millis().to_string()
}

fn short_error(e: impl std::fmt::Display) -> String {
    let text = e.to_string().replace('|', "/");
    text.chars().take(80).collect()
}

fn stats_path(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rmcp-probe-{}-{name}.stats",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    path
}

fn count_stats(path: &Path, word: &str) -> usize {
    std::fs::read_to_string(path)
        .map(|text| text.lines().filter(|line| *line == word).count())
        .unwrap_or(0)
}

async fn wait_stats(path: &Path, word: &str, want: usize, cap: Duration) -> (usize, Duration) {
    let start = Instant::now();
    loop {
        let n = count_stats(path, word);
        if n >= want || start.elapsed() >= cap {
            return (n, start.elapsed());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ---------------------------------------------------------------------------
// /proc helpers

/// (alive, zombie) direct children of this process.
fn our_children() -> (usize, usize) {
    let me = std::process::id().to_string();
    let (mut alive, mut zombies) = (0, 0);
    let Ok(dir) = std::fs::read_dir("/proc") else {
        return (0, 0);
    };
    for entry in dir.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some((_, rest)) = stat.rsplit_once(')') else {
            continue;
        };
        let mut fields = rest.split_whitespace();
        let state = fields.next().unwrap_or("");
        let ppid = fields.next().unwrap_or("");
        if ppid == me {
            if state == "Z" {
                zombies += 1;
            } else {
                alive += 1;
            }
        }
    }
    (alive, zombies)
}

fn open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .map(|dir| dir.count())
        .unwrap_or(0)
}

/// `None` once the pid is gone (reaped), else its state letter.
fn pid_state(pid: u32) -> Option<String> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, rest) = stat.rsplit_once(')')?;
    rest.split_whitespace().next().map(str::to_owned)
}

/// Waits until `pid` is reaped. Returns how long it took, or `None` if it was
/// still there (alive or zombie) after `cap`, with its last state.
async fn wait_pid_gone(pid: u32, cap: Duration) -> (Option<Duration>, String) {
    let start = Instant::now();
    loop {
        match pid_state(pid) {
            None => return (Some(start.elapsed()), "gone".into()),
            Some(state) if start.elapsed() >= cap => return (None, state),
            Some(_) => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    }
}

async fn wait_children_gone(cap: Duration) -> (Duration, (usize, usize)) {
    let start = Instant::now();
    loop {
        let counts = our_children();
        if counts == (0, 0) || start.elapsed() >= cap {
            return (start.elapsed(), counts);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn gone_ms(result: &(Option<Duration>, String)) -> String {
    match result {
        (Some(d), _) => ms(*d),
        (None, state) => format!("STILL_THERE({state})"),
    }
}

// ---------------------------------------------------------------------------
// helper server: this test binary run again with HELPER_ENV set

fn helper_command(transport: &str, stats: &Path) -> Command {
    let exe = std::env::current_exe().expect("current test exe");
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "probe_helper",
        "--quiet",
        "--nocapture",
        "--test-threads",
        "1",
    ])
    .env(HELPER_ENV, transport)
    .env(STATS_ENV, stats);
    cmd
}

struct ProbeServer {
    stats: Option<PathBuf>,
}

impl ProbeServer {
    fn stat(&self, word: &str) {
        use std::io::Write;
        if let Some(path) = &self.stats
            && let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
        {
            let _ = file.write_all(format!("{word}\n").as_bytes());
        }
    }
}

impl ServerHandler for ProbeServer {
    #[allow(deprecated)]
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let ms = request
            .arguments
            .as_ref()
            .and_then(|args| args.get("ms"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        match request.name.as_ref() {
            "echo" => {}
            "big" => {
                return Ok(
                    CallToolResult::success(vec![ContentBlock::text("x".repeat(64 * 1024))])
                        .into(),
                );
            }
            "sleep" => {
                self.stat("started");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(ms)) => self.stat("done"),
                    _ = context.ct.cancelled() => {
                        self.stat("cancelled");
                        return Err(McpError::internal_error("cancelled", None));
                    }
                }
            }
            "sleep_ignore" => {
                self.stat("started");
                tokio::time::sleep(Duration::from_millis(ms)).await;
                self.stat("done");
            }
            "exit" => std::process::exit(0),
            "close_stdout" => {
                // SAFETY: closes this process's own stdout; later writes fail with EBADF.
                unsafe { libc::close(1) };
            }
            "half_exit" => {
                use std::io::Write;
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(br#"{"jsonrpc":"2.0","id":"#);
                let _ = out.flush();
                std::process::exit(0)
            }
            _ => return Err(McpError::invalid_params("unknown tool", None)),
        }
        Ok(CallToolResult::success(vec![ContentBlock::text("ok")]).into())
    }
}

#[tokio::test]
async fn probe_helper() -> anyhow::Result<()> {
    let Ok(transport) = std::env::var(HELPER_ENV) else {
        return Ok(());
    };
    let server = ProbeServer {
        stats: std::env::var_os(STATS_ENV).map(PathBuf::from),
    };
    let running = match transport.as_str() {
        "pipes" => server.serve(rmcp::transport::stdio_pipes()).await?,
        _ => server.serve(rmcp::transport::stdio()).await?,
    };
    running.waiting().await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// client-side probes: rmcp client over TokioChildProcess

fn tool(name: &'static str, ms: u64) -> CallToolRequestParams {
    CallToolRequestParams::new(name).with_arguments(
        json!({ "ms": ms })
            .as_object()
            .cloned()
            .expect("object"),
    )
}

async fn spawn_client(
    transport: &str,
    stats: &Path,
) -> anyhow::Result<(RunningService<RoleClient, ()>, u32)> {
    let (child, _) = TokioChildProcess::builder(helper_command(transport, stats))
        .stderr(Stdio::null())
        .spawn()?;
    let pid = child.id().expect("child pid");
    let client = ().serve(child).await?;
    Ok((client, pid))
}

/// Calls a tool; returns when it finished and how.
async fn timed_call(peer: Peer<RoleClient>, params: CallToolRequestParams) -> (Instant, String) {
    let outcome = match tokio::time::timeout(CAP, peer.call_tool(params)).await {
        Err(_) => "HUNG".to_string(),
        Ok(Ok(_)) => "ok".to_string(),
        Ok(Err(e)) => format!("err:{}", short_error(e)),
    };
    (Instant::now(), outcome)
}

/// A call is in flight when the child dies in some way; how long until the
/// call returns, the client service ends and the child is reaped.
async fn child_dies_mid_call(name: &str, trigger: &'static str) -> anyhow::Result<()> {
    let stats = stats_path(name);
    let (client, pid) = spawn_client("stdio", &stats).await?;
    let peer = client.peer().clone();
    let pending = tokio::spawn(timed_call(peer.clone(), tool("sleep", 60_000)));
    wait_stats(&stats, "started", 1, Duration::from_secs(5)).await;
    let t0 = Instant::now();
    let trigger_outcome = match trigger {
        "sigkill" => {
            // SAFETY: plain kill(2) on our own child.
            unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
            "sent".to_string()
        }
        tool_name => timed_call(peer.clone(), tool(tool_name, 0)).await.1,
    };
    let (done, outcome) = pending.await?;
    let call_ms = ms(done.saturating_duration_since(t0));
    let quit = tokio::time::timeout(CAP, client.waiting()).await;
    let quit_ms = ms(t0.elapsed());
    let quit = match quit {
        Err(_) => "HUNG".to_string(),
        Ok(r) => format!("{:?}", r.map_err(short_error)),
    };
    let gone = wait_pid_gone(pid, Duration::from_secs(15)).await;
    probe(
        name,
        &[
            ("trigger", trigger_outcome),
            ("pending_call", outcome),
            ("call_ms", call_ms),
            ("service_quit", quit),
            ("service_quit_ms", quit_ms),
            ("child_reaped_ms_after_quit", gone_ms(&gone)),
        ],
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c1_child_exits_mid_call() -> anyhow::Result<()> {
    child_dies_mid_call("c1_child_exits_mid_call", "exit").await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c2_child_sigkilled_mid_call() -> anyhow::Result<()> {
    child_dies_mid_call("c2_child_sigkilled_mid_call", "sigkill").await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c3_child_closes_stdout_mid_call() -> anyhow::Result<()> {
    child_dies_mid_call("c3_child_closes_stdout_mid_call", "close_stdout").await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c4_child_writes_half_line_and_exits() -> anyhow::Result<()> {
    child_dies_mid_call("c4_child_writes_half_line_and_exits", "half_exit").await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c5_many_calls_then_sigkill() -> anyhow::Result<()> {
    const N: usize = 500;
    let stats = stats_path("c5");
    let (client, pid) = spawn_client("stdio", &stats).await?;
    let peer = client.peer().clone();
    let mut calls = tokio::task::JoinSet::new();
    for _ in 0..N {
        calls.spawn(timed_call(peer.clone(), tool("sleep", 60_000)));
    }
    let (started, _) = wait_stats(&stats, "started", N, Duration::from_secs(15)).await;
    let t0 = Instant::now();
    // SAFETY: plain kill(2) on our own child.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    let (mut ok, mut err, mut hung, mut max) = (0, 0, 0, Duration::ZERO);
    while let Some(result) = calls.join_next().await {
        let (done, outcome) = result?;
        max = max.max(done.saturating_duration_since(t0));
        match outcome.as_str() {
            "ok" => ok += 1,
            "HUNG" => hung += 1,
            _ => err += 1,
        }
    }
    let quit = tokio::time::timeout(CAP, client.waiting()).await.is_ok();
    let gone = wait_pid_gone(pid, Duration::from_secs(15)).await;
    probe(
        "c5_many_calls_then_sigkill",
        &[
            ("calls", N.to_string()),
            ("started_before_kill", started.to_string()),
            ("ok", ok.to_string()),
            ("err", err.to_string()),
            ("hung", hung.to_string()),
            ("slowest_call_ms", ms(max)),
            ("service_quit", quit.to_string()),
            ("child_reaped", gone_ms(&gone)),
        ],
    );
    Ok(())
}

/// Spawn, initialize, one call, then end the client in some way, many times.
/// Afterwards count descriptors and children (alive and zombie).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c6_spawn_loop() -> anyhow::Result<()> {
    const N: usize = 200;
    for variant in ["cancel", "close", "drop", "drop_mid_call"] {
        let stats = stats_path("c6");
        let fds_before = open_fds();
        let children_before = our_children();
        let start = Instant::now();
        let mut failures = 0;
        let mut slowest_end = Duration::ZERO;
        for _ in 0..N {
            let (mut client, _pid) = match spawn_client("stdio", &stats).await {
                Ok(pair) => pair,
                Err(_) => {
                    failures += 1;
                    continue;
                }
            };
            if client.call_tool(tool("echo", 0)).await.is_err() {
                failures += 1;
            }
            let t = Instant::now();
            match variant {
                "cancel" => {
                    let _ = tokio::time::timeout(CAP, client.cancel()).await;
                }
                "close" => {
                    let _ = tokio::time::timeout(CAP, client.close()).await;
                }
                "drop" => drop(client),
                _ => {
                    let peer = client.peer().clone();
                    let call = tokio::spawn(async move {
                        let _ = peer.call_tool(tool("sleep", 60_000)).await;
                    });
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    drop(client);
                    let _ = tokio::time::timeout(CAP, call).await;
                }
            }
            slowest_end = slowest_end.max(t.elapsed());
        }
        let loop_ms = ms(start.elapsed());
        let fds_right_after = open_fds();
        let children_right_after = our_children();
        let (settle, children_settled) = wait_children_gone(Duration::from_secs(30)).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let fds_settled = open_fds();
        probe(
            "c6_spawn_loop",
            &[
                ("variant", variant.to_string()),
                ("iterations", N.to_string()),
                ("failures", failures.to_string()),
                ("loop_ms", loop_ms),
                ("slowest_end_ms", ms(slowest_end)),
                ("fds_before", fds_before.to_string()),
                ("fds_right_after", fds_right_after.to_string()),
                ("fds_settled", fds_settled.to_string()),
                ("children_before", format!("{children_before:?}")),
                ("children_right_after", format!("{children_right_after:?}")),
                ("children_settled(alive,zombie)", format!("{children_settled:?}")),
                ("settle_ms", ms(settle)),
            ],
        );
    }
    Ok(())
}

/// Many calls dropped by an outer timeout, and many with a request timeout:
/// do the server handlers see the cancellation, and how fast?
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c7_timeout_storm() -> anyhow::Result<()> {
    const N: usize = 1000;
    for variant in ["outer_timeout_drop", "request_timeout_option"] {
        let stats = stats_path("c7");
        let (client, pid) = spawn_client("stdio", &stats).await?;
        let peer = client.peer().clone();
        let t0 = Instant::now();
        let mut calls = tokio::task::JoinSet::new();
        for _ in 0..N {
            let peer = peer.clone();
            calls.spawn(async move {
                let timeout = Duration::from_millis(300);
                let result = match variant {
                    "outer_timeout_drop" => {
                        tokio::time::timeout(timeout, peer.call_tool(tool("sleep", 10_000)))
                            .await
                            .map(|_| ())
                            .map_err(|_| ())
                    }
                    _ => {
                        let handle = peer
                            .send_request_with_option(
                                ClientRequest::CallToolRequest(Request::new(tool(
                                    "sleep", 10_000,
                                ))),
                                PeerRequestOptions::with_timeout(timeout),
                            )
                            .await;
                        match handle {
                            Ok(handle) => match handle.await_response().await {
                                Ok(_) => Ok(()),
                                Err(_) => Err(()),
                            },
                            Err(_) => Err(()),
                        }
                    }
                };
                (Instant::now(), result)
            });
        }
        let mut slowest = Duration::ZERO;
        let mut timed_out = 0;
        while let Some(result) = calls.join_next().await {
            let (done, result) = result?;
            slowest = slowest.max(done.saturating_duration_since(t0));
            if result.is_err() {
                timed_out += 1;
            }
        }
        let started = count_stats(&stats, "started");
        let (cancelled, cancel_wait) =
            wait_stats(&stats, "cancelled", started, Duration::from_secs(10)).await;
        let echo_start = Instant::now();
        let echo = timed_call(peer.clone(), tool("echo", 0)).await.1;
        let echo_ms = ms(echo_start.elapsed());
        let end = Instant::now();
        let quit = tokio::time::timeout(CAP, client.cancel()).await.is_ok();
        let end_ms = ms(end.elapsed());
        let gone = wait_pid_gone(pid, Duration::from_secs(15)).await;
        probe(
            "c7_timeout_storm",
            &[
                ("variant", variant.to_string()),
                ("calls", N.to_string()),
                ("returned_err_or_timeout", timed_out.to_string()),
                ("slowest_return_ms", ms(slowest)),
                ("handlers_started", started.to_string()),
                ("handlers_saw_cancel", cancelled.to_string()),
                ("cancel_wait_ms", ms(cancel_wait)),
                ("echo_after", echo),
                ("echo_ms", echo_ms),
                ("client_cancel_ok", quit.to_string()),
                ("client_cancel_ms", end_ms),
                ("child_reaped", gone_ms(&gone)),
            ],
        );
    }
    Ok(())
}

/// The child never reads stdin, so the client's writes block once the pipe is
/// full. How long do cancel and the pending calls take?
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c8_child_never_reads_stdin() -> anyhow::Result<()> {
    for (variant, script) in [
        ("sleeps", "exec sleep 60"),
        ("ignores_sigterm", "trap '' TERM; sleep 60 & wait"),
    ] {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        let (child, _) = TokioChildProcess::builder(cmd)
            .stderr(Stdio::null())
            .spawn()?;
        let pid = child.id().expect("pid");
        let client = serve_directly::<RoleClient, _, _, _, _>((), child, None);
        let peer = client.peer().clone();
        let pad = "x".repeat(64 * 1024);
        let mut calls = tokio::task::JoinSet::new();
        for _ in 0..200 {
            let peer = peer.clone();
            let params = CallToolRequestParams::new("echo").with_arguments(
                json!({ "pad": pad })
                    .as_object()
                    .cloned()
                    .expect("object"),
            );
            calls.spawn(async move {
                let outcome = match tokio::time::timeout(CAP, peer.call_tool(params)).await {
                    Err(_) => "HUNG".to_string(),
                    Ok(Ok(_)) => "ok".to_string(),
                    Ok(Err(_)) => "err".to_string(),
                };
                (Instant::now(), outcome)
            });
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
        let t0 = Instant::now();
        let cancel = tokio::time::timeout(Duration::from_secs(30), client.cancel()).await;
        let cancel_ms = ms(t0.elapsed());
        let cancel = match cancel {
            Err(_) => "HUNG".to_string(),
            Ok(r) => format!("{:?}", r.map_err(short_error)),
        };
        let (mut err, mut hung, mut ok, mut slowest) = (0, 0, 0, Duration::ZERO);
        while let Some(result) = calls.join_next().await {
            let (done, outcome) = result?;
            slowest = slowest.max(done.saturating_duration_since(t0));
            match outcome.as_str() {
                "ok" => ok += 1,
                "HUNG" => hung += 1,
                _ => err += 1,
            }
        }
        let gone = wait_pid_gone(pid, Duration::from_secs(15)).await;
        probe(
            "c8_child_never_reads_stdin",
            &[
                ("variant", variant.to_string()),
                ("cancel", cancel),
                ("cancel_ms", cancel_ms),
                ("calls_ok", ok.to_string()),
                ("calls_err", err.to_string()),
                ("calls_hung", hung.to_string()),
                ("slowest_call_after_cancel_ms", ms(slowest)),
                ("child_reaped", gone_ms(&gone)),
            ],
        );
        // SAFETY: plain kill(2) on our own child's group, in case it survived.
        unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGKILL) };
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// server-side probes: raw JSON-RPC client driving the helper server

struct Raw {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: tokio::sync::mpsc::UnboundedReceiver<Value>,
    eof_at: Arc<Mutex<Option<Instant>>>,
}

impl Raw {
    fn spawn(transport: &str, stats: &Path) -> Raw {
        let mut child = helper_command(transport, stats)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn helper");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("stdout");
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let eof_at = Arc::new(Mutex::new(None));
        let eof = eof_at.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut line = Vec::new();
            loop {
                line.clear();
                match reader.read_until(b'\n', &mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if let Ok(value) = serde_json::from_slice::<Value>(&line)
                            && tx.send(value).is_err()
                        {
                            break;
                        }
                    }
                }
            }
            *eof.lock().expect("lock") = Some(Instant::now());
        });
        Raw {
            child,
            stdin,
            rx,
            eof_at,
        }
    }

    async fn send(&mut self, value: &Value) -> std::io::Result<()> {
        let mut bytes = serde_json::to_vec(value)?;
        bytes.push(b'\n');
        self.send_raw(&bytes).await
    }

    async fn send_raw(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        match self.stdin.as_mut() {
            Some(stdin) => stdin.write_all(bytes).await,
            None => Err(std::io::ErrorKind::BrokenPipe.into()),
        }
    }

    async fn init(&mut self) -> anyhow::Result<()> {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "probe", "version": "0.0.0" }
            }
        }))
        .await?;
        anyhow::ensure!(
            self.wait_id(0, Duration::from_secs(10)).await.is_some(),
            "no initialize response"
        );
        self.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
            .await?;
        Ok(())
    }

    /// Waits for the reply to `id`; other messages are dropped.
    async fn wait_id(&mut self, id: u64, cap: Duration) -> Option<Value> {
        let deadline = tokio::time::Instant::now() + cap;
        loop {
            let message = tokio::time::timeout_at(deadline, self.rx.recv())
                .await
                .ok()??;
            if message.get("id").and_then(Value::as_u64) == Some(id) {
                return Some(message);
            }
        }
    }

    /// Everything until stdout EOF (or the cap): replies, and the EOF time
    /// measured from `t0`.
    async fn drain_to_eof(&mut self, t0: Instant, cap: Duration) -> (Vec<Value>, String) {
        let deadline = tokio::time::Instant::now() + cap;
        let mut messages = Vec::new();
        loop {
            match tokio::time::timeout_at(deadline, self.rx.recv()).await {
                Ok(Some(message)) => messages.push(message),
                Ok(None) => break,
                Err(_) => return (messages, "NO_EOF".into()),
            }
        }
        let eof = self
            .eof_at
            .lock()
            .expect("lock")
            .map(|at| ms(at.saturating_duration_since(t0)))
            .unwrap_or_else(|| "?".into());
        (messages, eof)
    }

    async fn exit_ms(&mut self, t0: Instant, cap: Duration) -> String {
        match tokio::time::timeout(cap, self.child.wait()).await {
            Ok(_) => ms(t0.elapsed()),
            Err(_) => {
                let _ = self.child.kill().await;
                "HUNG".into()
            }
        }
    }
}

fn call(id: u64, name: &str, ms: u64) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": { "ms": ms } }
    })
}

fn reply_ids(messages: &[Value]) -> BTreeSet<u64> {
    messages
        .iter()
        .filter(|m| m.get("result").is_some() || m.get("error").is_some())
        .filter_map(|m| m.get("id").and_then(Value::as_u64))
        .collect()
}

/// Requests in flight when stdin closes: how many replies make it out, and
/// how long until stdout EOF and process exit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn s1_stdin_eof_with_requests_in_flight() -> anyhow::Result<()> {
    const N: u64 = 500;
    for transport in ["stdio", "pipes"] {
        for (tool_name, sleep_ms) in [("sleep", 300), ("sleep", 7_000), ("sleep_ignore", 60_000)]
        {
            let stats = stats_path("s1");
            let mut raw = Raw::spawn(transport, &stats);
            raw.init().await?;
            for id in 1..=N {
                raw.send(&call(id, tool_name, sleep_ms)).await?;
            }
            let (started, _) = wait_stats(&stats, "started", N as usize, Duration::from_secs(10)).await;
            let t0 = Instant::now();
            drop(raw.stdin.take());
            let (messages, eof_ms) = raw.drain_to_eof(t0, CAP).await;
            let exit_ms = raw.exit_ms(t0, CAP).await;
            let replies = reply_ids(&messages);
            let answered = (1..=N).filter(|id| replies.contains(id)).count();
            probe(
                "s1_stdin_eof_with_requests_in_flight",
                &[
                    ("transport", transport.to_string()),
                    ("tool", format!("{tool_name}({sleep_ms}ms)")),
                    ("requests", N.to_string()),
                    ("started", started.to_string()),
                    ("answered", answered.to_string()),
                    ("handlers_done", count_stats(&stats, "done").to_string()),
                    ("handlers_cancelled", count_stats(&stats, "cancelled").to_string()),
                    ("stdout_eof_ms", eof_ms),
                    ("exit_ms", exit_ms),
                ],
            );
        }
    }
    Ok(())
}

/// Bad input then EOF: a half line, a huge line without newline, a huge line
/// with newline followed by a normal call, invalid UTF-8.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn s2_bad_input() -> anyhow::Result<()> {
    for transport in ["stdio", "pipes"] {
        // half line, then EOF
        {
            let stats = stats_path("s2");
            let mut raw = Raw::spawn(transport, &stats);
            raw.init().await?;
            raw.send_raw(br#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ec"#)
                .await?;
            let t0 = Instant::now();
            drop(raw.stdin.take());
            let (_, eof_ms) = raw.drain_to_eof(t0, CAP).await;
            let exit_ms = raw.exit_ms(t0, CAP).await;
            probe(
                "s2_half_line_then_eof",
                &[
                    ("transport", transport.to_string()),
                    ("stdout_eof_ms", eof_ms),
                    ("exit_ms", exit_ms),
                ],
            );
        }
        // 20 MiB without a newline, then EOF
        {
            let stats = stats_path("s2");
            let mut raw = Raw::spawn(transport, &stats);
            raw.init().await?;
            let t_write = Instant::now();
            raw.send_raw(
                br#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"echo","arguments":{"pad":""#,
            )
            .await?;
            raw.send_raw(&vec![b'x'; 20 * 1024 * 1024]).await?;
            let write_ms = ms(t_write.elapsed());
            let t0 = Instant::now();
            drop(raw.stdin.take());
            let (messages, eof_ms) = raw.drain_to_eof(t0, CAP).await;
            let exit_ms = raw.exit_ms(t0, CAP).await;
            probe(
                "s2_huge_line_no_newline_then_eof",
                &[
                    ("transport", transport.to_string()),
                    ("write_ms", write_ms),
                    ("replies", reply_ids(&messages).len().to_string()),
                    ("stdout_eof_ms", eof_ms),
                    ("exit_ms", exit_ms),
                ],
            );
        }
        // 20 MiB line with a newline, then a normal call
        {
            let stats = stats_path("s2");
            let mut raw = Raw::spawn(transport, &stats);
            raw.init().await?;
            raw.send_raw(
                br#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"echo","arguments":{"pad":""#,
            )
            .await?;
            raw.send_raw(&vec![b'x'; 20 * 1024 * 1024]).await?;
            raw.send_raw(b"\"}}}\n").await?;
            raw.send(&call(10, "echo", 0)).await?;
            let big = raw.wait_id(9, Duration::from_secs(10)).await;
            let after = raw.wait_id(10, Duration::from_secs(10)).await;
            probe(
                "s2_huge_line_then_call",
                &[
                    ("transport", transport.to_string()),
                    (
                        "huge_reply",
                        big.map(|m| {
                            m.get("error")
                                .map(|e| format!("error {}", e["code"]))
                                .unwrap_or_else(|| "result".into())
                        })
                        .unwrap_or_else(|| "NONE".into()),
                    ),
                    ("next_call_answered", after.is_some().to_string()),
                ],
            );
        }
        // invalid UTF-8 inside a string, then a normal call
        {
            let stats = stats_path("s2");
            let mut raw = Raw::spawn(transport, &stats);
            raw.init().await?;
            raw.send_raw(
                b"{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"echo\",\"arguments\":{\"s\":\"\xff\xfe\"}}}\n",
            )
            .await?;
            raw.send_raw(b"\xff\xfe\xfd\n").await?;
            raw.send(&call(12, "echo", 0)).await?;
            let bad = raw.wait_id(11, Duration::from_secs(3)).await;
            let after = raw.wait_id(12, Duration::from_secs(10)).await;
            probe(
                "s2_invalid_utf8",
                &[
                    ("transport", transport.to_string()),
                    (
                        "bad_request_reply",
                        bad.map(|m| {
                            m.get("error")
                                .map(|e| format!("error {}", e["code"]))
                                .unwrap_or_else(|| "result".into())
                        })
                        .unwrap_or_else(|| "NONE".into()),
                    ),
                    ("next_call_answered", after.is_some().to_string()),
                ],
            );
        }
    }
    Ok(())
}

/// Many requests, then a cancellation for each: do handlers see it, do any
/// replies for cancelled ids go out, and is the server still responsive?
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn s3_cancel_storm() -> anyhow::Result<()> {
    const N: u64 = 1000;
    for transport in ["stdio", "pipes"] {
        let stats = stats_path("s3");
        let mut raw = Raw::spawn(transport, &stats);
        raw.init().await?;
        for id in 1000..1000 + N {
            raw.send(&call(id, "sleep", 10_000)).await?;
        }
        let (started, start_wait) =
            wait_stats(&stats, "started", N as usize, Duration::from_secs(10)).await;
        let t0 = Instant::now();
        for id in 1000..1000 + N {
            raw.send(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": { "requestId": id, "reason": "probe" }
            }))
            .await?;
        }
        raw.send(&call(5000, "echo", 0)).await?;
        let echo = raw.wait_id(5000, Duration::from_secs(10)).await.is_some();
        let echo_ms = ms(t0.elapsed());
        let (cancelled, cancel_ms) =
            wait_stats(&stats, "cancelled", N as usize, Duration::from_secs(10)).await;
        // Anything already queued for the cancelled ids?
        tokio::time::sleep(Duration::from_millis(500)).await;
        let mut leaked = 0;
        while let Ok(message) = raw.rx.try_recv() {
            if message
                .get("id")
                .and_then(Value::as_u64)
                .is_some_and(|id| (1000..1000 + N).contains(&id))
            {
                leaked += 1;
            }
        }
        let t_end = Instant::now();
        drop(raw.stdin.take());
        let exit_ms = raw.exit_ms(t_end, CAP).await;
        probe(
            "s3_cancel_storm",
            &[
                ("transport", transport.to_string()),
                ("requests", N.to_string()),
                ("started", started.to_string()),
                ("start_wait_ms", ms(start_wait)),
                ("echo_after_cancels", echo.to_string()),
                ("echo_ms_from_first_cancel", echo_ms),
                ("handlers_saw_cancel", cancelled.to_string()),
                ("cancel_seen_ms", ms(cancel_ms)),
                ("replies_for_cancelled_ids", leaked.to_string()),
                ("exit_ms_after_eof", exit_ms),
            ],
        );
    }
    Ok(())
}

/// The client never reads stdout and the server has large replies to write.
/// After stdin closes, does the server process exit?
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn s4_stdout_not_read() -> anyhow::Result<()> {
    for transport in ["stdio", "pipes"] {
        let stats = stats_path("s4");
        let mut child = helper_command(transport, &stats)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut stdin = child.stdin.take().expect("stdin");
        // Keep stdout open but never read it.
        let _stdout = child.stdout.take().expect("stdout");
        let mut init = serde_json::to_vec(&json!({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "probe", "version": "0.0.0" }
            }
        }))?;
        init.push(b'\n');
        stdin.write_all(&init).await?;
        stdin
            .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
            .await?;
        for id in 1..=100u64 {
            let mut line = serde_json::to_vec(&call(id, "big", 0))?;
            line.push(b'\n');
            stdin.write_all(&line).await?;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
        let t0 = Instant::now();
        drop(stdin);
        let exit = match tokio::time::timeout(Duration::from_secs(30), child.wait()).await {
            Ok(_) => ms(t0.elapsed()),
            Err(_) => "HUNG_30s".into(),
        };
        let _ = child.kill().await;
        probe(
            "s4_stdout_not_read_then_stdin_eof",
            &[("transport", transport.to_string()), ("exit_ms", exit)],
        );
    }
    Ok(())
}

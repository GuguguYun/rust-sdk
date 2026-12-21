//! A request answered with `202 Accepted` can get its response only on the
//! standalone GET stream. Without that stream, or after it closes, the request
//! must fail instead of waiting forever.
//!
//! A local axum mock answers `ping` with 202; the GET listener differs per test.

#![cfg(all(
    feature = "client",
    feature = "transport-streamable-http-client",
    feature = "transport-streamable-http-client-reqwest",
    not(feature = "local")
))]

use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::{Body, Bytes},
    extract::State,
    response::Response,
    routing::any,
};
use futures::StreamExt;
use http::{HeaderValue, Method, StatusCode, header::CONTENT_TYPE};
use rmcp::{
    RoleClient, ServiceError,
    model::{ClientConfig, ClientRequest, PingRequest, ServerResult},
    service::{ClientLifecycleMode, RunningService, serve_client_with_lifecycle},
    transport::{
        StreamableHttpClientTransport, common::client_side_sse::FixedInterval,
        streamable_http_client::StreamableHttpClientTransportConfig,
    },
};
use serde_json::{Value, json};
use tokio::sync::watch;

const WAIT_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
enum Listener {
    /// No session ID, so the client opens no standalone stream.
    Stateless,
    /// GET answers 405.
    NotSupported,
    /// The first GET stream ends once the ping is accepted; later GETs answer 405.
    EndsThenNotSupported,
    /// The GET stream delivers the response to the accepted ping.
    Delivers,
}

#[derive(Clone)]
struct Mock {
    listener: Listener,
    gets: Arc<AtomicUsize>,
    ping_id: Arc<watch::Sender<Option<Value>>>,
}

fn status(code: StatusCode) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = code;
    response
}

/// An SSE stream that waits for the accepted ping, then either delivers its
/// response and stays open, or ends.
fn listener_stream(mut ping_id: watch::Receiver<Option<Value>>, deliver: bool) -> Response {
    let first = futures::stream::once(async move {
        ping_id
            .wait_for(Option::is_some)
            .await
            .expect("ping id sender stays alive");
        let id = ping_id.borrow().clone();
        let event = if deliver {
            format!(
                "data: {}\n\n",
                json!({ "jsonrpc": "2.0", "id": id, "result": {} })
            )
        } else {
            ": closing\n\n".to_owned()
        };
        Ok::<_, io::Error>(Bytes::from(event))
    });
    let body = if deliver {
        Body::from_stream(first.chain(futures::stream::pending()))
    } else {
        Body::from_stream(first)
    };
    let mut response = Response::new(body);
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    response
}

async fn handler(State(mock): State<Mock>, method: Method, body: Bytes) -> Response {
    if method == Method::GET {
        let previous_gets = mock.gets.fetch_add(1, Ordering::SeqCst);
        return match mock.listener {
            Listener::Stateless | Listener::NotSupported => {
                status(StatusCode::METHOD_NOT_ALLOWED)
            }
            Listener::EndsThenNotSupported if previous_gets > 0 => {
                status(StatusCode::METHOD_NOT_ALLOWED)
            }
            Listener::EndsThenNotSupported => listener_stream(mock.ping_id.subscribe(), false),
            Listener::Delivers => listener_stream(mock.ping_id.subscribe(), true),
        };
    }
    if method == Method::DELETE {
        return status(StatusCode::OK);
    }
    let value: Value = serde_json::from_slice(&body).expect("JSON-RPC body");
    match value["method"].as_str() {
        Some("initialize") => {
            let body = json!({
                "jsonrpc": "2.0",
                "id": value["id"].clone(),
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "serverInfo": { "name": "accepted", "version": "1" }
                }
            });
            let mut response = Response::new(Body::from(body.to_string()));
            response
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            if !matches!(mock.listener, Listener::Stateless) {
                response
                    .headers_mut()
                    .insert("mcp-session-id", HeaderValue::from_static("session-1"));
            }
            response
        }
        Some("ping") => {
            mock.ping_id.send_replace(Some(value["id"].clone()));
            status(StatusCode::ACCEPTED)
        }
        _ => status(StatusCode::ACCEPTED),
    }
}

async fn start(
    listener: Listener,
) -> anyhow::Result<(
    RunningService<RoleClient, ClientConfig>,
    tokio::task::JoinHandle<()>,
)> {
    let mock = Mock {
        listener,
        gets: Arc::default(),
        ping_id: Arc::new(watch::channel(None).0),
    };
    let tcp = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let addr = tcp.local_addr()?;
    let server = tokio::spawn(async move {
        let app = Router::new().route("/mcp", any(handler)).with_state(mock);
        axum::serve(tcp, app).await.expect("mock server");
    });
    let mut config = StreamableHttpClientTransportConfig::with_uri(format!("http://{addr}/mcp"));
    let mut retry = FixedInterval::default();
    retry.duration = Duration::from_millis(1);
    config.retry_config = Arc::new(retry);
    let client = serve_client_with_lifecycle(
        ClientConfig::default(),
        StreamableHttpClientTransport::from_config(config),
        ClientLifecycleMode::Initialize,
    )
    .await?;
    Ok((client, server))
}

async fn accepted_ping(listener: Listener) -> anyhow::Result<Result<ServerResult, ServiceError>> {
    let (client, server) = start(listener).await?;
    let result = tokio::time::timeout(
        WAIT_TIMEOUT,
        client
            .peer()
            .send_request(ClientRequest::PingRequest(PingRequest::default())),
    )
    .await;
    let _ = client.cancel().await;
    server.abort();
    result.map_err(|_| anyhow::anyhow!("the accepted ping must resolve instead of hanging"))
}

#[tokio::test]
async fn accepted_request_fails_without_standalone_stream() -> anyhow::Result<()> {
    let error = accepted_ping(Listener::Stateless)
        .await?
        .expect_err("no stream can deliver the response");
    assert!(error.to_string().contains("202 Accepted"), "{error}");
    Ok(())
}

#[tokio::test]
async fn accepted_request_fails_when_server_does_not_support_get() -> anyhow::Result<()> {
    accepted_ping(Listener::NotSupported)
        .await?
        .expect_err("no stream can deliver the response");
    Ok(())
}

#[tokio::test]
async fn accepted_request_fails_when_standalone_stream_closes() -> anyhow::Result<()> {
    accepted_ping(Listener::EndsThenNotSupported)
        .await?
        .expect_err("the stream closed before delivering the response");
    Ok(())
}

#[tokio::test]
async fn accepted_request_completes_on_standalone_stream() -> anyhow::Result<()> {
    let result = accepted_ping(Listener::Delivers).await?;
    assert!(
        matches!(result, Ok(ServerResult::EmptyResult(_))),
        "{result:?}"
    );
    Ok(())
}

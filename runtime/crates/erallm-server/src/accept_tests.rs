//! Tests for blocking `accept()` hardening: wake address selection across IPv4/IPv6/specific
//! binds, transient vs resource accept error handling, burst saturation shutdown, and recovery
//! after client disconnects.

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use erallm_runtime::{GenerationDriver, MockStepDevice, ModelConfig};
use erallm_tokenizer::synthetic_byte_tokenizer;

use crate::{
    is_transient_accept_err, serve_listener_with_shutdown, shutdown_wake_addrs_for_addr,
    ServerState,
};

fn make_state(name: &str) -> ServerState {
    let tok = Arc::new(synthetic_byte_tokenizer().expect("synthetic tokenizer"));
    let eos = tok.default_eos_ids();
    let scripted = tok.encode("ok<|im_end|>", true);
    let dev = MockStepDevice::new(name, ModelConfig::qwen4_35b(), eos, scripted);
    ServerState::new(Arc::new(GenerationDriver::new(Box::new(dev))), tok)
}

fn get_health_status(addr: SocketAddr) -> u16 {
    let mut c = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("connect");
    let _ = c.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let _ = c.flush();
    let mut buf = Vec::new();
    let _ = c.read_to_end(&mut buf);
    let text = String::from_utf8(buf).expect("utf8 response");
    text.lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("http status code")
}

#[test]
fn shutdown_wake_addrs_covers_loopback_unspecified_and_specific_binds() {
    let v4_lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080);
    assert_eq!(shutdown_wake_addrs_for_addr(v4_lo), vec![v4_lo]);

    let v4_lo_alt = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)), 8081);
    assert_eq!(shutdown_wake_addrs_for_addr(v4_lo_alt), vec![v4_lo_alt]);

    let v6_lo = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8082);
    assert_eq!(shutdown_wake_addrs_for_addr(v6_lo), vec![v6_lo]);

    let v4_any = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8083);
    assert_eq!(
        shutdown_wake_addrs_for_addr(v4_any),
        vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8083)]
    );

    let v6_any = SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8084);
    assert_eq!(
        shutdown_wake_addrs_for_addr(v6_any),
        vec![
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8084),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8084),
        ]
    );

    // Specific non-loopback addresses and IPv4-mapped IPv6 fall back to non-blocking polling.
    let v4_lan = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 20, 30, 40)), 8085);
    assert!(shutdown_wake_addrs_for_addr(v4_lan).is_empty());

    let v6_global = SocketAddr::new(IpAddr::V6("2001:db8::1".parse().unwrap()), 8086);
    assert!(shutdown_wake_addrs_for_addr(v6_global).is_empty());

    let v6_mapped = SocketAddr::new(IpAddr::V6("::ffff:127.0.0.1".parse().unwrap()), 8087);
    assert!(shutdown_wake_addrs_for_addr(v6_mapped).is_empty());
}

#[test]
fn transient_accept_error_classification_matches_platform_semantics() {
    assert!(is_transient_accept_err(&io::Error::new(
        io::ErrorKind::Interrupted,
        "EINTR"
    )));
    assert!(is_transient_accept_err(&io::Error::new(
        io::ErrorKind::ConnectionAborted,
        "ECONNABORTED"
    )));
    assert!(is_transient_accept_err(&io::Error::new(
        io::ErrorKind::ConnectionReset,
        "ECONNRESET / WSAECONNRESET"
    )));

    assert!(!is_transient_accept_err(&io::Error::new(
        io::ErrorKind::WouldBlock,
        "EAGAIN"
    )));
    assert!(!is_transient_accept_err(&io::Error::other(
        "EMFILE / ENFILE"
    )));
}

#[test]
fn already_set_shutdown_returns_immediately_without_accepting() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(true));
    let t0 = Instant::now();
    serve_listener_with_shutdown(
        listener,
        make_state("pre-shutdown"),
        shutdown,
        Duration::from_secs(1),
    )
    .expect("serve returns ok");
    assert!(t0.elapsed() < Duration::from_millis(200));
    assert!(TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_err());
}

#[test]
fn blocking_accept_serves_and_shuts_down_promptly_on_wildcard_v4_and_ipv6() {
    // Wildcard IPv4 (0.0.0.0:0) wakes via 127.0.0.1:port.
    let listener = TcpListener::bind("0.0.0.0:0").expect("bind 0.0.0.0");
    let port = listener.local_addr().unwrap().port();
    let connect_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let shutdown = Arc::new(AtomicBool::new(false));
    let sh_bg = Arc::clone(&shutdown);
    let state = make_state("wildcard-v4");
    let h = std::thread::spawn(move || {
        serve_listener_with_shutdown(listener, state, sh_bg, Duration::from_secs(2))
    });

    assert_eq!(get_health_status(connect_addr), 200);
    let t0 = Instant::now();
    shutdown.store(true, Ordering::Release);
    h.join().expect("join v4").expect("serve v4 ok");
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "0.0.0.0 shutdown took {:?}",
        t0.elapsed()
    );
    assert!(TcpStream::connect_timeout(&connect_addr, Duration::from_millis(100)).is_err());

    // IPv6 loopback ([::1]:0) and wildcard ([::]:0) when IPv6 is available on the host.
    if let Ok(v6_listener) = TcpListener::bind("[::1]:0") {
        let v6_addr = v6_listener.local_addr().unwrap();
        let sh = Arc::new(AtomicBool::new(false));
        let sh_bg = Arc::clone(&sh);
        let st = make_state("v6-loopback");
        let h6 = std::thread::spawn(move || {
            serve_listener_with_shutdown(v6_listener, st, sh_bg, Duration::from_secs(2))
        });
        assert_eq!(get_health_status(v6_addr), 200);
        let t0 = Instant::now();
        sh.store(true, Ordering::Release);
        h6.join().expect("join v6").expect("serve v6 ok");
        assert!(t0.elapsed() < Duration::from_secs(1));
    }

    if let Ok(v6_any) = TcpListener::bind("[::]:0") {
        let sh = Arc::new(AtomicBool::new(false));
        let sh_bg = Arc::clone(&sh);
        let st = make_state("v6-any");
        let h6 = std::thread::spawn(move || {
            serve_listener_with_shutdown(v6_any, st, sh_bg, Duration::from_secs(2))
        });
        std::thread::sleep(Duration::from_millis(15));
        let t0 = Instant::now();
        sh.store(true, Ordering::Release);
        h6.join().expect("join v6-any").expect("serve v6-any ok");
        assert!(t0.elapsed() < Duration::from_secs(1));
    }
}

#[test]
fn server_continues_accepting_after_aborted_clients_and_shuts_down_under_burst() {
    // 1. Abruptly dropped connections do not stall or break subsequent accepts.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sh_bg = Arc::clone(&shutdown);
    let state = make_state("aborted-clients");
    let h = std::thread::spawn(move || {
        serve_listener_with_shutdown(listener, state, sh_bg, Duration::from_secs(1))
    });
    for _ in 0..8 {
        if let Ok(c) = TcpStream::connect_timeout(&addr, Duration::from_secs(1)) {
            drop(c);
        }
    }
    assert_eq!(get_health_status(addr), 200);
    shutdown.store(true, Ordering::Release);
    h.join().expect("join aborted").expect("serve aborted ok");

    // 2. Saturated connection cap + burst of queued sockets still shuts down promptly.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let state = make_state("burst-shutdown").with_max_concurrent_conns(2);
    let shutdown = Arc::new(AtomicBool::new(false));
    let sh_bg = Arc::clone(&shutdown);
    let h = std::thread::spawn(move || {
        serve_listener_with_shutdown(listener, state, sh_bg, Duration::from_millis(150))
    });

    let mut held = Vec::new();
    for _ in 0..16 {
        if let Ok(c) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
            held.push(c);
        }
    }
    let t0 = Instant::now();
    shutdown.store(true, Ordering::Release);
    h.join().expect("join burst").expect("serve burst ok");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "burst shutdown took {:?}",
        t0.elapsed()
    );
    drop(held);
    assert!(TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_err());
}

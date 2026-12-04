//! Open the site in the default browser once it is listening.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::process::{Command, Stdio};

/// The address a browser on this computer should open. A wildcard listen address
/// (0.0.0.0 or ::) is not one a browser can visit, so it becomes 127.0.0.1.
pub fn page_url(addr: SocketAddr) -> String {
    let ip = if addr.ip().is_unspecified() { IpAddr::V4(Ipv4Addr::LOCALHOST) } else { addr.ip() };
    format!("http://{}/", SocketAddr::new(ip, addr.port()))
}

/// Whether to open the browser: on unless TTS_OPEN_BROWSER is 0, false, no or off.
pub fn wanted(setting: Option<&str>) -> bool {
    !matches!(setting.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("0" | "false" | "no" | "off"))
}

/// Ask the operating system to open `url`. Best effort: without a browser (a server, a
/// container) nothing happens, and the address printed at start still works.
pub fn open(url: &str) {
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    } else if cfg!(target_os = "macos") {
        let mut c = Command::new("open");
        c.arg(url);
        c
    } else {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    let _ = cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_addresses_open_as_localhost() {
        assert_eq!(page_url("0.0.0.0:8000".parse().unwrap()), "http://127.0.0.1:8000/");
        assert_eq!(page_url("[::]:8000".parse().unwrap()), "http://127.0.0.1:8000/");
    }

    #[test]
    fn specific_addresses_are_kept() {
        assert_eq!(page_url("127.0.0.1:8123".parse().unwrap()), "http://127.0.0.1:8123/");
        assert_eq!(page_url("192.168.1.5:8000".parse().unwrap()), "http://192.168.1.5:8000/");
        assert_eq!(page_url("[::1]:8000".parse().unwrap()), "http://[::1]:8000/");
    }

    #[test]
    fn on_unless_turned_off() {
        assert!(wanted(None));
        assert!(wanted(Some("1")));
        assert!(wanted(Some("")));
        for off in ["0", "false", "No", " off "] {
            assert!(!wanted(Some(off)), "{off}");
        }
    }
}

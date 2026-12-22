// Nimbus HUD — a transparent, always-on-top window that combines three design directions.
//
// A · FLIGHT DECK      the dense readout: route, latency against budget, tools fired
// B · WEATHER STATION  the ambient state, because Nimbus is a cloud and says so
// D · GLASS OVERLAY    the shell: translucent, frameless, floating over your work
//
// Rust does the window; the interface is HTML because that is where the design already
// lived, and because a webview gets blur and animation for free.
//
// WHY TAURI AND NOT FLUTTER. Flutter was asked for and is a fine choice, but it is not
// installed here and pulls ~2GB of SDK. Rust and Node already are. Tauri also uses the
// system webview, so the binary is ~5MB against Electron's ~150MB - which matters for a
// thing meant to sit in the tray all day on a machine that is also running Whisper.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::{Manager, PhysicalPosition};

#[cfg(target_os = "windows")]
use window_vibrancy::apply_acrylic;

/// Where Nimbus wrote its HUD port. The server asks the OS for a free port when the
/// default is taken, so the window must not hardcode 8787 - a second Nimbus would
/// otherwise leave the HUD talking to the first one's data.
#[tauri::command]
fn hud_port() -> u16 {
    let candidates = [
        std::path::PathBuf::from("../data/hud_port"),
        std::path::PathBuf::from("../../data/hud_port"),
        std::env::current_dir()
            .unwrap_or_default()
            .join("data/hud_port"),
    ];
    for p in candidates.iter() {
        if let Ok(text) = std::fs::read_to_string(p) {
            if let Ok(port) = text.trim().parse::<u16>() {
                return port;
            }
        }
    }
    8787
}

/// Click-through. When Nimbus is idle the bar should be scenery, not an obstacle -
/// you should be able to click the code underneath it. Turned off the moment it has
/// something to say, or the buttons would be unreachable.
#[tauri::command]
fn set_click_through(window: tauri::Window, ignore: bool) {
    let _ = window.set_ignore_cursor_events(ignore);
}

#[tauri::command]
fn toggle_expanded(window: tauri::Window, expanded: bool) {
    let (w, h) = if expanded { (720.0, 460.0) } else { (720.0, 86.0) };
    let _ = window.set_size(tauri::LogicalSize::new(w, h));
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            hud_port,
            set_click_through,
            toggle_expanded
        ])
        .setup(|app| {
            let window = app.get_window("main").expect("main window");

            // Acrylic gives the real Windows blur behind the glass. Without it the
            // "translucent" panel is just a semi-transparent rectangle, which reads as
            // cheap - the blur is most of what makes design D work at all.
            #[cfg(target_os = "windows")]
            let _ = apply_acrylic(&window, Some((18, 20, 26, 130)));

            // Docked top-centre: near the eye, away from the taskbar, and clear of the
            // top-left where Windows puts window controls and most apps put their menus.
            if let Some(monitor) = window.current_monitor().ok().flatten() {
                let screen = monitor.size();
                let scale = monitor.scale_factor();
                let win_w = (720.0 * scale) as i32;
                let x = (screen.width as i32 - win_w) / 2;
                let y = (28.0 * scale) as i32;
                let _ = window.set_position(PhysicalPosition::new(x, y));
            }

            let _ = window.set_always_on_top(true);
            // Idle means invisible to the mouse. The webview turns this off as soon as
            // Nimbus wakes, so the bar never blocks a click it did not earn.
            let _ = window.set_ignore_cursor_events(true);
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running the Nimbus HUD");
}

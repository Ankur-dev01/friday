// FRIDAY's on-screen orb: a small transparent window that floats above everything.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::{Manager, PhysicalPosition};

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let win = app
                .get_webview_window("orb")
                .expect("orb window is defined in tauri.conf.json");
            // Start in the bottom-right corner, just above the taskbar.
            if let Ok(Some(monitor)) = win.current_monitor() {
                let screen = monitor.size();
                let origin = monitor.position();
                let size = win.outer_size()?;
                let x = origin.x + screen.width as i32 - size.width as i32 - 24;
                let y = origin.y + screen.height as i32 - size.height as i32 - 80;
                let _ = win.set_position(PhysicalPosition::new(x, y));
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running the FRIDAY overlay");
}

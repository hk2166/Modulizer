#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::Deserialize;
use std::{
    fs,
    io::{BufRead, BufReader, Read},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::Mutex,
};
use tauri::{Manager, State};
use tauri_plugin_log::log;
use tauri_plugin_shell::{process::CommandEvent, ShellExt};

#[derive(Default)]
struct BackendState {
    child: Mutex<Option<BackendChild>>,
    port_file: Mutex<Option<PathBuf>>,
}

enum BackendChild {
    Std(Child),
    Sidecar(tauri_plugin_shell::process::CommandChild),
}

impl BackendChild {
    fn kill(self) {
        match self {
            BackendChild::Std(mut child) => {
                let _ = child.kill();
                let _ = child.wait();
            }
            BackendChild::Sidecar(child) => {
                let _ = child.kill();
            }
        }
    }
}

#[derive(Deserialize)]
struct PortFile {
    base_url: String,
    #[serde(default)]
    frontend_url: Option<String>,
}

fn read_port_file(state: &State<'_, BackendState>) -> Result<PortFile, String> {
    let port_file = state
        .port_file
        .lock()
        .map_err(|_| "Backend state is unavailable".to_string())?
        .clone()
        .ok_or_else(|| "Backend has not started yet".to_string())?;

    let raw = fs::read_to_string(&port_file)
        .map_err(|_| format!("Backend is still starting ({})", port_file.display()))?;
    serde_json::from_str(&raw).map_err(|err| format!("Invalid backend port file: {err}"))
}

#[tauri::command]
fn backend_url(state: State<'_, BackendState>) -> Result<String, String> {
    Ok(read_port_file(&state)?.base_url)
}

#[tauri::command]
fn frontend_url(state: State<'_, BackendState>) -> Result<String, String> {
    read_port_file(&state)?
        .frontend_url
        .ok_or_else(|| "Frontend port not published yet".to_string())
}

/// Read a child's output line by line and forward it to the app log.
///
/// The sidecar's stdout/stderr are pipes; if nobody reads them, the OS pipe
/// buffer (~64 KB) fills and the Python process blocks on its next print.
/// Bytes are decoded lossily so a non-UTF-8 line can't stop the draining.
fn forward_output<R: Read + Send + 'static>(reader: R, stream: &'static str) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(reader);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => log::info!(
                    target: "sidecar",
                    "[{stream}] {}",
                    String::from_utf8_lossy(&buf).trim_end()
                ),
            }
        }
    });
}

/// Spawn a std child with its output drained into the log.
fn spawn_drained(mut command: Command) -> std::io::Result<Child> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(stdout) = child.stdout.take() {
        forward_output(stdout, "stdout");
    }
    if let Some(stderr) = child.stderr.take() {
        forward_output(stderr, "stderr");
    }
    Ok(child)
}

fn start_backend(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let state = app.state::<BackendState>();
    let app_data_dir = app.path().app_data_dir()?;
    let runtime_dir = app_data_dir.join("runtime");
    fs::create_dir_all(&runtime_dir)?;
    let port_file = runtime_dir.join("backend-port.json");
    let _ = fs::remove_file(&port_file);

    *state.port_file.lock().expect("backend port file lock poisoned") = Some(port_file.clone());

    let child = if let Ok(path) = std::env::var("VOICEFORGE_SIDECAR_PATH") {
        let mut command = Command::new(path);
        command
            .env("VOICEFORGE_PORT_FILE", &port_file)
            .env("VOICEFORGE_BACKEND_PORT", "0");
        BackendChild::Std(spawn_drained(command)?)
    } else if cfg!(debug_assertions) {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .ok_or("Could not resolve repository root")?
            .to_path_buf();
        let venv_python = repo_root.join("venv").join("bin").join("python");
        let python = if venv_python.exists() {
            venv_python
        } else {
            PathBuf::from("python3")
        };
        let mut command = Command::new(python);
        command
            .arg("-m")
            .arg("backend.sidecar")
            .current_dir(repo_root)
            .env("VOICEFORGE_PORT_FILE", &port_file)
            .env("VOICEFORGE_BACKEND_PORT", "0");
        BackendChild::Std(spawn_drained(command)?)
    } else {
        let (mut rx, child) = app
            .shell()
            .sidecar("voiceforge-sidecar")?
            .env("VOICEFORGE_PORT_FILE", port_file)
            .env("VOICEFORGE_BACKEND_PORT", "0")
            .spawn()?;
        // Forward the sidecar's output to the app log so backend and Gradio
        // errors in a packaged build are visible instead of silently dropped.
        tauri::async_runtime::spawn(async move {
            while let Some(event) = rx.recv().await {
                match event {
                    CommandEvent::Stdout(line) => log::info!(
                        target: "sidecar",
                        "[stdout] {}",
                        String::from_utf8_lossy(&line).trim_end()
                    ),
                    CommandEvent::Stderr(line) => log::info!(
                        target: "sidecar",
                        "[stderr] {}",
                        String::from_utf8_lossy(&line).trim_end()
                    ),
                    CommandEvent::Error(err) => log::error!(target: "sidecar", "{err}"),
                    CommandEvent::Terminated(payload) => log::warn!(
                        target: "sidecar",
                        "sidecar exited (code {:?}, signal {:?})",
                        payload.code,
                        payload.signal
                    ),
                    _ => {}
                }
            }
        });
        BackendChild::Sidecar(child)
    };

    *state.child.lock().expect("backend child lock poisoned") = Some(child);
    Ok(())
}

fn stop_backend(state: &BackendState) {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(child) = guard.take() {
            child.kill();
        }
    }

    if let Ok(port_file) = state.port_file.lock() {
        if let Some(port_file) = port_file.as_ref() {
            let _ = fs::remove_file(port_file);
        }
    }
}

fn main() {
    tauri::Builder::default()
        .manage(BackendState::default())
        .plugin(tauri_plugin_log::Builder::new().build())
        .plugin(tauri_plugin_shell::init())
        .invoke_handler(tauri::generate_handler![backend_url, frontend_url])
        .setup(|app| {
            start_backend(app)?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                let state = window.state::<BackendState>();
                stop_backend(&state);
            }
        })
        .build(tauri::generate_context!())
        .expect("error while running VoiceForge")
        .run(|app_handle, event| {
            if matches!(event, tauri::RunEvent::ExitRequested { .. }) {
                let state = app_handle.state::<BackendState>();
                stop_backend(&state);
            }
        });
}

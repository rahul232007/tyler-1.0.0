use serde::{Deserialize, Serialize};
use std::time::Duration;
use tauri::{AppHandle, Manager};

#[derive(Deserialize, Serialize)]
struct AuthTokens {
    access_token: String,
    refresh_token: Option<String>,
}

#[cfg(windows)]
mod protected_storage {
    use std::ffi::c_void;
    use std::ptr;
    use std::slice;

    #[repr(C)]
    struct DataBlob {
        size: u32,
        data: *mut u8,
    }

    #[link(name = "Crypt32")]
    extern "system" {
        fn CryptProtectData(
            input: *const DataBlob,
            description: *const u16,
            entropy: *const DataBlob,
            reserved: *mut c_void,
            prompt: *const c_void,
            flags: u32,
            output: *mut DataBlob,
        ) -> i32;
        fn CryptUnprotectData(
            input: *const DataBlob,
            description: *mut *mut u16,
            entropy: *const DataBlob,
            reserved: *mut c_void,
            prompt: *const c_void,
            flags: u32,
            output: *mut DataBlob,
        ) -> i32;
    }

    #[link(name = "Kernel32")]
    extern "system" {
        fn LocalFree(memory: *mut c_void) -> *mut c_void;
    }

    fn transform(input: &[u8], protect: bool) -> Result<Vec<u8>, String> {
        let input_blob = DataBlob {
            size: u32::try_from(input.len()).map_err(|_| "Credential data is too large.")?,
            data: input.as_ptr() as *mut u8,
        };
        let mut output_blob = DataBlob {
            size: 0,
            data: ptr::null_mut(),
        };
        let success = unsafe {
            if protect {
                CryptProtectData(
                    &input_blob,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    0x1,
                    &mut output_blob,
                )
            } else {
                CryptUnprotectData(
                    &input_blob,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    0x1,
                    &mut output_blob,
                )
            }
        };
        if success == 0 || output_blob.data.is_null() {
            return Err("Windows credential protection failed.".to_string());
        }
        let output = unsafe {
            slice::from_raw_parts(output_blob.data, output_blob.size as usize).to_vec()
        };
        unsafe {
            LocalFree(output_blob.data as *mut c_void);
        }
        Ok(output)
    }

    pub fn encrypt(input: &[u8]) -> Result<Vec<u8>, String> {
        transform(input, true)
    }

    pub fn decrypt(input: &[u8]) -> Result<Vec<u8>, String> {
        transform(input, false)
    }
}

#[cfg(not(windows))]
mod protected_storage {
    pub fn encrypt(_: &[u8]) -> Result<Vec<u8>, String> {
        Err("Secure credential storage is supported on Windows builds.".to_string())
    }

    pub fn decrypt(_: &[u8]) -> Result<Vec<u8>, String> {
        Err("Secure credential storage is supported on Windows builds.".to_string())
    }
}

fn credential_path(app: &AppHandle) -> Result<std::path::PathBuf, String> {
    let data_dir = app
        .path()
        .app_local_data_dir()
        .map_err(|error| error.to_string())?;
    std::fs::create_dir_all(&data_dir).map_err(|error| error.to_string())?;
    Ok(data_dir.join("auth.bin"))
}

#[tauri::command]
fn store_auth_tokens(
    app: AppHandle,
    access_token: String,
    refresh_token: Option<String>,
) -> Result<(), String> {
    let payload = serde_json::to_vec(&AuthTokens {
        access_token,
        refresh_token,
    })
    .map_err(|error| error.to_string())?;
    let encrypted = protected_storage::encrypt(&payload)?;
    std::fs::write(credential_path(&app)?, encrypted).map_err(|error| error.to_string())
}

#[tauri::command]
fn load_auth_tokens(app: AppHandle) -> Result<Option<AuthTokens>, String> {
    let path = credential_path(&app)?;
    let encrypted = match std::fs::read(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    let plaintext = protected_storage::decrypt(&encrypted)?;
    serde_json::from_slice(&plaintext)
        .map(Some)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn clear_auth_tokens(app: AppHandle) -> Result<(), String> {
    match std::fs::remove_file(credential_path(&app)?) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.to_string()),
    }
}

fn validate_backend_url(base_url: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(base_url.trim()).map_err(|_| "Enter a valid backend URL.")?;
    let local_http = url.scheme() == "http"
        && matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "::1"));
    if (url.scheme() != "https" && !local_http)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("Use an HTTPS backend URL, or HTTP on this computer only.".to_string());
    }
    Ok(url)
}

#[tauri::command]
async fn check_system_status(base_url: String) -> Result<serde_json::Value, String> {
    let backend_url = validate_backend_url(&base_url)?;
    let mut health_url = backend_url;
    health_url.set_path("/health");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|error| error.to_string())?;
    let backend_ok = client
        .get(health_url)
        .send()
        .await
        .map(|response| response.status().is_success())
        .unwrap_or(false);
    let ollama_ok = client
        .get("http://127.0.0.1:11434/api/tags")
        .send()
        .await
        .map(|response| response.status().is_success())
        .unwrap_or(false);
    Ok(serde_json::json!({
        "backend_online": backend_ok,
        "ollama_online": ollama_ok,
        "status": if backend_ok { "ready" } else { "offline" }
    }))
}

pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            check_system_status,
            store_auth_tokens,
            load_auth_tokens,
            clear_auth_tokens
        ])
        .run(tauri::generate_context!())
        .expect("error while running TYLER desktop application");
}

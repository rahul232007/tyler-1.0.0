import { invoke } from "@tauri-apps/api/core";

export type AuthTokens = {
  access_token: string;
  refresh_token: string | null;
};

const desktop = () =>
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

const defaultBackendUrl = () => {
  const configured = (import.meta.env.VITE_API_BASE_URL ?? "").trim();
  return configured;
};

export function getBackendUrl(): string {
  if (typeof localStorage === "undefined") return defaultBackendUrl();
  return (
    localStorage.getItem("tyler_backend_url") ?? defaultBackendUrl()
  ).replace(/\/+$/, "");
}

export function setBackendUrl(url: string): void {
  const normalized = url.trim().replace(/\/+$/, "");
  if (normalized) localStorage.setItem("tyler_backend_url", normalized);
  else localStorage.removeItem("tyler_backend_url");
}

function apiUrl(path: string): string {
  return `${getBackendUrl()}/api/v1${path.startsWith("/") ? path : `/${path}`}`;
}

async function readTokens(): Promise<AuthTokens | null> {
  if (desktop()) {
    const existing = await invoke<AuthTokens | null>("load_auth_tokens");
    if (existing) return existing;
    const legacyToken = localStorage.getItem("jarvis_token");
    if (legacyToken) {
      const migrated = { access_token: legacyToken, refresh_token: null };
      await invoke("store_auth_tokens", {
        accessToken: migrated.access_token,
        refreshToken: null,
      });
      localStorage.removeItem("jarvis_token");
      return migrated;
    }
    return null;
  }
  const raw = sessionStorage.getItem("tyler_auth_tokens");
  return raw ? (JSON.parse(raw) as AuthTokens) : null;
}

export async function saveTokens(
  accessToken: string,
  refreshToken: string | null,
): Promise<void> {
  if (desktop()) {
    await invoke("store_auth_tokens", { accessToken, refreshToken });
    return;
  }
  sessionStorage.setItem(
    "tyler_auth_tokens",
    JSON.stringify({ access_token: accessToken, refresh_token: refreshToken }),
  );
}

export async function clearTokens(): Promise<void> {
  if (desktop()) {
    await invoke("clear_auth_tokens");
    localStorage.removeItem("jarvis_token");
    return;
  }
  sessionStorage.removeItem("tyler_auth_tokens");
}

function withAuthorization(
  init: RequestInit,
  accessToken: string | null,
): RequestInit {
  const headers = new Headers(init.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  return { ...init, headers };
}

export async function apiFetch(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const tokens = await readTokens();
  const response = await fetch(
    apiUrl(path),
    withAuthorization(init, tokens?.access_token ?? null),
  );
  if (response.status !== 401 || !tokens?.refresh_token || path === "/auth/refresh") {
    return response;
  }

  const refreshResponse = await fetch(apiUrl("/auth/refresh"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: tokens.refresh_token }),
  });
  if (!refreshResponse.ok) {
    await clearTokens();
    return response;
  }
  const refreshed = (await refreshResponse.json()) as AuthTokens;
  await saveTokens(refreshed.access_token, refreshed.refresh_token);
  return fetch(
    apiUrl(path),
    withAuthorization(init, refreshed.access_token),
  );
}

export async function apiJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const response = await apiFetch(path, init);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof payload.detail === "string" ? payload.detail : response.statusText,
    );
  }
  return payload as T;
}

import { useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import {
  apiFetch,
  apiJson,
  clearTokens,
  getBackendUrl,
  saveTokens,
  setBackendUrl as persistBackendUrl,
} from "./api";
import "./TylerApp.css";

type Page =
  | "dashboard"
  | "chat"
  | "history"
  | "memories"
  | "voice"
  | "providers"
  | "devices"
  | "backend"
  | "settings";

type User = {
  id: string;
  email: string;
  display_name: string | null;
  preferences: Record<string, unknown>;
};

type Conversation = {
  id: string;
  title: string | null;
  updated_at: string;
  model_provider: string | null;
};

type ChatMessage = {
  local_id: string;
  role: "user" | "assistant";
  content: string;
  provider?: string | null;
  tools_used?: string[];
};

type Memory = {
  id: string;
  category: string;
  memory_key: string;
  value: Record<string, unknown>;
  is_sensitive: boolean;
};

type TylerDevice = {
  id: string;
  name: string;
  device_type: string;
  firmware_version: string | null;
  status: string;
  last_seen_at: string | null;
};

type Pairing = {
  pairing_id: string;
  code: string;
  expires_at: string;
};

type PairingStatus = {
  pairing_id: string;
  status: "waiting" | "claimed" | "approved" | "complete" | "expired";
  device: TylerDevice | null;
};

type AudioFormat = "mp3" | "wav";

const navigation: { id: Page; label: string; icon: string }[] = [
  { id: "dashboard", label: "Overview", icon: "◈" },
  { id: "chat", label: "AI chat", icon: "◌" },
  { id: "history", label: "Conversations", icon: "▤" },
  { id: "memories", label: "Memories", icon: "✳" },
  { id: "voice", label: "Voice", icon: "⌁" },
  { id: "providers", label: "AI providers", icon: "◇" },
  { id: "devices", label: "Devices", icon: "▣" },
];

async function parseError(response: Response): Promise<string> {
  const body = await response.json().catch(() => ({}));
  return typeof body.detail === "string" ? body.detail : response.statusText;
}

async function readSse(
  response: Response,
  onEvent: (event: Record<string, unknown>) => void,
): Promise<void> {
  if (!response.body) throw new Error("The response stream is unavailable.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const consume = (block: string) => {
    const data = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return;
    try {
      onEvent(JSON.parse(data) as Record<string, unknown>);
    } catch {
      return;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    blocks.forEach(consume);
  }
  buffer += decoder.decode();
  if (buffer.trim()) consume(buffer);
}

function MessageBody({ content }: { content: string }) {
  const segments: { code: boolean; value: string; language?: string }[] = [];
  const pattern = /```([^\n`]*)\n?([\s\S]*?)```/g;
  let offset = 0;
  for (const match of content.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > offset) segments.push({ code: false, value: content.slice(offset, index) });
    segments.push({ code: true, language: match[1].trim(), value: match[2] });
    offset = index + match[0].length;
  }
  if (offset < content.length || segments.length === 0) {
    segments.push({ code: false, value: content.slice(offset) });
  }

  return (
    <div className="message-body">
      {segments.map((segment, index) =>
        segment.code ? (
          <pre className="code-block" key={index}>
            {segment.language && <span className="code-language">{segment.language}</span>}
            <code>{segment.value}</code>
          </pre>
        ) : (
          <p className="message-text" key={index}>
            {segment.value.split("\n").map((line, lineIndex) => (
              <span key={lineIndex}>
                {line}
                {lineIndex < segment.value.split("\n").length - 1 && <br />}
              </span>
            ))}
          </p>
        ),
      )}
    </div>
  );
}

function TylerApp() {
  const [authenticated, setAuthenticated] = useState(false);
  const [checkingSession, setCheckingSession] = useState(true);
  const [authMode, setAuthMode] = useState<"welcome" | "login" | "register">("welcome");
  const [page, setPage] = useState<Page>("dashboard");
  const [user, setUser] = useState<User | null>(null);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [notice, setNotice] = useState("");
  const [pageError, setPageError] = useState("");

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [providerUsed, setProviderUsed] = useState("");
  const chatAbortRef = useRef<AbortController | null>(null);

  const [memories, setMemories] = useState<Memory[]>([]);
  const [memoryKey, setMemoryKey] = useState("");
  const [memoryValue, setMemoryValue] = useState("");
  const [memoryCategory, setMemoryCategory] = useState("preference");
  const [memorySensitive, setMemorySensitive] = useState(false);
  const [memoryQuery, setMemoryQuery] = useState("");

  const [devices, setDevices] = useState<TylerDevice[]>([]);
  const [pairing, setPairing] = useState<Pairing | null>(null);
  const [pairingStatus, setPairingStatus] = useState<PairingStatus | null>(null);

  const [providerStatus, setProviderStatus] = useState<Record<string, unknown>>({});
  const [backendDraft, setBackendDraft] = useState(getBackendUrl());
  const [backendHealth, setBackendHealth] = useState<"unknown" | "online" | "offline">("unknown");
  const [settingsName, setSettingsName] = useState("");

  const [recording, setRecording] = useState(false);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState("");
  const [voiceTranscription, setVoiceTranscription] = useState("");
  const [voiceResponse, setVoiceResponse] = useState("");
  const [lastVoiceBlob, setLastVoiceBlob] = useState<Blob | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const voiceAbortRef = useRef<AbortController | null>(null);
  const audioQueueRef = useRef<{ base64: string; format: AudioFormat }[]>([]);
  const playingRef = useRef(false);
  const currentAudioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    let active = true;
    apiJson<User>("/auth/me")
      .then((profile) => {
        if (!active) return;
        setUser(profile);
        setSettingsName(profile.display_name ?? "");
        setAuthenticated(true);
      })
      .catch(() => {
        if (active) setAuthenticated(false);
      })
      .finally(() => {
        if (active) setCheckingSession(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!authenticated) return;
    if (page === "history" || page === "chat" || page === "dashboard") {
      void apiJson<Conversation[]>("/conversations/")
        .then(setConversations)
        .catch((error: Error) => setPageError(error.message));
    }
    if (page === "memories") {
      void apiJson<Memory[]>("/memories/?include_sensitive=false")
        .then(setMemories)
        .catch((error: Error) => setPageError(error.message));
    }
    if (page === "devices") {
      void apiJson<TylerDevice[]>("/devices/")
        .then(setDevices)
        .catch((error: Error) => setPageError(error.message));
    }
    if (page === "providers") {
      void apiJson<Record<string, unknown>>("/chat/status")
        .then(setProviderStatus)
        .catch((error: Error) => setPageError(error.message));
      void apiJson<User>("/auth/me")
        .then((profile) => setUser(profile))
        .catch(() => undefined);
    }
    if (page === "settings") {
      void apiJson<User>("/auth/me")
        .then((profile) => {
          setUser(profile);
          setSettingsName(profile.display_name ?? "");
        })
        .catch((error: Error) => setPageError(error.message));
    }
  }, [authenticated, page]);

  useEffect(() => {
    if (!pairing || pairingStatus?.status === "complete" || pairingStatus?.status === "expired") return;
    let active = true;
    const refreshStatus = async () => {
      try {
        const result = await apiJson<PairingStatus>(`/devices/pairing/${pairing.pairing_id}/status`);
        if (active) setPairingStatus(result);
      } catch {
        return;
      }
    };
    void refreshStatus();
    const timer = window.setInterval(refreshStatus, 3000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [pairing, pairingStatus?.status]);

  const refreshConversations = async () => {
    const rows = await apiJson<Conversation[]>("/conversations/");
    setConversations(rows);
  };

  const openConversation = async (conversationId: string) => {
    const detail = await apiJson<{
      id: string;
      messages: { id: string; role: "user" | "assistant"; content: string; model_provider: string | null }[];
    }>(`/conversations/${conversationId}`);
    setSelectedConversationId(detail.id);
    setChatMessages(
      detail.messages.map((message) => ({
        local_id: message.id,
        role: message.role,
        content: message.content,
        provider: message.model_provider,
      })),
    );
    setPage("chat");
  };

  const authenticate = async (event: FormEvent) => {
    event.preventDefault();
    setNotice("");
    try {
      if (authMode === "register") {
        await apiJson("/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password, display_name: displayName || null }),
        });
        setAuthMode("login");
        setNotice("Your account is ready. Sign in to continue.");
        return;
      }
      const tokens = await apiJson<{
        access_token: string;
        refresh_token: string | null;
      }>("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      await saveTokens(tokens.access_token, tokens.refresh_token);
      const profile = await apiJson<User>("/auth/me");
      setUser(profile);
      setSettingsName(profile.display_name ?? "");
      setAuthenticated(true);
      setPage("dashboard");
      setNotice("");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Could not complete sign in.");
    }
  };

  const logout = async () => {
    try {
      await apiFetch("/auth/logout", { method: "POST" });
    } catch {
      setPageError("The server could not be reached. Local credentials were cleared.");
    }
    await clearTokens();
    setAuthenticated(false);
    setUser(null);
    setChatMessages([]);
    setSelectedConversationId(null);
    setAuthMode("welcome");
  };

  const sendMessage = async (override?: string) => {
    const message = (override ?? chatInput).trim();
    if (!message || chatBusy) return;
    setChatInput("");
    setPageError("");
    setChatBusy(true);
    setProviderUsed("");
    const assistantId = crypto.randomUUID();
    setChatMessages((current) => [
      ...current,
      { local_id: crypto.randomUUID(), role: "user", content: message },
      { local_id: assistantId, role: "assistant", content: "" },
    ]);
    const controller = new AbortController();
    chatAbortRef.current = controller;

    try {
      const response = await apiFetch("/chat/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          message,
          stream: true,
          sse: true,
          use_tools: true,
          ...(selectedConversationId ? { conversation_id: selectedConversationId } : {}),
          idempotency_key: crypto.randomUUID(),
        }),
      });
      if (!response.ok) throw new Error(await parseError(response));
      const headerConversationId = response.headers.get("x-conversation-id");
      if (headerConversationId) setSelectedConversationId(headerConversationId);
      await readSse(response, (event) => {
        if (event.type === "meta" && typeof event.conversation_id === "string") {
          setSelectedConversationId(event.conversation_id);
        }
        if (event.type === "provider" && typeof event.provider === "string") {
          setProviderUsed(event.provider);
        }
        if (event.type === "token" && typeof event.token === "string") {
          setChatMessages((current) =>
            current.map((item) =>
              item.local_id === assistantId
                ? { ...item, content: item.content + event.token }
                : item,
            ),
          );
        }
        if (event.type === "done" && Array.isArray(event.tools_used)) {
          setChatMessages((current) =>
            current.map((item) =>
              item.local_id === assistantId
                ? { ...item, tools_used: event.tools_used as string[] }
                : item,
            ),
          );
        }
        if (event.type === "error" && typeof event.detail === "string") {
          setPageError(event.detail);
        }
      });
      await refreshConversations();
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setPageError(error instanceof Error ? error.message : "Chat request failed.");
      }
    } finally {
      setChatBusy(false);
      chatAbortRef.current = null;
    }
  };

  const createMemory = async (event: FormEvent) => {
    event.preventDefault();
    try {
      const value = JSON.parse(memoryValue) as Record<string, unknown>;
      await apiJson("/memories/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category: memoryCategory,
          memory_key: memoryKey,
          value,
          is_sensitive: memorySensitive,
          source: "desktop",
        }),
      });
      setMemoryKey("");
      setMemoryValue("");
      setMemories(await apiJson<Memory[]>("/memories/?include_sensitive=false"));
      setNotice("Memory saved.");
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Memory could not be saved.");
    }
  };

  const deleteMemory = async (memoryId: string) => {
    try {
      await apiFetch(`/memories/${memoryId}`, { method: "DELETE" });
      setMemories((current) => current.filter((item) => item.id !== memoryId));
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Memory could not be deleted.");
    }
  };

  const editMemory = async (memory: Memory) => {
    const memoryKey = window.prompt("Memory key", memory.memory_key)?.trim();
    if (!memoryKey) return;
    const currentValue = memory.is_sensitive ? "" : JSON.stringify(memory.value, null, 2);
    const rawValue = window.prompt(
      memory.is_sensitive ? "Enter the replacement value as JSON" : "Memory value as JSON",
      currentValue,
    );
    if (!rawValue) return;
    try {
      const value = JSON.parse(rawValue) as Record<string, unknown>;
      await apiJson(`/memories/${memory.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ memory_key: memoryKey, value }),
      });
      setMemories(await apiJson<Memory[]>("/memories/?include_sensitive=false"));
      setNotice("Memory updated.");
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Memory could not be updated.");
    }
  };

  const startPairing = async () => {
    try {
      const nextPairing = await apiJson<Pairing>("/devices/pairing", { method: "POST" });
      setPairing(nextPairing);
      setPairingStatus({ pairing_id: nextPairing.pairing_id, status: "waiting", device: null });
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Could not start pairing.");
    }
  };

  const approvePairing = async () => {
    if (!pairing) return;
    try {
      const approved = await apiJson<TylerDevice>(`/devices/pairing/${pairing.pairing_id}/approve`, {
        method: "POST",
      });
      setPairingStatus({ pairing_id: pairing.pairing_id, status: "approved", device: approved });
      setDevices(await apiJson<TylerDevice[]>("/devices/"));
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Device approval failed.");
    }
  };

  const renameDevice = async (device: TylerDevice) => {
    const name = window.prompt("Device name", device.name)?.trim();
    if (!name) return;
    try {
      await apiJson(`/devices/${device.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      setDevices(await apiJson<TylerDevice[]>("/devices/"));
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Device name could not be changed.");
    }
  };

  const revokeDevice = async (deviceId: string) => {
    try {
      await apiFetch(`/devices/${deviceId}`, { method: "DELETE" });
      setDevices(await apiJson<TylerDevice[]>("/devices/"));
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Device could not be revoked.");
    }
  };

  const updatePreference = async (key: string, value: unknown) => {
    try {
      const profile = await apiJson<User>("/auth/me", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preferences: { [key]: value } }),
      });
      setUser(profile);
      setNotice("Preference saved.");
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Preference could not be saved.");
    }
  };

  const saveProfile = async (event: FormEvent) => {
    event.preventDefault();
    try {
      const profile = await apiJson<User>("/auth/me", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ display_name: settingsName || null }),
      });
      setUser(profile);
      setNotice("Profile updated.");
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Profile could not be updated.");
    }
  };

  const testBackend = async () => {
    setBackendHealth("unknown");
    try {
      const normalized = backendDraft.trim().replace(/\/+$/, "");
      if (!normalized) throw new Error("Enter the TYLER server URL first.");
      const parsed = new URL(normalized);
      const localHttp = parsed.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(parsed.hostname);
      if ((parsed.protocol !== "https:" && !localHttp) || parsed.username || parsed.password || parsed.search || parsed.hash) {
        throw new Error("Use an HTTPS URL. HTTP is allowed only for this computer.");
      }
      const response = await fetch(`${normalized}/health`);
      if (!response.ok) throw new Error("Backend health check failed.");
      const changedServer = normalized !== getBackendUrl();
      if (changedServer) {
        await clearTokens();
        setAuthenticated(false);
        setUser(null);
      }
      persistBackendUrl(normalized);
      setBackendDraft(normalized);
      setBackendHealth("online");
      setNotice("TYLER server connected.");
      setPageError("");
    } catch (error) {
      setBackendHealth("offline");
      setPageError(error instanceof Error ? error.message : "Backend is unavailable.");
    }
  };

  const playNextAudio = () => {
    if (audioQueueRef.current.length === 0) {
      playingRef.current = false;
      currentAudioRef.current = null;
      return;
    }
    playingRef.current = true;
    const item = audioQueueRef.current.shift();
    if (!item) return;
    const mime = item.format === "wav" ? "audio/wav" : "audio/mpeg";
    const audio = new Audio(`data:${mime};base64,${item.base64}`);
    currentAudioRef.current = audio;
    audio.onended = playNextAudio;
    audio.onerror = playNextAudio;
    void audio.play().catch(() => playNextAudio());
  };

  const stopAudio = () => {
    audioQueueRef.current = [];
    currentAudioRef.current?.pause();
    currentAudioRef.current = null;
    playingRef.current = false;
  };

  const sendVoice = async (blob: Blob) => {
    setVoiceBusy(true);
    setVoiceStatus("Sending audio to TYLER…");
    setVoiceTranscription("");
    setVoiceResponse("");
    stopAudio();
    const form = new FormData();
    const mime = blob.type.split(";")[0] || "application/octet-stream";
    const extension = mime.includes("webm") ? "webm" : mime.includes("ogg") ? "ogg" : "audio";
    form.append("audio_file", blob, `voice_input.${extension}`);
    form.append("language", "auto");
    form.append("idempotency_key", crypto.randomUUID());
    const controller = new AbortController();
    voiceAbortRef.current = controller;
    try {
      const response = await apiFetch("/voice/stream", {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await parseError(response));
      setVoiceStatus("Listening and generating a response…");
      await readSse(response, (event) => {
        if (event.type === "transcription" && typeof event.text === "string") {
          setVoiceTranscription(event.text);
        } else if (event.type === "token" && typeof event.token === "string") {
          setVoiceResponse((current) => current + event.token);
        } else if (event.type === "audio" && typeof event.audio_b64 === "string") {
          audioQueueRef.current.push({
            base64: event.audio_b64,
            format: event.audio_format === "wav" ? "wav" : "mp3",
          });
          if (!playingRef.current) playNextAudio();
        } else if (event.type === "done") {
          setVoiceStatus("Response complete.");
        } else if (event.type === "error" && typeof event.detail === "string") {
          setVoiceStatus(event.detail);
        }
      });
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setVoiceStatus(error instanceof Error ? error.message : "Voice request failed.");
      }
    } finally {
      setVoiceBusy(false);
      voiceAbortRef.current = null;
    }
  };

  const beginRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const candidateTypes = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"];
      const mimeType = candidateTypes.find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      const chunks: Blob[] = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(chunks, { type: recorder.mimeType || "application/octet-stream" });
        setLastVoiceBlob(blob);
        stream.getTracks().forEach((track) => track.stop());
        void sendVoice(blob);
      };
      recorderRef.current = recorder;
      recorder.start();
      setRecording(true);
      setVoiceStatus("Microphone is on. Speak, then stop recording.");
    } catch (error) {
      setVoiceStatus(error instanceof Error ? error.message : "Microphone permission is unavailable.");
    }
  };

  const stopVoice = () => {
    if (recording && recorderRef.current?.state === "recording") {
      recorderRef.current.stop();
      setRecording(false);
    }
    voiceAbortRef.current?.abort();
    stopAudio();
    setVoiceBusy(false);
    setVoiceStatus("Voice response stopped.");
  };

  if (checkingSession) {
    return <div className="boot-screen"><span className="brand-mark">T</span><p>Starting TYLER…</p></div>;
  }

  if (!authenticated) {
    return (
      <div className="auth-shell">
        <div className="auth-glow" />
        <header className="auth-brand"><span className="brand-mark">T</span><span>TYLER</span></header>
        <section className="auth-card">
          <p className="eyebrow">YOUR PRIVATE AI COMPANION</p>
          <h1>{authMode === "welcome" ? "One assistant. Every device." : authMode === "register" ? "Create your account" : "Welcome back"}</h1>
          <p className="muted">Continue conversations across your desktop, phone, and watch.</p>
          {authMode === "welcome" ? (
            <div className="auth-actions">
              <label className="server-field">TYLER server<input value={backendDraft} onChange={(event) => { setBackendDraft(event.target.value); setBackendHealth("unknown"); }} placeholder="https://your-tyler-server.example" autoComplete="url" /></label>
              <button className="quiet-button full-width" onClick={() => void testBackend()}>Test server connection</button>
              <span className={`health-label ${backendHealth}`}>{backendHealth === "online" ? "Server connected" : backendHealth === "offline" ? "Could not connect" : "Connect to your server to continue"}</span>
              <button className="primary-button full-width" onClick={() => setAuthMode("login")}>Sign in</button>
              <button className="quiet-button full-width" onClick={() => setAuthMode("register")}>Create an account</button>
            </div>
          ) : (
            <form className="stack-form" onSubmit={authenticate}>
              {authMode === "register" && <label>Your name<input value={displayName} onChange={(event) => setDisplayName(event.target.value)} autoComplete="name" /></label>}
              <label>Email<input type="email" value={email} onChange={(event) => setEmail(event.target.value)} required autoComplete="email" /></label>
              <label>Password<input type="password" value={password} onChange={(event) => setPassword(event.target.value)} required minLength={8} autoComplete={authMode === "login" ? "current-password" : "new-password"} /></label>
              <button className="primary-button full-width" type="submit">{authMode === "register" ? "Create account" : "Sign in"}</button>
              <button className="text-button" type="button" onClick={() => { setAuthMode("welcome"); setNotice(""); }}>Back</button>
            </form>
          )}
          {(notice || pageError) && <p className="inline-notice">{notice || pageError}</p>}
        </section>
        <p className="auth-footnote">Your conversations and memories stay tied to your account.</p>
      </div>
    );
  }

  const activeLabel = navigation.find((item) => item.id === page)?.label ?? "Settings";

  return (
    <div className="desktop-layout">
      <aside className="sidebar">
        <button className="brand-lockup" onClick={() => setPage("dashboard")}>
          <span className="brand-mark">T</span><span>TYLER<small>PERSONAL AI</small></span>
        </button>
        <button className="new-chat-button" onClick={() => { setSelectedConversationId(null); setChatMessages([]); setPage("chat"); }}>＋ <span>New conversation</span></button>
        <div className="nav-section-label">WORKSPACE</div>
        <nav className="side-nav">
          {navigation.map((item) => (
            <button className={page === item.id ? "nav-item selected" : "nav-item"} key={item.id} onClick={() => { setPageError(""); setPage(item.id); }}>
              <span className="nav-icon">{item.icon}</span>{item.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-spacer" />
        <button className={page === "backend" ? "nav-item selected" : "nav-item"} onClick={() => setPage("backend")}><span className="nav-icon">⌘</span>Backend connection</button>
        <button className={page === "settings" ? "nav-item selected" : "nav-item"} onClick={() => setPage("settings")}><span className="nav-icon">⚙</span>Settings</button>
        <div className="sidebar-account">
          <span className="avatar">{(user?.display_name || user?.email || "T").slice(0, 1).toUpperCase()}</span>
          <span className="account-name">{user?.display_name || user?.email || "TYLER user"}<small>Personal workspace</small></span>
          <button className="icon-button" aria-label="Sign out" title="Sign out" onClick={() => void logout()}>↗</button>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div><p className="eyebrow">TYLER WORKSPACE</p><h1>{activeLabel}</h1></div>
          <div className="topbar-right"><span className={`status-dot ${backendHealth === "offline" ? "offline" : ""}`} /> <span>{backendHealth === "offline" ? "Backend offline" : "Private workspace"}</span><button className="icon-button" aria-label="Open settings" onClick={() => setPage("settings")}>⚙</button></div>
        </header>
        {pageError && <div className="alert error-alert"><span>{pageError}</span><button className="icon-button" onClick={() => setPageError("")}>×</button></div>}
        {notice && <div className="alert success-alert"><span>{notice}</span><button className="icon-button" onClick={() => setNotice("")}>×</button></div>}

        {page === "dashboard" && (
          <section className="page-content dashboard-page">
            <div className="welcome-banner"><div><p className="eyebrow">GOOD TO SEE YOU</p><h2>{user?.display_name ? `Ready when you are, ${user.display_name}.` : "Your assistant is ready."}</h2><p className="muted">Your conversations and memories are available across connected devices.</p><button className="primary-button" onClick={() => { setPage("chat"); setSelectedConversationId(null); setChatMessages([]); }}>Start a conversation <span>→</span></button></div><div className="orb-wrap"><div className="orb"><span>T</span></div></div></div>
            <div className="section-heading"><div><p className="eyebrow">YOUR SPACE</p><h2>At a glance</h2></div></div>
            <div className="stats-grid">
              <button className="stat-card" onClick={() => setPage("history")}><span className="stat-icon">▤</span><strong>{conversations.length}</strong><span>Conversations</span></button>
              <button className="stat-card" onClick={() => setPage("devices")}><span className="stat-icon">▣</span><strong>{devices.filter((item) => item.status === "active").length}</strong><span>Connected devices</span></button>
              <button className="stat-card" onClick={() => setPage("providers")}><span className="stat-icon">◇</span><strong>{String(providerStatus.active_provider ?? user?.preferences.provider_preference ?? "Auto")}</strong><span>AI provider</span></button>
            </div>
            <div className="section-heading recent-heading"><div><p className="eyebrow">PICK UP WHERE YOU LEFT OFF</p><h2>Recent conversations</h2></div><button className="text-button" onClick={() => setPage("history")}>View all →</button></div>
            <div className="conversation-list">
              {conversations.slice(0, 5).map((conversation) => <button className="conversation-row" key={conversation.id} onClick={() => void openConversation(conversation.id)}><span className="conversation-icon">◌</span><span className="conversation-title">{conversation.title || "New conversation"}<small>{new Date(conversation.updated_at).toLocaleString()}</small></span><span className="row-arrow">→</span></button>)}
              {conversations.length === 0 && <p className="empty-state">Your recent chats will appear here.</p>}
            </div>
          </section>
        )}

        {page === "chat" && (
          <section className="chat-workspace">
            <div className="chat-toolbar"><div><span className="live-indicator" />{selectedConversationId ? "Conversation" : "New conversation"}{providerUsed && <span className="provider-chip">{providerUsed}</span>}</div><div className="toolbar-actions"><button className="quiet-button" onClick={() => { setSelectedConversationId(null); setChatMessages([]); setProviderUsed(""); }}>Clear</button>{chatBusy && <button className="danger-button" onClick={() => chatAbortRef.current?.abort()}>Stop</button>}</div></div>
            <div className="chat-scroll" id="chat-scroll">
              {chatMessages.length === 0 ? <div className="chat-empty"><div className="empty-orb">✳</div><p className="eyebrow">TYLER IS HERE</p><h2>What would you like to work on?</h2><p className="muted">Ask a question, explore an idea, or pick up a previous conversation.</p><div className="suggestion-grid"><button onClick={() => setChatInput("Help me plan my week")}>Plan my week <span>↗</span></button><button onClick={() => setChatInput("Explain a topic I'm learning")}>Learn something <span>↗</span></button><button onClick={() => setChatInput("Help me think through an idea")}>Explore an idea <span>↗</span></button></div></div> : chatMessages.map((message, index) => <article className={`message-row ${message.role}`} key={message.local_id}><span className={message.role === "assistant" ? "message-avatar assistant-avatar" : "message-avatar user-avatar"}>{message.role === "assistant" ? "T" : (user?.display_name || "Y").slice(0, 1).toUpperCase()}</span><div className="message-content"><div className="message-heading">{message.role === "assistant" ? "TYLER" : "YOU"}{message.provider && <span>{message.provider}</span>}</div><MessageBody content={message.content || (chatBusy && message.role === "assistant" ? "Thinking…" : "")} />{message.tools_used?.length ? <div className="tool-indicator">Used {message.tools_used.join(", ")}</div> : null}{message.role === "assistant" && message.content && !chatBusy && <div className="message-actions"><button className="text-button" onClick={() => void navigator.clipboard.writeText(message.content).then(() => setNotice("Response copied."))}>Copy</button>{index > 0 && chatMessages[index - 1].role === "user" && <button className="text-button" onClick={() => void sendMessage(chatMessages[index - 1].content)}>Regenerate</button>}</div>}</div></article>)}
            </div>
            <form className="composer" onSubmit={(event) => { event.preventDefault(); void sendMessage(); }}><textarea value={chatInput} onChange={(event) => setChatInput(event.target.value)} onKeyDown={(event: KeyboardEvent<HTMLTextAreaElement>) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(); } }} placeholder="Message TYLER…" rows={2} disabled={chatBusy} /><div className="composer-footer"><span>Enter to send · Shift + Enter for a new line</span><div><button type="button" className="icon-button voice-shortcut" title="Open voice assistant" onClick={() => setPage("voice")}>⌁</button><button type="submit" className="send-button" disabled={!chatInput.trim() || chatBusy}>↑</button></div></div></form>
          </section>
        )}

        {page === "history" && (
          <section className="page-content split-page"><div className="content-heading"><div><p className="eyebrow">SAVED TO YOUR ACCOUNT</p><h2>Conversation history</h2></div><button className="primary-button" onClick={() => { setSelectedConversationId(null); setChatMessages([]); setPage("chat"); }}>＋ New chat</button></div><ConversationHistory conversations={conversations} onOpen={(id) => void openConversation(id)} onRefresh={() => void refreshConversations()} onError={setPageError} /></section>
        )}

        {page === "memories" && (
          <section className="page-content"><div className="content-heading"><div><p className="eyebrow">PERSONAL CONTEXT</p><h2>Memory manager</h2><p className="muted">Review and manage the details TYLER can use to personalize replies.</p></div></div><div className="memory-layout"><div className="panel-card memory-form"><div className="panel-title"><h3>Add a memory</h3><span>PRIVATE</span></div><form className="stack-form" onSubmit={(event) => void createMemory(event)}><label>Category<select value={memoryCategory} onChange={(event) => setMemoryCategory(event.target.value)}><option value="preference">Preference</option><option value="learning">Learning</option><option value="goal">Goal</option><option value="project">Project</option><option value="context">Context</option><option value="other">Other</option></select></label><label>Memory key<input value={memoryKey} onChange={(event) => setMemoryKey(event.target.value)} placeholder="preferred_language" required /></label><label>Value as JSON<textarea value={memoryValue} onChange={(event) => setMemoryValue(event.target.value)} placeholder={'{"value":"English"}'} rows={4} required /></label><label className="check-row"><input type="checkbox" checked={memorySensitive} onChange={(event) => setMemorySensitive(event.target.checked)} />Treat this memory as sensitive</label><button className="primary-button" type="submit">Save memory</button></form></div><div className="memory-results"><input className="memory-search" value={memoryQuery} onChange={(event) => setMemoryQuery(event.target.value)} placeholder="Search memories by key, category, or value" aria-label="Search memories" /><div className="memory-list">{memories.filter((memory) => `${memory.memory_key} ${memory.category} ${memory.is_sensitive ? "sensitive" : JSON.stringify(memory.value)}`.toLowerCase().includes(memoryQuery.toLowerCase())).map((memory) => <article className="memory-card" key={memory.id}><div className="memory-card-top"><span className="category-tag">{memory.category}</span><div><button className="text-button" onClick={() => void editMemory(memory)}>Edit</button><button className="icon-button" title="Delete memory" onClick={() => void deleteMemory(memory.id)}>×</button></div></div><strong>{memory.memory_key}</strong><p>{memory.is_sensitive ? "Sensitive value hidden" : JSON.stringify(memory.value)}</p></article>)}{memories.length === 0 && <div className="empty-state">No memories yet. You can add one here or let TYLER learn from your conversations.</div>}</div></div></div></section>
        )}

        {page === "voice" && (
          <section className="page-content voice-page"><div className="content-heading"><div><p className="eyebrow">SPEAK NATURALLY</p><h2>Voice assistant</h2><p className="muted">Audio is transcribed locally by your configured backend.</p></div></div><div className="voice-panel"><div className={`voice-core ${recording ? "listening" : voiceBusy ? "processing" : ""}`}><span>⌁</span></div><p className="voice-status">{voiceStatus || "Ready when you are."}</p><div className="voice-controls">{recording ? <button className="danger-button" onClick={() => { recorderRef.current?.stop(); setRecording(false); }}>Stop and send</button> : <button className="primary-button" onClick={() => void beginRecording()} disabled={voiceBusy}>Start speaking</button>}{voiceBusy && <button className="quiet-button" onClick={stopVoice}>Interrupt</button>}{!voiceBusy && lastVoiceBlob && !recording && <button className="quiet-button" onClick={() => void sendVoice(lastVoiceBlob)}>Retry audio</button>}</div><div className="voice-transcript-grid">{voiceTranscription && <article className="transcript-card"><span className="eyebrow">YOU SAID</span><p>{voiceTranscription}</p></article>}{voiceResponse && <article className="transcript-card"><span className="eyebrow">TYLER</span><MessageBody content={voiceResponse} /></article>}</div></div></section>
        )}

        {page === "providers" && (
          <section className="page-content"><div className="content-heading"><div><p className="eyebrow">MODEL ROUTING</p><h2>AI providers</h2><p className="muted">Keys stay on the backend. Select your preferred provider or use automatic routing.</p></div><button className="quiet-button" onClick={() => void apiJson<Record<string, unknown>>("/chat/status").then(setProviderStatus).catch((error: Error) => setPageError(error.message))}>Refresh status</button></div><div className="provider-layout"><div className="panel-card"><h3>Provider preference</h3><p className="muted">TYLER falls back to another available provider when needed.</p><select className="wide-select" value={String(user?.preferences.provider_preference ?? "auto")} onChange={(event) => void updatePreference("provider_preference", event.target.value)}><option value="auto">Automatic routing</option><option value="ollama">Ollama (local)</option><option value="nvidia">NVIDIA</option><option value="gemini">Gemini</option></select><div className="provider-list">{["ollama", "nvidia", "gemini"].map((provider) => <div className="provider-row" key={provider}><span className="provider-symbol">◇</span><span className="provider-name">{provider}<small>{provider === "ollama" ? "Local model server" : "Cloud provider"}</small></span><span className={`availability ${providerStatus[`${provider}_available`] ? "available" : "unavailable"}`}>{providerStatus[`${provider}_available`] ? "Available" : "Not available"}</span></div>)}</div></div><div className="panel-card preference-card"><h3>Response preferences</h3><label>Response style<select value={String(user?.preferences.response_style ?? "friendly")} onChange={(event) => void updatePreference("response_style", event.target.value)}><option value="friendly">Friendly</option><option value="concise">Concise</option><option value="detailed">Detailed</option><option value="bullet_points">Bullet points</option><option value="formal">Formal</option></select></label><label className="check-row"><input type="checkbox" checked={user?.preferences.memory_enabled !== false} onChange={(event) => void updatePreference("memory_enabled", event.target.checked)} />Use saved memories</label><label className="check-row"><input type="checkbox" checked={user?.preferences.web_search_enabled !== false} onChange={(event) => void updatePreference("web_search_enabled", event.target.checked)} />Allow web search</label></div></div></section>
        )}

        {page === "devices" && (
          <section className="page-content"><div className="content-heading"><div><p className="eyebrow">CONNECTED CLIENTS</p><h2>Device management</h2><p className="muted">Pair a device, review its status, and revoke access at any time.</p></div><button className="primary-button" onClick={() => void startPairing()}>＋ Add device</button></div>{pairing && <div className="pairing-card"><div><p className="eyebrow">PAIRING CODE · EXPIRES {new Date(pairing.expires_at).toLocaleTimeString()}</p><div className="pairing-code">{pairing.code}</div><p className="muted">Enter this code on your device. Approve it here when it appears.</p></div><div className="pairing-state"><span className={`status-dot ${pairingStatus?.status === "claimed" ? "claimed" : ""}`} />{pairingStatus?.status ?? "waiting"}{pairingStatus?.status === "claimed" && <button className="primary-button" onClick={() => void approvePairing()}>Approve {pairingStatus.device?.name ?? "device"}</button>}{pairingStatus?.status === "complete" && <span>Paired</span>}</div></div>}<div className="device-list">{devices.map((device) => <article className="device-card" key={device.id}><span className="device-icon">{device.device_type === "watch" ? "◉" : "▣"}</span><div className="device-info"><strong>{device.name}</strong><span>{device.device_type} · {device.firmware_version || "Version not reported"}</span><small>{device.last_seen_at ? `Last seen ${new Date(device.last_seen_at).toLocaleString()}` : "Not connected yet"}</small></div><span className={`device-status ${device.status}`}>{device.status}</span><button className="quiet-button" onClick={() => void renameDevice(device)}>Rename</button>{device.status !== "revoked" && <button className="danger-text" onClick={() => void revokeDevice(device.id)}>Revoke</button>}</article>)}{devices.length === 0 && <div className="empty-state">No devices paired yet.</div>}</div></section>
        )}

        {page === "backend" && (
          <section className="page-content settings-page"><div className="content-heading"><div><p className="eyebrow">CONNECTION</p><h2>Backend configuration</h2><p className="muted">Change the TYLER server without rebuilding the desktop application.</p></div></div><div className="panel-card backend-card"><label>Backend URL<input value={backendDraft} onChange={(event) => { setBackendDraft(event.target.value); setBackendHealth("unknown"); }} placeholder="https://tyler.example.com" /></label><p className="field-help">Use HTTPS for remote servers. Local HTTP is allowed on this computer.</p><div className="form-actions"><button className="primary-button" onClick={() => void testBackend()}>Test and save</button><span className={`health-label ${backendHealth}`}>{backendHealth === "online" ? "Connected" : backendHealth === "offline" ? "Could not connect" : "Not checked"}</span></div></div></section>
        )}

        {page === "settings" && (
          <section className="page-content settings-page"><div className="content-heading"><div><p className="eyebrow">ACCOUNT</p><h2>Application settings</h2><p className="muted">Manage your profile and personal preferences.</p></div></div><form className="panel-card settings-form" onSubmit={(event) => void saveProfile(event)}><label>Display name<input value={settingsName} onChange={(event) => setSettingsName(event.target.value)} placeholder="Your name" /></label><label>Email<input value={user?.email ?? ""} disabled /></label><label>Language<select value={String(user?.preferences.language ?? "auto")} onChange={(event) => void updatePreference("language", event.target.value)}><option value="auto">Automatic</option><option value="english">English</option><option value="tamil">Tamil</option><option value="tanglish">Tanglish</option></select></label><button className="primary-button" type="submit">Save profile</button></form><button className="danger-button signout-button" onClick={() => void logout()}>Sign out of TYLER</button></section>
        )}
      </main>
    </div>
  );
}

function ConversationHistory({
  conversations,
  onOpen,
  onRefresh,
  onError,
}: {
  conversations: Conversation[];
  onOpen: (id: string) => void;
  onRefresh: () => void;
  onError: (message: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [rows, setRows] = useState<Conversation[]>(conversations);
  useEffect(() => setRows(conversations), [conversations]);

  const search = async (event: FormEvent) => {
    event.preventDefault();
    if (!query.trim()) {
      setRows(conversations);
      return;
    }
    try {
      const result = await apiJson<{ conversations: Conversation[] }>(`/conversations/search?q=${encodeURIComponent(query.trim())}`);
      setRows(result.conversations);
    } catch (error) {
      onError(error instanceof Error ? error.message : "Search failed.");
    }
  };

  const rename = async (conversation: Conversation) => {
    const title = window.prompt("Conversation name", conversation.title ?? "New conversation")?.trim();
    if (!title) return;
    try {
      await apiJson(`/conversations/${conversation.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      onRefresh();
    } catch (error) {
      onError(error instanceof Error ? error.message : "Conversation could not be renamed.");
    }
  };

  const remove = async (conversationId: string) => {
    if (!window.confirm("Delete this conversation and its messages?")) return;
    try {
      await apiFetch(`/conversations/${conversationId}`, { method: "DELETE" });
      onRefresh();
    } catch (error) {
      onError(error instanceof Error ? error.message : "Conversation could not be deleted.");
    }
  };

  return (
    <>
      <form className="search-bar" onSubmit={(event) => void search(event)}><span>⌕</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search conversations and messages" /><button className="quiet-button" type="submit">Search</button></form>
      <div className="history-list">{rows.map((conversation) => <article className="history-card" key={conversation.id}><button className="history-open" onClick={() => onOpen(conversation.id)}><span className="conversation-icon">◌</span><span><strong>{conversation.title || "New conversation"}</strong><small>{new Date(conversation.updated_at).toLocaleString()}</small></span><span className="row-arrow">→</span></button><div className="history-actions"><button className="text-button" onClick={() => void rename(conversation)}>Rename</button><button className="danger-text" onClick={() => void remove(conversation.id)}>Delete</button></div></article>)}{rows.length === 0 && <div className="empty-state">No conversations found.</div>}</div>
    </>
  );
}

export default TylerApp;

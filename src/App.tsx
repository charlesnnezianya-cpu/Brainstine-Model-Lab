import React, { useState, useEffect } from "react";
import {
  Brain,
  MessageSquare,
  BookOpen,
  FileText,
  HelpCircle,
  Cpu,
  Server,
  ShieldCheck,
  Send,
  Settings,
  Sparkles,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Layers,
  Database,
  Terminal,
  Activity,
} from "lucide-react";

interface Message {
  role: "user" | "assistant" | "system";
  content: string;
  provider?: string;
  model?: string;
  responseSource?: string;
  globalStep?: number;
  latency?: number;
  note?: string;
  originalQuery?: string;
  normalizedQuery?: string;
  neuralQualityPassed?: boolean;
  neuralQualityReason?: string | null;
  sources?: Array<{ title: string; license: string; source_name: string }>;
}

interface Provider {
  id: string;
  name: string;
  description: string;
  is_default: boolean;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<"chat" | "tutor" | "summarizer" | "quiz" | "inspector">("chat");
  const [providers, setProviders] = useState<Provider[]>([]);
  const [selectedProvider, setSelectedProvider] = useState<string>("lightning");
  const [healthStatus, setHealthStatus] = useState<{ status: string; version: string } | null>(null);
  const [readiness, setReadiness] = useState<any>(null);
  const [modelInfo, setModelInfo] = useState<any>(null);

  const [registryInfo, setRegistryInfo] = useState<any>(null);
  const [capabilityMatrix, setCapabilityMatrix] = useState<any>(null);
  const [systemOverview, setSystemOverview] = useState<any>(null);
  const [refreshingStatus, setRefreshingStatus] = useState(false);

  // Chat state
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      content: "Welcome to LIGHTNING (formerly Brainstine Model Lab). Select an inference mode below: Hybrid Neural + KB (retrieval-assisted generation via local LIGHTNING checkpoint), Neural Only (V2-Comparable or V1 Starter checkpoint), or KB Extractive Only (local SQLite FTS5/BM25 + TF-IDF). Zero external AI APIs are used by LIGHTNING.",
      provider: "lightning",
      responseSource: "system_notice",
    },
  ]);
  const [inferenceMode, setInferenceMode] = useState<"kb_extractive" | "hybrid_rag" | "neural_only">("kb_extractive");
  const [modelSlot, setModelSlot] = useState<"v2_comp_step80" | "v1_step80">("v2_comp_step80");
  const [inputPrompt, setInputPrompt] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("You are LIGHTNING, an independent educational and reasoning AI model built from scratch.");
  const [temperature, setTemperature] = useState(0.8);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(32);
  const [loading, setLoading] = useState(false);

  // Live KB Ingestion state
  const [ingestTitle, setIngestTitle] = useState("");
  const [ingestSubject, setIngestSubject] = useState("science");
  const [ingestLicense, setIngestLicense] = useState("CC-BY-SA-4.0");
  const [ingestAttribution, setIngestAttribution] = useState("User Verified Entry");
  const [ingestText, setIngestText] = useState("");
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const [ingesting, setIngesting] = useState(false);

  // Tutor state
  const [tutorTopic, setTutorTopic] = useState("");
  const [tutorOutput, setTutorOutput] = useState("");

  // Summarizer state
  const [summarizerText, setSummarizerText] = useState("");
  const [summaryOutput, setSummaryOutput] = useState("");

  // Quiz state
  const [quizTopic, setQuizTopic] = useState("");
  const [quizOutput, setQuizOutput] = useState("");

  useEffect(() => {
    fetchProviders();
    fetchHealth();
  }, []);

  async function fetchProviders() {
    try {
      const res = await fetch("/api/providers");
      const data = await res.json();
      if (data.providers) {
        setProviders(data.providers);
      }
    } catch (err) {
      console.error("Failed to fetch providers:", err);
    }
  }

  async function fetchHealth(force = false) {
    setRefreshingStatus(true);
    try {
      const [hRes, rRes, mRes, regRes, capRes, ovRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/readiness"),
        fetch("/api/model/info"),
        fetch("/api/models/registry"),
        fetch("/api/capabilities/matrix"),
        fetch(force ? "/api/system/overview?refresh=1" : "/api/system/overview"),
      ]);
      if (hRes.ok) setHealthStatus(await hRes.json());
      if (rRes.ok) setReadiness(await rRes.json());
      if (mRes.ok) setModelInfo(await mRes.json());
      if (regRes.ok) setRegistryInfo(await regRes.json());
      if (capRes.ok) setCapabilityMatrix(await capRes.json());
      if (ovRes.ok) setSystemOverview(await ovRes.json());
    } catch (err) {
      console.error("Failed to fetch system status:", err);
    } finally {
      setRefreshingStatus(false);
    }
  }

  async function handleSendMessage(e: React.FormEvent) {
    e.preventDefault();
    if (!inputPrompt.trim() || loading) return;

    const userText = inputPrompt;
    setInputPrompt("");
    const newMessages: Message[] = [...messages, { role: "user", content: userText }];
    setMessages(newMessages);
    setLoading(true);

    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: userText,
          system_prompt: systemPrompt,
          provider: selectedProvider,
          inference_mode: inferenceMode,
          model_slot: modelSlot,
          temperature: temperature,
          top_p: topP,
          max_new_tokens: maxTokens,
          task_type: "chat",
        }),
      });
      const data = await res.json();
      if (data.status === "success" || data.status === "quality_gate_fallback" || data.status === "quality_gate_refusal") {
        setMessages([
          ...newMessages,
          {
            role: "assistant",
            content: data.text || data.reply || "(empty completion)",
            provider: data.provider,
            model: data.model,
            responseSource: data.response_source,
            globalStep: data.global_step,
            latency: data.latency_ms,
            note: data.note,
            originalQuery: data.original_query,
            normalizedQuery: data.normalized_query,
            neuralQualityPassed: data.neural_quality_passed,
            neuralQualityReason: data.neural_quality_reason,
            sources: Array.isArray(data.sources) ? data.sources : undefined,
          },
        ]);
      } else {
        setMessages([
          ...newMessages,
          {
            role: "assistant",
            content: `Unavailable: ${data.error || data.text || "Unknown generation failure."}`,
            provider: selectedProvider,
            responseSource: data.response_source,
          },
        ]);
      }
    } catch (err) {
      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content: "Network or server error connecting to LIGHTNING inference backend.",
          provider: selectedProvider,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  async function handleTutorSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!tutorTopic.trim() || loading) return;
    setLoading(true);
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: `Explain and tutor on the concept: ${tutorTopic}`,
          provider: selectedProvider,
          task_type: "tutor",
        }),
      });
      const data = await res.json();
      setTutorOutput(data.text || data.error);
    } catch (err) {
      setTutorOutput("Failed to generate tutoring response.");
    } finally {
      setLoading(false);
    }
  }

  async function handleSummarizeSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!summarizerText.trim() || loading) return;
    setLoading(true);
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: summarizerText,
          provider: selectedProvider,
          task_type: "summarizer",
        }),
      });
      const data = await res.json();
      setSummaryOutput(data.text || data.error);
    } catch (err) {
      setSummaryOutput("Failed to summarize document.");
    } finally {
      setLoading(false);
    }
  }

  async function handleQuizSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!quizTopic.trim() || loading) return;
    setLoading(true);
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: quizTopic,
          provider: selectedProvider,
          task_type: "quiz",
        }),
      });
      const data = await res.json();
      setQuizOutput(data.text || data.error);
    } catch (err) {
      setQuizOutput("Failed to generate quiz.");
    } finally {
      setLoading(false);
    }
  }

  async function handleIngestSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!ingestText.trim() || !ingestTitle.trim() || ingesting) return;
    setIngesting(true);
    setIngestStatus(null);
    try {
      const res = await fetch("/api/knowledge/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: ingestTitle.trim(),
          subject: ingestSubject,
          license: ingestLicense,
          attribution: ingestAttribution.trim() || "User Verified Entry",
          text: ingestText.trim(),
          source_name: "ui_verified_ingest",
        }),
      });
      const data = await res.json();
      if (res.ok && (data.documents_added ?? 0) > 0) {
        setIngestStatus(`Added ${data.documents_added} document (FTS5 synced). Refreshing live counts...`);
        setIngestTitle("");
        setIngestText("");
        await fetchHealth();
      } else if (res.ok && (data.skipped_exact_duplicates ?? 0) > 0) {
        setIngestStatus("Duplicate document detected and skipped (deduplication active).");
      } else {
        setIngestStatus(`Ingest failed: ${data.error || JSON.stringify(data)}`);
      }
    } catch {
      setIngestStatus("Network error while ingesting document.");
    } finally {
      setIngesting(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="bg-slate-900 border-b border-slate-800 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="bg-blue-600 p-2 rounded-xl text-white shadow-lg shadow-blue-500/20">
            <Brain className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-lg font-bold tracking-tight text-white">LIGHTNING</h1>
              <span className="bg-blue-500/10 text-blue-400 text-xs px-2 py-0.5 rounded-full font-mono border border-blue-500/20">v0.8.3</span>
            </div>
            <p className="text-xs text-slate-400">Formerly Brainstine Model Lab · Independent V1 (5.85M–20.03M) + V2 (5.77M–150.09M) Suite</p>
          </div>
        </div>

        {/* System Health & Provider Selector */}
        <div className="flex items-center space-x-4">
          <div className="hidden md:flex items-center space-x-2 bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800 text-xs">
            <span className={`w-2 h-2 rounded-full ${readiness?.neural_checkpoint_online ? "bg-emerald-500 animate-pulse" : readiness?.knowledge_engine_ready ? "bg-sky-400" : "bg-amber-500"}`} />
            <span className="text-slate-300">
              {readiness === null
                ? "Checking Status..."
                : `${readiness.runtime_mode || (readiness.model_loaded ? "Neural + KB" : "KB Extractive")} (${readiness.knowledge_document_count ?? 0} docs)`}
            </span>
          </div>

          <div className="flex items-center space-x-2">
            <span className="text-xs text-slate-400">Provider:</span>
            <select
              value={selectedProvider}
              onChange={(e) => setSelectedProvider(e.target.value)}
              className="bg-slate-950 text-slate-200 text-xs border border-slate-700 rounded-lg px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {providers.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        </div>
      </header>

      {/* Main Layout */}
      <div className="flex-1 flex flex-col md:flex-row">
        {/* Sidebar Navigation */}
        <aside className="w-full md:w-64 bg-slate-900/50 border-r border-slate-800 p-4 flex flex-row md:flex-col justify-between">
          <nav className="flex md:flex-col space-x-2 md:space-x-0 md:space-y-1.5 w-full overflow-x-auto">
            <button
              onClick={() => setActiveTab("chat")}
              className={`flex items-center space-x-3 w-full px-4 py-3 rounded-xl text-sm font-medium transition-all ${
                activeTab === "chat" ? "bg-blue-600 text-white shadow-lg shadow-blue-600/30" : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <MessageSquare className="w-4 h-4" />
              <span>AI Chatbot</span>
            </button>
            <button
              onClick={() => setActiveTab("tutor")}
              className={`flex items-center space-x-3 w-full px-4 py-3 rounded-xl text-sm font-medium transition-all ${
                activeTab === "tutor" ? "bg-blue-600 text-white shadow-lg shadow-blue-600/30" : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <BookOpen className="w-4 h-4" />
              <span>AI Tutor</span>
            </button>
            <button
              onClick={() => setActiveTab("summarizer")}
              className={`flex items-center space-x-3 w-full px-4 py-3 rounded-xl text-sm font-medium transition-all ${
                activeTab === "summarizer" ? "bg-blue-600 text-white shadow-lg shadow-blue-600/30" : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <FileText className="w-4 h-4" />
              <span>AI Summarizer</span>
            </button>
            <button
              onClick={() => setActiveTab("quiz")}
              className={`flex items-center space-x-3 w-full px-4 py-3 rounded-xl text-sm font-medium transition-all ${
                activeTab === "quiz" ? "bg-blue-600 text-white shadow-lg shadow-blue-600/30" : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <HelpCircle className="w-4 h-4" />
              <span>Quiz Maker</span>
            </button>
            <button
              onClick={() => setActiveTab("inspector")}
              className={`flex items-center space-x-3 w-full px-4 py-3 rounded-xl text-sm font-medium transition-all ${
                activeTab === "inspector" ? "bg-blue-600 text-white shadow-lg shadow-blue-600/30" : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <Cpu className="w-4 h-4" />
              <span>Model Inspector</span>
            </button>
          </nav>

          <div className="hidden md:block bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs text-slate-400 space-y-2 mt-4 tabular-nums">
            <div className="flex items-center justify-between gap-2">
              <span>Runtime</span>
              <span className={`font-mono ${readiness?.neural_checkpoint_online ? "text-emerald-400" : "text-slate-200"}`}>
                {readiness?.runtime_mode || (readiness?.model_loaded ? "Neural + KB" : "KB Extractive")}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>V1 Starter</span>
              <span className="text-slate-200 font-mono">
                {modelInfo?.architecture_spec?.parameter_count
                  ? `${(modelInfo.architecture_spec.parameter_count / 1e6).toFixed(2)}M`
                  : "5.85M"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>V2-100M (exact)</span>
              <span className="text-sky-300 font-mono">
                {modelInfo?.architecture_spec?.v2_parameter_count
                  ? `${(modelInfo.architecture_spec.v2_parameter_count / 1e6).toFixed(2)}M`
                  : "99.31M"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>V2-150M (exact)</span>
              <span className="text-slate-200 font-mono">150.09M</span>
            </div>
            <div className="flex items-center justify-between">
              <span>KB Docs</span>
              <span className="text-slate-200 font-mono">
                {systemOverview?.knowledge_db?.stats?.document_count ?? readiness?.knowledge_document_count ?? "—"}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span>Frontier</span>
              <span className="text-slate-200 font-mono text-right">
                {systemOverview?.model_registry?.frontier_summary
                  ? `${systemOverview.model_registry.frontier_summary.production_ready}/${systemOverview.model_registry.frontier_summary.total} Prod (${systemOverview.model_registry.frontier_summary.configured}/${systemOverview.model_registry.frontier_summary.total} Cfg)`
                  : registryInfo
                    ? `${registryInfo.production_completed_count ?? 0}/8 Prod (${registryInfo.configured_count ?? 8}/8 Cfg)`
                    : "—"}
              </span>
            </div>
            <button
              onClick={() => fetchHealth(true)}
              disabled={refreshingStatus}
              className="w-full mt-2 pt-2 border-t border-slate-800/80 text-[11px] text-slate-400 hover:text-slate-200 disabled:opacity-50 flex items-center justify-center gap-1.5"
            >
              <RefreshCw className={`w-3 h-3 ${refreshingStatus ? "animate-spin" : ""}`} />
              <span>{refreshingStatus ? "Refreshing..." : "Refresh Live Status"}</span>
            </button>
          </div>
        </aside>

        {/* Content Area */}
        <main className="flex-1 flex flex-col bg-slate-950 overflow-hidden">
          {activeTab === "chat" && (
            <div className="flex-1 flex flex-col h-full">
              {/* Chat Messages */}
              <div className="flex-1 overflow-y-auto p-6 space-y-4">
                {messages.map((msg, idx) => (
                  <div key={idx} className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}>
                    <div
                      className={`max-w-2xl rounded-2xl px-5 py-3.5 text-sm leading-relaxed ${
                        msg.role === "user"
                          ? "bg-blue-600 text-white rounded-br-sm shadow-md"
                          : "bg-slate-900 border border-slate-800 text-slate-100 rounded-bl-sm shadow-md"
                      }`}
                    >
                      <div className="whitespace-pre-wrap">{msg.content}</div>
                    </div>
                    {msg.role === "assistant" && (
                      <div className="flex flex-wrap items-center gap-3 mt-1.5 text-xs text-slate-500 px-2 font-mono">
                        <span>Source: <strong className="text-slate-300">{msg.responseSource || msg.provider || "lightning"}</strong></span>
                        {msg.model && <span>Model: <strong className="text-slate-400">{msg.model}</strong></span>}
                        {typeof msg.globalStep === "number" && <span>Step: <strong className="text-slate-400">{msg.globalStep}</strong></span>}
                        {msg.latency && <span>Latency: <strong className="text-slate-400">{msg.latency}ms</strong></span>}
                        {msg.neuralQualityPassed === false && (
                          <span className="text-amber-400">
                            Quality Gate: rejected neural output ({msg.neuralQualityReason || "incoherent"})
                          </span>
                        )}
                        {msg.normalizedQuery && msg.originalQuery && msg.normalizedQuery !== msg.originalQuery && (
                          <span>Interpreted as: <strong className="text-slate-400">{msg.normalizedQuery}</strong></span>
                        )}
                      </div>
                    )}
                    {msg.role === "assistant" && msg.sources && msg.sources.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 mt-1 px-2">
                        {msg.sources.slice(0, 3).map((s, si) => (
                          <span key={si} className="text-[10px] font-mono bg-slate-900 border border-slate-800 text-slate-400 px-2 py-0.5 rounded">
                            {s.title} ({s.license})
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
                {loading && (
                  <div className="flex items-center space-x-2 text-slate-400 text-sm py-2">
                    <RefreshCw className="w-4 h-4 animate-spin text-blue-500" />
                    <span>LIGHTNING is generating response...</span>
                  </div>
                )}
              </div>

              {/* Chat Mode Selector & Input */}
              <div className="bg-slate-900 border-t border-slate-800 p-4 space-y-2.5">
                <div className="max-w-4xl mx-auto flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-slate-400 font-medium">Mode:</span>
                  <select
                    value={inferenceMode}
                    onChange={(e) => setInferenceMode(e.target.value as any)}
                    className="bg-slate-950 text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  >
                    <option value="hybrid_rag">Hybrid Neural + KB (Retrieval-Assisted)</option>
                    <option value="neural_only">Neural Only (Checkpoint Generation)</option>
                    <option value="kb_extractive">KB Extractive Only (SQLite FTS5/BM25)</option>
                  </select>
                  {inferenceMode !== "kb_extractive" && (
                    <select
                      value={modelSlot}
                      onChange={(e) => setModelSlot(e.target.value as any)}
                      className="bg-slate-950 text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1 focus:outline-none focus:ring-1 focus:ring-blue-500"
                    >
                      <option value="v2_comp_step80">V2-Comparable (5.77M · Step 80)</option>
                      <option value="v1_step80">V1 Starter (5.85M · Step 80)</option>
                    </select>
                  )}
                  <span className="text-[11px] text-slate-500 ml-auto font-mono">
                    {inferenceMode === "kb_extractive"
                      ? `Extractive lookup over ${readiness?.knowledge_document_count ?? 0} verified KB docs`
                      : inferenceMode === "hybrid_rag"
                        ? "KB retrieval + real local LIGHTNING checkpoint"
                        : "Raw local checkpoint weights (early-stage CPU run)"}
                  </span>
                </div>
                <form onSubmit={handleSendMessage} className="max-w-4xl mx-auto flex items-center space-x-3">
                  <input
                    type="text"
                    value={inputPrompt}
                    onChange={(e) => setInputPrompt(e.target.value)}
                    placeholder="Ask LIGHTNING anything (science, coding, reasoning, explanations)..."
                    className="flex-1 bg-slate-950 text-slate-100 placeholder-slate-500 border border-slate-800 rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                  <button
                    type="submit"
                    disabled={loading || !inputPrompt.trim()}
                    className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-5 py-3 rounded-xl font-medium text-sm transition-all flex items-center space-x-2 shadow-lg shadow-blue-600/20"
                  >
                    <span>Send</span>
                    <Send className="w-4 h-4" />
                  </button>
                </form>
              </div>
            </div>
          )}

          {activeTab === "tutor" && (
            <div className="flex-1 p-8 overflow-y-auto max-w-4xl mx-auto w-full">
              <h2 className="text-2xl font-bold text-white mb-2">AI Tutor</h2>
              <p className="text-slate-400 text-sm mb-6">Interactive educational explanations and step-by-step tutoring powered by LIGHTNING.</p>
              <form onSubmit={handleTutorSubmit} className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1">Concept or Topic to Learn</label>
                  <input
                    type="text"
                    value={tutorTopic}
                    onChange={(e) => setTutorTopic(e.target.value)}
                    placeholder="e.g., Photosynthesis, Causal Self-Attention, Macroeconomic Fiscal Policy..."
                    className="w-full bg-slate-900 text-slate-100 border border-slate-800 rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
                <button
                  type="submit"
                  disabled={loading || !tutorTopic.trim()}
                  className="bg-blue-600 hover:bg-blue-500 text-white px-6 py-3 rounded-xl font-medium text-sm transition-all"
                >
                  {loading ? "Generating Lesson..." : "Generate Tutoring Explanation"}
                </button>
              </form>
              {tutorOutput && (
                <div className="mt-8 bg-slate-900 border border-slate-800 rounded-2xl p-6 text-sm leading-relaxed whitespace-pre-wrap">
                  {tutorOutput}
                </div>
              )}
            </div>
          )}

          {activeTab === "summarizer" && (
            <div className="flex-1 p-8 overflow-y-auto max-w-4xl mx-auto w-full">
              <h2 className="text-2xl font-bold text-white mb-2">AI Summarizer</h2>
              <p className="text-slate-400 text-sm mb-6">Extract core concepts and structured summaries from articles or study notes.</p>
              <form onSubmit={handleSummarizeSubmit} className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1">Source Text / Document Content</label>
                  <textarea
                    rows={6}
                    value={summarizerText}
                    onChange={(e) => setSummarizerText(e.target.value)}
                    placeholder="Paste document text or notes here..."
                    className="w-full bg-slate-900 text-slate-100 border border-slate-800 rounded-xl p-4 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
                <button
                  type="submit"
                  disabled={loading || !summarizerText.trim()}
                  className="bg-blue-600 hover:bg-blue-500 text-white px-6 py-3 rounded-xl font-medium text-sm transition-all"
                >
                  {loading ? "Summarizing..." : "Summarize Document"}
                </button>
              </form>
              {summaryOutput && (
                <div className="mt-8 bg-slate-900 border border-slate-800 rounded-2xl p-6 text-sm leading-relaxed whitespace-pre-wrap">
                  {summaryOutput}
                </div>
              )}
            </div>
          )}

          {activeTab === "quiz" && (
            <div className="flex-1 p-8 overflow-y-auto max-w-4xl mx-auto w-full">
              <h2 className="text-2xl font-bold text-white mb-2">Quiz Maker</h2>
              <p className="text-slate-400 text-sm mb-6">Create original quiz questions with plausible distractors and educational explanations.</p>
              <form onSubmit={handleQuizSubmit} className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1">Quiz Subject or Learning Objective</label>
                  <input
                    type="text"
                    value={quizTopic}
                    onChange={(e) => setQuizTopic(e.target.value)}
                    placeholder="e.g., World History, Neural Network Layers, Organic Chemistry..."
                    className="w-full bg-slate-900 text-slate-100 border border-slate-800 rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
                <button
                  type="submit"
                  disabled={loading || !quizTopic.trim()}
                  className="bg-blue-600 hover:bg-blue-500 text-white px-6 py-3 rounded-xl font-medium text-sm transition-all"
                >
                  {loading ? "Creating Quiz..." : "Generate Quiz Questions"}
                </button>
              </form>
              {quizOutput && (
                <div className="mt-8 bg-slate-900 border border-slate-800 rounded-2xl p-6 text-sm leading-relaxed whitespace-pre-wrap">
                  {quizOutput}
                </div>
              )}
            </div>
          )}

          {activeTab === "inspector" && (
            <div className="flex-1 p-6 md:p-8 overflow-y-auto max-w-6xl mx-auto w-full space-y-6 tabular-nums">
              <div className="flex flex-wrap items-end justify-between gap-3 border-b border-slate-800 pb-4">
                <div>
                  <h2 className="text-xl font-semibold text-white tracking-tight">System &amp; Model Inspector</h2>
                  <p className="text-slate-400 text-xs mt-1">
                    Live backend state across model registry, corpus expansion, training audits, knowledge database, and readiness gates. Zero external AI APIs.
                  </p>
                </div>
                <button
                  onClick={() => fetchHealth(true)}
                  disabled={refreshingStatus}
                  className="bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 text-xs px-3 py-1.5 rounded-lg flex items-center gap-1.5 disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${refreshingStatus ? "animate-spin" : ""}`} />
                  <span>{refreshingStatus ? "Refreshing..." : "Refresh Overview"}</span>
                </button>
              </div>

              {/* E. System Readiness (Summary Matrix) */}
              {Array.isArray(systemOverview?.system_readiness) && (
                <section className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
                  <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                      <ShieldCheck className="w-4 h-4 text-sky-400" />
                      <span>E. System Readiness Matrix</span>
                    </h3>
                    <span className="text-[11px] font-mono text-slate-400">
                      Target · Configured · Acquired · Materialized · Trained · Evaluated · Deployed
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="px-4 py-2.5 font-medium">Area</th>
                          <th className="px-4 py-2.5 font-medium">Lifecycle Stage</th>
                          <th className="px-4 py-2.5 font-medium">Status</th>
                          <th className="px-4 py-2.5 font-medium">Live Detail</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/80">
                        {systemOverview.system_readiness.map((row: any, i: number) => {
                          const tone =
                            row.status === "PASS"
                              ? "text-emerald-400"
                              : row.status === "FAIL" || row.status === "BLOCKED"
                                ? "text-amber-300"
                                : row.status === "READY_GPU_PENDING"
                                  ? "text-sky-300"
                                  : "text-slate-300";
                          return (
                            <tr key={i} className="hover:bg-slate-800/30">
                              <td className="px-4 py-2.5 text-slate-100 font-medium whitespace-nowrap">{row.area}</td>
                              <td className="px-4 py-2.5 font-mono text-slate-300 whitespace-nowrap">{row.stage}</td>
                              <td className={`px-4 py-2.5 font-mono font-medium whitespace-nowrap ${tone}`}>{row.status}</td>
                              <td className="px-4 py-2.5 text-slate-400">{row.detail}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {/* A. Model Registry */}
              <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                    <Layers className="w-4 h-4 text-violet-400" />
                    <span>A. Model Registry</span>
                  </h3>
                  <span className="text-[11px] font-mono text-slate-400">
                    6 preserved LMs · {(systemOverview?.model_registry?.t4_candidates || []).length} T4 candidates ·{" "}
                    {systemOverview?.model_registry?.frontier_summary?.production_ready ?? registryInfo?.production_completed_count ?? 0}/8 frontier prod (
                    {systemOverview?.model_registry?.frontier_summary?.configured ?? registryInfo?.configured_count ?? 8}/8 configured)
                  </span>
                </div>

                {/* 6 Approved Language Models */}
                <div className="space-y-2">
                  <div className="text-xs font-medium text-slate-300">Approved Preserved Language Models (Exact Parameter Counts)</div>
                  <div className="overflow-x-auto border border-slate-800 rounded-lg">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="px-3 py-2 font-medium">Model</th>
                          <th className="px-3 py-2 font-medium text-right">Exact Params</th>
                          <th className="px-3 py-2 font-medium">Tokenizer / Ctx</th>
                          <th className="px-3 py-2 font-medium">Lifecycle (Cfg/Trn/Evl/Inf/Prod)</th>
                          <th className="px-3 py-2 font-medium">Blocker</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/80">
                        {(systemOverview?.model_registry?.approved_language_models || Object.values(registryInfo?.expanded_models || {})).map((em: any) => (
                          <tr key={em.model_id} className="hover:bg-slate-800/30">
                            <td className="px-3 py-2">
                              <div className="text-slate-100 font-medium">{em.display_name}</div>
                              <div className="text-[11px] font-mono text-slate-500">{em.model_id} · {em.tensor_count} tensors</div>
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-slate-200 whitespace-nowrap">
                              {Number(em.exact_parameters || 0).toLocaleString()}
                            </td>
                            <td className="px-3 py-2 font-mono text-slate-400 whitespace-nowrap">
                              {em.tokenizer_id || `V=${em.vocab_size}`} · ctx {em.context_length}
                            </td>
                            <td className="px-3 py-2 font-mono whitespace-nowrap">
                              <span className={em.configured ? "text-emerald-400" : "text-slate-600"}>{em.configured ? "Y" : "N"}</span>
                              <span className="text-slate-600"> / </span>
                              <span className={em.trained ? "text-emerald-400" : "text-slate-400"}>{em.trained ? "Y" : "N"}</span>
                              <span className="text-slate-600"> / </span>
                              <span className={em.evaluated ? "text-emerald-400" : "text-slate-400"}>{em.evaluated ? "Y" : "N"}</span>
                              <span className="text-slate-600"> / </span>
                              <span className={em.inference_ready ? "text-emerald-400" : "text-slate-400"}>{em.inference_ready ? "Y" : "N"}</span>
                              <span className="text-slate-600"> / </span>
                              <span className={em.production_ready ? "text-emerald-400" : "text-amber-300"}>{em.production_ready ? "Y" : "N"}</span>
                            </td>
                            <td className="px-3 py-2 text-[11px] text-slate-400 max-w-xs">{em.blocker || "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Larger Colab T4 Candidates */}
                {Array.isArray(systemOverview?.model_registry?.t4_candidates) && systemOverview.model_registry.t4_candidates.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-slate-300">Larger Colab Tesla T4 Scaling Candidates (Analytically Verified, Untrained)</div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      {systemOverview.model_registry.t4_candidates.map((tc: any) => (
                        <div key={tc.model_id} className="bg-slate-950 border border-slate-800 rounded-lg p-3 space-y-1">
                          <div className="flex items-start justify-between gap-2">
                            <span className="text-slate-100 font-medium">{tc.display_name}</span>
                            <span className="font-mono text-[11px] text-sky-300 shrink-0">
                              ~{Number(tc.t4_seq1024_est_gib).toFixed(2)} GiB @ 1024
                            </span>
                          </div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {Number(tc.exact_parameters || 0).toLocaleString()} params · {tc.tensor_count} tensors · {tc.tokenizer_id} · T4 feasible: {tc.t4_feasible ? "Yes" : "No"}
                          </div>
                          <div className="text-[11px] text-amber-300/85">{tc.blocker}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* 8 Frontier Multimodal Models */}
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-medium text-slate-300">
                      8 Frontier Multimodal Models ({Number(systemOverview?.model_registry?.frontier_summary?.total_unique_parameters || 296427883280).toLocaleString()} unique params)
                    </span>
                    <span className="text-[11px] font-mono text-amber-300">
                      {systemOverview?.model_registry?.frontier_summary?.production_ready ?? 0}/8 Production ·{" "}
                      {systemOverview?.model_registry?.frontier_summary?.trained ?? 0}/8 Trained ·{" "}
                      {systemOverview?.model_registry?.frontier_summary?.configured ?? 8}/8 Configured
                    </span>
                  </div>
                  <div className="overflow-x-auto border border-slate-800 rounded-lg">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="px-3 py-2 font-medium">Model</th>
                          <th className="px-3 py-2 font-medium">Modality / Op</th>
                          <th className="px-3 py-2 font-medium text-right">Target Params</th>
                          <th className="px-3 py-2 font-medium">Cfg / Trn / Evl / Inf / Prod</th>
                          <th className="px-3 py-2 font-medium">Blocker</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/80">
                        {(systemOverview?.model_registry?.frontier_8_models || registryInfo?.frontier_8_models || []).map((fm: any) => (
                          <tr key={fm.model_id} className="hover:bg-slate-800/30">
                            <td className="px-3 py-2">
                              <div className="text-slate-100 font-medium">{fm.display_name}</div>
                              <div className="text-[11px] font-mono text-slate-500">{fm.model_id}</div>
                            </td>
                            <td className="px-3 py-2 font-mono text-slate-400 whitespace-nowrap">{fm.modality} · {fm.operation}</td>
                            <td className="px-3 py-2 text-right font-mono text-slate-200 whitespace-nowrap">
                              {Number(fm.total_params || 0) >= 1e9
                                ? `${(Number(fm.total_params) / 1e9).toFixed(2)}B`
                                : `${(Number(fm.total_params) / 1e6).toFixed(2)}M`}
                            </td>
                            <td className="px-3 py-2 font-mono whitespace-nowrap">
                              <span className={fm.configured ? "text-emerald-400" : "text-slate-600"}>{fm.configured ? "Y" : "N"}</span>
                              <span className="text-slate-600">/</span>
                              <span className={fm.trained ? "text-emerald-400" : "text-slate-400"}>{fm.trained ? "Y" : "N"}</span>
                              <span className="text-slate-600">/</span>
                              <span className={fm.evaluated ? "text-emerald-400" : "text-slate-400"}>{fm.evaluated ? "Y" : "N"}</span>
                              <span className="text-slate-600">/</span>
                              <span className={fm.inference_ready ? "text-emerald-400" : "text-slate-400"}>{fm.inference_ready ? "Y" : "N"}</span>
                              <span className="text-slate-600">/</span>
                              <span className={fm.production_ready ? "text-emerald-400" : "text-amber-300"}>{fm.production_ready ? "Y" : "N"}</span>
                            </td>
                            <td className="px-3 py-2 text-[11px] text-slate-400 max-w-sm">{fm.blocker}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>

              {/* B. Corpus Expansion */}
              <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                    <Database className="w-4 h-4 text-emerald-400" />
                    <span>B. Corpus Expansion &amp; Shard Integrity</span>
                  </h3>
                  <span className="text-[11px] font-mono text-slate-400">
                    Dedup splits: {systemOverview?.corpus_expansion?.split_doc_counts?.train ?? 0} train /{" "}
                    {systemOverview?.corpus_expansion?.split_doc_counts?.val ?? 0} val /{" "}
                    {systemOverview?.corpus_expansion?.split_doc_counts?.test ?? 0} test · Leakage:{" "}
                    <span className={systemOverview?.corpus_expansion?.leakage_detected ? "text-red-400" : "text-emerald-400"}>
                      {systemOverview?.corpus_expansion?.leakage_detected ? "DETECTED" : "None"}
                    </span>
                  </span>
                </div>
                <p className="text-[11px] text-slate-400">
                  Immediate approved pretraining targets: <span className="font-mono text-slate-200">V3-15K = 120,000,000</span> and{" "}
                  <span className="font-mono text-slate-200">V2-30K = 100,000,000</span> unique approved training tokens (val/test, KB docs, and media excluded).
                  Long-term roadmap goals (<span className="font-mono text-slate-300">1B / 50B+</span>) are tracked separately.
                </p>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                  {Object.entries(systemOverview?.corpus_expansion?.variants || {}).map(([key, v]: [string, any]) => {
                    const pct = Math.min(100, Number(v.pct_complete || 0));
                    return (
                      <div key={key} className="bg-slate-950 border border-slate-800 rounded-lg p-3.5 space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold text-slate-100 uppercase">{key.replace("_", "-")}</span>
                          <span className="font-mono text-[11px] text-slate-300">
                            {Number(v.train_tokens || 0).toLocaleString()} / {Number(v.target_train_tokens || 0).toLocaleString()} ({Number(v.pct_complete || 0).toFixed(2)}%)
                          </span>
                        </div>
                        <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                          <div
                            className={`h-full ${pct >= 100 ? "bg-emerald-500" : "bg-sky-500"}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] font-mono text-slate-400">
                          <span>Shortfall: <strong className="text-slate-200">{Number(v.shortfall_tokens || 0).toLocaleString()}</strong></span>
                          <span>Shards: <strong className="text-slate-200">{v.shard_bins?.train ?? 0}T / {v.shard_bins?.val ?? 0}V / {v.shard_bins?.test ?? 0}Te</strong></span>
                          <span>Val tokens: <strong className="text-slate-300">{Number(v.val_tokens || 0).toLocaleString()}</strong></span>
                          <span>Test tokens: <strong className="text-slate-300">{Number(v.test_tokens || 0).toLocaleString()}</strong></span>
                          <span>Double-EOS: <strong className={v.double_eos_protected ? "text-emerald-400" : "text-amber-300"}>{v.double_eos_protected ? "Protected" : "Unverified"}</strong></span>
                          <span>Materialized: <strong className={v.materialized ? "text-emerald-400" : "text-amber-300"}>{v.materialized ? "Yes" : "No"}</strong></span>
                        </div>
                        {v.tokenizer_vocab_sha256 && (
                          <div className="text-[10px] font-mono text-slate-500 truncate">
                            vocab sha256: {v.tokenizer_vocab_sha256}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>

              {/* C. Training & Architecture */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                  <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                    <Terminal className="w-4 h-4 text-sky-400" />
                    <span>C. Training Status &amp; Audits</span>
                  </h3>
                  <div className="space-y-2 text-xs text-slate-300">
                    <div className="flex justify-between border-b border-slate-800 pb-1.5 gap-3">
                      <span className="text-slate-500">Stage</span>
                      <span className="font-mono text-slate-100 text-right">{systemOverview?.training?.stage || "—"}</span>
                    </div>
                    <div className="flex justify-between border-b border-slate-800 pb-1.5 gap-3">
                      <span className="text-slate-500">Checkpoints on Disk</span>
                      <span className="font-mono text-slate-100">{systemOverview?.training?.checkpoints_on_disk ?? 0}</span>
                    </div>
                    <div className="flex justify-between border-b border-slate-800 pb-1.5 gap-3">
                      <span className="text-slate-500">Host GPU / PyTorch</span>
                      <span className="font-mono text-amber-300">
                        {systemOverview?.training?.host_gpu_available ? "GPU Online" : "No GPU"} /{" "}
                        {systemOverview?.training?.host_torch_available ? "torch OK" : "No torch"}
                      </span>
                    </div>
                    <div className="flex justify-between border-b border-slate-800 pb-1.5 gap-3">
                      <span className="text-slate-500">CPU Stage A Parity</span>
                      <span className={`font-mono ${systemOverview?.training?.audit?.stage_a_parity_passed ? "text-emerald-400" : "text-slate-400"}`}>
                        {systemOverview?.training?.audit?.stage_a_parity_passed ? "PASS (prior audit)" : "PENDING"}
                      </span>
                    </div>
                    <div className="flex justify-between border-b border-slate-800 pb-1.5 gap-3">
                      <span className="text-slate-500">CPU Stage B Resume (V1 / V2-Comp)</span>
                      <span className="font-mono text-emerald-400">
                        {systemOverview?.training?.audit?.stage_b_v1_resume_passed ? "PASS" : "—"} /{" "}
                        {systemOverview?.training?.audit?.stage_b_v2_comp_passed ? "PASS" : "—"}
                      </span>
                    </div>
                    {modelInfo?.training_status && (
                      <div className="flex justify-between gap-3">
                        <span className="text-slate-500">Best Val Loss / PPL</span>
                        <span className="font-mono text-slate-200 text-right">
                          {modelInfo.training_status.best_val_loss} / {modelInfo.training_status.best_perplexity}
                        </span>
                      </div>
                    )}
                  </div>
                  {Array.isArray(systemOverview?.training?.blockers) && systemOverview.training.blockers.length > 0 && (
                    <div className="bg-amber-950/20 border border-amber-500/30 rounded-lg p-3 text-[11px] text-amber-100/85 space-y-1">
                      <div className="font-semibold flex items-center gap-1.5 text-amber-300">
                        <AlertCircle className="w-3.5 h-3.5" />
                        <span>Active Blockers</span>
                      </div>
                      {systemOverview.training.blockers.map((b: string, i: number) => (
                        <div key={i}>• {b}</div>
                      ))}
                    </div>
                  )}
                </section>

                {/* Architecture Baseline */}
                {modelInfo && (
                  <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                    <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                      <Cpu className="w-4 h-4 text-blue-400" />
                      <span>Preserved Architecture Spec (V1 Baseline)</span>
                    </h3>
                    <div className="space-y-2 text-xs text-slate-300">
                      <div className="flex justify-between border-b border-slate-800 pb-1.5">
                        <span className="text-slate-500">Normalization</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.normalization}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-1.5">
                        <span className="text-slate-500">Attention</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.attention}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-1.5">
                        <span className="text-slate-500">FFN</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.ffn}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-1.5">
                        <span className="text-slate-500">Vocabulary Size</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.vocab_size}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-1.5">
                        <span className="text-slate-500">Context Length</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.context_length}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Runtime / Checkpoint</span>
                        <span className="text-slate-200 text-right max-w-[60%]">{modelInfo.training_status.instruction_sft}</span>
                      </div>
                    </div>
                  </section>
                )}
              </div>

              {/* D. Knowledge Database & Live Ingestion */}
              <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                    <Database className="w-4 h-4 text-emerald-400" />
                    <span>D. Knowledge Database &amp; Live Ingestion</span>
                  </h3>
                  <span className="text-[11px] font-mono text-slate-400">
                    {systemOverview?.knowledge_db?.stats?.document_count ?? readiness?.knowledge_document_count ?? 0} docs ·{" "}
                    {systemOverview?.knowledge_db?.stats?.chunk_count ?? 0} chunks · FTS5:{" "}
                    <strong className={systemOverview?.knowledge_db?.fts_available ? "text-emerald-400" : "text-amber-300"}>
                      {systemOverview?.knowledge_db?.indexing_status || "unknown"}
                    </strong>
                  </span>
                </div>

                {systemOverview?.knowledge_db?.retrieval_test && (
                  <div className="bg-slate-950 border border-slate-800 rounded-lg px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                    <span className="text-slate-300">
                      Live retrieval check: &ldquo;{systemOverview.knowledge_db.retrieval_test.query}&rdquo; →{" "}
                      <strong className="text-white">{systemOverview.knowledge_db.retrieval_test.top_title || "none"}</strong>{" "}
                      ({systemOverview.knowledge_db.retrieval_test.source_name || "—"}, {systemOverview.knowledge_db.retrieval_test.license || "—"})
                    </span>
                    <span className={systemOverview.knowledge_db.retrieval_test.passed ? "text-emerald-400" : "text-amber-300"}>
                      {systemOverview.knowledge_db.retrieval_test.passed ? "PASS (sufficient)" : systemOverview.knowledge_db.retrieval_test.evidence_status}
                    </span>
                  </div>
                )}

                <form onSubmit={handleIngestSubmit} className="space-y-3 text-xs pt-1">
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <input
                      type="text"
                      value={ingestTitle}
                      onChange={(e) => setIngestTitle(e.target.value)}
                      placeholder="Document title"
                      className="bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                    />
                    <select
                      value={ingestSubject}
                      onChange={(e) => setIngestSubject(e.target.value)}
                      className="bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-200 focus:outline-none focus:ring-1 focus:ring-blue-500"
                    >
                      <option value="science">science</option>
                      <option value="mathematics">mathematics</option>
                      <option value="programming">programming</option>
                      <option value="stem">stem</option>
                      <option value="general">general</option>
                    </select>
                    <select
                      value={ingestLicense}
                      onChange={(e) => setIngestLicense(e.target.value)}
                      className="bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-200 focus:outline-none focus:ring-1 focus:ring-blue-500"
                    >
                      <option value="CC-BY-SA-4.0">CC-BY-SA-4.0</option>
                      <option value="CC-BY-4.0">CC-BY-4.0</option>
                      <option value="CC0-1.0">CC0-1.0</option>
                      <option value="Public-Domain">Public-Domain</option>
                      <option value="MIT">MIT</option>
                      <option value="User-Provided-Permitted">User-Provided-Permitted</option>
                    </select>
                  </div>
                  <input
                    type="text"
                    value={ingestAttribution}
                    onChange={(e) => setIngestAttribution(e.target.value)}
                    placeholder="Attribution / Source"
                    className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                  <textarea
                    rows={3}
                    value={ingestText}
                    onChange={(e) => setIngestText(e.target.value)}
                    placeholder="Paste verified licensed document text to index into SQLite FTS5..."
                    className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                  <div className="flex items-center justify-between gap-3">
                    <button
                      type="submit"
                      disabled={ingesting || !ingestTitle.trim() || !ingestText.trim()}
                      className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white px-4 py-2 rounded-lg font-medium transition-colors"
                    >
                      {ingesting ? "Ingesting..." : "Ingest & Index Document"}
                    </button>
                    {ingestStatus && <span className="text-slate-300 font-mono">{ingestStatus}</span>}
                  </div>
                </form>
              </section>

              {capabilityMatrix && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-lg font-semibold text-white flex items-center space-x-2">
                      <Activity className="w-5 h-5 text-cyan-400" />
                      <span>Modality Capabilities & Stage A–H Gates</span>
                    </h3>
                    <span className="text-xs font-mono text-slate-400">
                      {capabilityMatrix.neural_trained_count}/{capabilityMatrix.total_modalities} neural trained · {capabilityMatrix.kb_docs} KB docs · External AI: {capabilityMatrix.external_ai_apis_used ? "Yes" : "No"}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                    {(capabilityMatrix.modalities || []).map((mod: any) => (
                      <div key={mod.modality} className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-slate-100 font-medium">{mod.display_name}</span>
                          <span
                            className={`font-mono px-2 py-0.5 rounded border shrink-0 ${
                              mod.neural_trained
                                ? "border-emerald-500/40 text-emerald-400 bg-emerald-500/10"
                                : mod.status === "hybrid_kb_only" || mod.status === "benchmark_ready_neural_untrained"
                                ? "border-cyan-500/40 text-cyan-300 bg-cyan-500/10"
                                : "border-amber-500/40 text-amber-300 bg-amber-500/10"
                            }`}
                          >
                            {mod.mode}
                          </span>
                        </div>
                        <div className="text-slate-400 leading-relaxed">{mod.honest_note}</div>
                      </div>
                    ))}
                  </div>

                  {capabilityMatrix.stage_a_to_h?.stages && (
                    <div className="pt-2 border-t border-slate-800 space-y-2">
                      <div className="flex flex-wrap items-center justify-between text-xs text-slate-400 font-mono">
                        <span>Stage A–H Training Progression</span>
                        <span>
                          {capabilityMatrix.stage_a_to_h.passed_count} passed · {capabilityMatrix.stage_a_to_h.blocked_count} blocked · next: {capabilityMatrix.stage_a_to_h.next_runnable_stage || "none"}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                        {capabilityMatrix.stage_a_to_h.stages.map((st: any) => (
                          <div key={st.stage_id} className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                            <div className="flex items-center justify-between font-mono">
                              <span className="text-white font-semibold">Stage {st.stage_id}</span>
                              <span className={st.status === "passed" ? "text-emerald-400" : "text-amber-300"}>
                                {st.status}
                              </span>
                            </div>
                            <div className="text-slate-500 truncate mt-0.5" title={st.title}>
                              {st.title}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

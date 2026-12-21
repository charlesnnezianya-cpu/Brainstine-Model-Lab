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
} from "lucide-react";

interface Message {
  role: "user" | "assistant" | "system";
  content: string;
  provider?: string;
  latency?: number;
  originalQuery?: string;
  normalizedQuery?: string;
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
  const [selectedProvider, setSelectedProvider] = useState<string>("brainstine");
  const [healthStatus, setHealthStatus] = useState<{ status: string; version: string } | null>(null);
  const [readiness, setReadiness] = useState<any>(null);
  const [modelInfo, setModelInfo] = useState<any>(null);

  // Chat state
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      content: "Welcome to Brainstine Model Lab. I am Brainstine's independently developed decoder-only Transformer language model (v0.6.0), trained strictly from randomly initialized weights with zero external pretrained model weights. How can I assist you with reasoning, education, or document intelligence today?",
      provider: "brainstine",
    },
  ]);
  const [inputPrompt, setInputPrompt] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("You are Brainstine, an educational and reasoning AI model built from scratch.");
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(64);
  const [loading, setLoading] = useState(false);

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

  async function fetchHealth() {
    try {
      const hRes = await fetch("/api/health");
      const hData = await hRes.json();
      setHealthStatus(hData);

      const rRes = await fetch("/api/readiness");
      const rData = await rRes.json();
      setReadiness(rData);

      const mRes = await fetch("/api/model/info");
      const mData = await mRes.json();
      setModelInfo(mData);
    } catch (err) {
      console.error("Failed to fetch system status:", err);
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
          temperature: temperature,
          top_p: topP,
          max_new_tokens: maxTokens,
          task_type: "chat",
        }),
      });
      const data = await res.json();
      if (data.status === "success") {
        setMessages([
          ...newMessages,
          {
            role: "assistant",
            content: data.text || data.reply,
            provider: data.provider,
            latency: data.latency_ms,
            originalQuery: data.original_query,
            normalizedQuery: data.normalized_query,
            sources: Array.isArray(data.sources) ? data.sources : undefined,
          },
        ]);
      } else {
        setMessages([
          ...newMessages,
          {
            role: "assistant",
            content: `Error: ${data.error || "Unknown generation failure."}`,
            provider: selectedProvider,
          },
        ]);
      }
    } catch (err) {
      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content: "Network or server error connecting to Brainstine inference backend.",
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
              <h1 className="text-lg font-bold tracking-tight text-white">Brainstine Model Lab</h1>
              <span className="bg-blue-500/10 text-blue-400 text-xs px-2 py-0.5 rounded-full font-mono border border-blue-500/20">v0.6.0</span>
            </div>
            <p className="text-xs text-slate-400">Independent Decoder-Only Transformer AI Backend</p>
          </div>
        </div>

        {/* System Health & Provider Selector */}
        <div className="flex items-center space-x-4">
          <div className="hidden md:flex items-center space-x-2 bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800 text-xs">
            <span className={`w-2 h-2 rounded-full ${readiness?.knowledge_engine_ready || readiness?.model_loaded ? "bg-emerald-500 animate-pulse" : "bg-amber-500"}`} />
            <span className="text-slate-300">
              {readiness?.model_loaded
                ? "Neural + KB Ready"
                : readiness?.knowledge_engine_ready
                  ? "Knowledge Engine Ready"
                  : "Initializing"}
            </span>
            <span className="text-slate-500 font-mono">(5.85M params)</span>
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

          <div className="hidden md:block bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs text-slate-400 space-y-2 mt-4">
            <div className="flex items-center justify-between">
              <span>Architecture</span>
              <span className="text-slate-200 font-mono">Decoder-Only</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Normalization</span>
              <span className="text-slate-200 font-mono">Pre-Norm LayerNorm</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Attention</span>
              <span className="text-slate-200 font-mono">Multi-Head Causal</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Activation</span>
              <span className="text-slate-200 font-mono">GELU FFN</span>
            </div>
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
                        <span>Provider: <strong className="text-slate-400">{msg.provider || "brainstine"}</strong></span>
                        {msg.latency && <span>Latency: <strong className="text-slate-400">{msg.latency}ms</strong></span>}
                        {msg.normalizedQuery && msg.originalQuery && msg.normalizedQuery !== msg.originalQuery && (
                          <span>Interpreted as: <strong className="text-slate-400">{msg.normalizedQuery}</strong></span>
                        )}
                      </div>
                    )}
                  </div>
                ))}
                {loading && (
                  <div className="flex items-center space-x-2 text-slate-400 text-sm py-2">
                    <RefreshCw className="w-4 h-4 animate-spin text-blue-500" />
                    <span>Brainstine is generating response...</span>
                  </div>
                )}
              </div>

              {/* Chat Input */}
              <div className="bg-slate-900 border-t border-slate-800 p-4">
                <form onSubmit={handleSendMessage} className="max-w-4xl mx-auto flex items-center space-x-3">
                  <input
                    type="text"
                    value={inputPrompt}
                    onChange={(e) => setInputPrompt(e.target.value)}
                    placeholder="Ask Brainstine anything (science, coding, reasoning, explanations)..."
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
              <p className="text-slate-400 text-sm mb-6">Interactive educational explanations and step-by-step tutoring powered by Brainstine.</p>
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
            <div className="flex-1 p-8 overflow-y-auto max-w-4xl mx-auto w-full space-y-6">
              <div>
                <h2 className="text-2xl font-bold text-white mb-2">Model Inspector & Architecture</h2>
                <p className="text-slate-400 text-sm">Deep inspection of Brainstine's independent Transformer architecture and training metrics.</p>
              </div>

              {modelInfo && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                    <h3 className="text-lg font-semibold text-white flex items-center space-x-2">
                      <Cpu className="w-5 h-5 text-blue-500" />
                      <span>Architecture Spec</span>
                    </h3>
                    <div className="space-y-2 text-sm text-slate-300">
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">Normalization</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.normalization}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">Attention</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.attention}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">FFN</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.ffn}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">Vocabulary Size</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.vocab_size}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Context Length</span>
                        <span className="font-mono text-white">{modelInfo.architecture_spec.context_length}</span>
                      </div>
                    </div>
                  </div>

                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
                    <h3 className="text-lg font-semibold text-white flex items-center space-x-2">
                      <Database className="w-5 h-5 text-emerald-500" />
                      <span>Training Dataset & Validation</span>
                    </h3>
                    <div className="space-y-2 text-sm text-slate-300">
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">Pretraining Corpus</span>
                        <span className="text-white text-right">{modelInfo.training_status.pretraining_corpus}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">Instruction SFT</span>
                        <span className="text-white text-right">{modelInfo.training_status.instruction_sft}</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800 pb-2">
                        <span className="text-slate-500">Validation Loss</span>
                        <span className="font-mono text-white">{modelInfo.training_status.best_val_loss}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Perplexity</span>
                        <span className="font-mono text-white">{modelInfo.training_status.best_perplexity}</span>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

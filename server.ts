import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import fs from "fs";
import os from "os";
import { fileURLToPath } from "url";
import { spawn, execFile, ChildProcess } from "child_process";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  const knowledgeDbPath = process.env.BRAINSTINE_KNOWLEDGE_DB
    ? path.resolve(process.env.BRAINSTINE_KNOWLEDGE_DB)
    : path.join(__dirname, "data", "brainstine_knowledge.db");

  const pythonBin = fs.existsSync("/tmp/brainstine_venv/bin/python")
    ? "/tmp/brainstine_venv/bin/python"
    : (fs.existsSync("/usr/bin/python3") ? "/usr/bin/python3" : "python3");

  const runKnowledgeCli = (args: string[]): Promise<any> =>
    new Promise((resolve, reject) => {
      execFile(
        pythonBin,
        ["-m", "brainstine.knowledge_cli", "--db", knowledgeDbPath, ...args],
        { cwd: __dirname, maxBuffer: 4 * 1024 * 1024 },
        (err, stdout, stderr) => {
          if (err) {
            return reject(new Error((stderr || err.message || "Knowledge CLI failed").trim()));
          }
          try {
            resolve(JSON.parse(stdout));
          } catch {
            reject(new Error("Invalid JSON output from Brainstine knowledge CLI."));
          }
        }
      );
    });

  const runIntelligenceCli = (taskType: "summarizer" | "quiz", text: string): Promise<any> =>
    new Promise((resolve, reject) => {
      const pyScript =
        taskType === "summarizer"
          ? "import json,sys; from brainstine.intelligence import summarize_document; t=sys.stdin.read().strip(); r=summarize_document(t, max_sentences=3); print(json.dumps({'text': r.summary, 'answer_mode': 'extractive_summarizer', 'quality': r.quality.to_dict()}))"
          : "import json,sys; from brainstine.intelligence import generate_quiz; t=sys.stdin.read().strip(); r=generate_quiz(t, num_questions=3, num_choices=4); out='\\n\\n'.join(f'Q{i}: {q.question}\\n'+'\\n'.join(f'  {chr(65+j)}) {o}' for j,o in enumerate(q.options))+f'\\nAnswer: {chr(65+q.correct_index)}\\nExplanation: {q.explanation}' for i,q in enumerate(r.questions,1)); print(json.dumps({'text': out or 'Insufficient source text to generate grounded quiz questions.', 'answer_mode': 'grounded_quiz_generator', 'quality': r.quality.to_dict()}))";
      const proc = execFile(
        pythonBin,
        ["-c", pyScript],
        { cwd: __dirname, maxBuffer: 4 * 1024 * 1024 },
        (err, stdout, stderr) => {
          if (err) {
            return reject(new Error((stderr || err.message || "Intelligence task failed").trim()));
          }
          try {
            resolve(JSON.parse(stdout));
          } catch {
            reject(new Error("Invalid JSON output from Brainstine intelligence engine."));
          }
        }
      );
      proc.stdin?.write(text);
      proc.stdin?.end();
    });

  let pythonServerProcess: ChildProcess | null = null;
  let pythonServerReady = false;

  const fetchPythonServer = async (urlPath: string, init?: RequestInit): Promise<Response | null> => {
    if (!pythonServerProcess || !pythonServerReady) {
      return null;
    }
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 5000);
      try {
        return await fetch(`http://127.0.0.1:3001${urlPath}`, {
          ...init,
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timeout);
      }
    } catch {
      return null;
    }
  };
  try {
    const ckptPath = path.join(__dirname, "artifacts", "checkpoints", "brainstine_best_phase7.pt");

    if (fs.existsSync(ckptPath)) {
      console.log(`Spawning Brainstine Python deployment server using ${pythonBin} from ${ckptPath}...`);
      pythonServerProcess = spawn(pythonBin, [
        "-m", "brainstine.train_cli", "serve",
        "--checkpoint", ckptPath,
        "--knowledge-db", knowledgeDbPath,
        "--port", "3001",
        "--host", "127.0.0.1",
        "--device", "cpu"
      ], { stdio: ["ignore", "pipe", "pipe"] });

      pythonServerProcess.on("error", (err) => {
        console.warn("[Brainstine Engine] Spawn error handled:", err.message);
        pythonServerReady = false;
        pythonServerProcess = null;
      });

      pythonServerProcess.on("exit", (code, signal) => {
        console.log(`[Brainstine Engine] Process exited with code ${code}, signal ${signal}`);
        pythonServerReady = false;
        pythonServerProcess = null;
      });

      pythonServerProcess.stdout?.on("data", (data) => {
        const msg = data.toString().trim();
        if (msg.includes("listening on")) {
          pythonServerReady = true;
        }
        console.log(`[Brainstine Engine]: ${msg}`);
      });
      pythonServerProcess.stderr?.on("data", (data) => {
        const msg = data.toString().trim();
        if (msg.includes("listening on")) {
          pythonServerReady = true;
        }
        console.error(`[Brainstine Engine Log]: ${msg}`);
      });
    } else {
      console.info(
        `[Brainstine Engine] No neural checkpoint at ${ckptPath}. Serving via local pure-Python Internal Knowledge Engine (${knowledgeDbPath}).`
      );
    }
  } catch (err) {
    console.error("Failed to spawn Python inference server:", err);
  }

  const cleanup = () => {
    if (pythonServerProcess) {
      try {
        pythonServerProcess.kill();
      } catch (e) {
        // ignore
      }
      pythonServerProcess = null;
    }
  };

  process.on("exit", cleanup);
  process.on("SIGINT", () => { cleanup(); process.exit(0); });
  process.on("SIGTERM", () => { cleanup(); process.exit(0); });

  // Model Provider Management & Backend Bridge
  app.get("/api/health", (req, res) => {
    res.json({
      status: "healthy",
      service: "brainstine-model-lab-backend",
      version: "0.6.0",
      timestamp_utc: new Date().toISOString(),
    });
  });

  app.get("/api/readiness", async (req, res) => {
    const pyResp = await fetchPythonServer("/readiness");
    if (pyResp && pyResp.ok) {
      return res.json(await pyResp.json());
    }
    const kbExists = fs.existsSync(knowledgeDbPath);
    res.json({
      status: kbExists ? "ready" : "degraded",
      model_loaded: false,
      neural_checkpoint_online: false,
      knowledge_engine_ready: kbExists,
      knowledge_db: knowledgeDbPath,
      provider: "brainstine-internal-knowledge-engine",
      parameter_count: 5853184,
      vocab_size: 4096,
      checkpoint: null,
      architecture: "pre_norm_layernorm + sinusoidal/learned + mha + gelu",
      note: "Neural checkpoint server is not running; serving grounded answers via Brainstine's local SQLite FTS5/BM25 + TF-IDF Knowledge Engine.",
    });
  });

  app.get("/api/providers", (req, res) => {
    res.json({
      providers: [
        {
          id: "brainstine",
          name: "Brainstine Independent Transformer (v0.6.0)",
          description: "Independently developed decoder-only Transformer trained strictly from randomly initialized weights. Zero external pretrained weights.",
          is_default: true,
          capabilities: ["chat", "tutor", "summarizer", "quiz", "reasoning"],
        },
        {
          id: "simulator",
          name: "Brainstine Local Fallback Simulator",
          description: "Rule and pattern-based educational response generator for offline development.",
          is_default: false,
          capabilities: ["chat", "tutor", "summarizer", "quiz"],
        },
        {
          id: "gemini",
          name: "Gemini API (Optional External Provider)",
          description: "Optional external LLM provider configured via server environment API key.",
          is_default: false,
          capabilities: ["chat", "tutor", "summarizer", "quiz"],
        },
      ],
    });
  });

  app.get("/api/model/info", (req, res) => {
    res.json({
      model_name: "Brainstine Decoder Transformer",
      version: "0.6.0",
      architecture_spec: {
        normalization: "Pre-Norm LayerNorm",
        attention: "Multi-Head Causal Self-Attention",
        ffn: "GELU Feed-Forward Network",
        positional_encoding: "Learned / Sinusoidal",
        vocab_size: 4096,
        context_length: 256,
        layers: 6,
        heads: 8,
        d_model: 256,
      },
      training_status: {
        pretraining_corpus: "224 CC0-1.0 general-educational documents (20,502 tokens)",
        instruction_sft: "72 train / 26 held-out validation conversations (0 leakage)",
        best_val_loss: 6.0102,
        best_perplexity: 407.56,
      },
    });
  });

  app.post("/api/generate", async (req, res) => {
    const { prompt, system_prompt, provider = "brainstine", max_new_tokens = 32, temperature = 0.7, top_p = 0.9, top_k = 40 } = req.body || {};

    if (!prompt || typeof prompt !== "string" || !prompt.trim()) {
      return res.status(400).json({ error: "Missing or invalid prompt in request body." });
    }

    if (provider === "gemini") {
      const apiKey = process.env.GEMINI_API_KEY || process.env.VITE_GEMINI_API_KEY;
      if (!apiKey) {
        return res.status(400).json({ error: "Gemini API provider selected but GEMINI_API_KEY is not configured in server environment." });
      }
    }

    if (provider === "brainstine") {
      const startedAt = Date.now();
      const taskType = typeof req.body?.task_type === "string" ? req.body.task_type : "chat";

      // 1. Use live neural Transformer server if it is actually running and ready.
      const pyResp = await fetchPythonServer("/v1/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          system_prompt,
          max_new_tokens: Number(max_new_tokens),
          temperature: Number(temperature),
          top_k: Number(top_k),
          top_p: Number(top_p),
        }),
      });
      if (pyResp) {
        if (pyResp.ok) {
          const pyData = await pyResp.json();
          return res.json({
            status: "success",
            provider: "brainstine",
            model: "brainstine-decoder-transformer-v0.6.0",
            neural_checkpoint_online: true,
            ...pyData,
          });
        }
        const errData = await pyResp.json().catch(() => ({}));
        return res.status(pyResp.status).json({
          status: "error",
          provider: "brainstine",
          error: errData.error || `Brainstine inference server responded with status ${pyResp.status}`,
        });
      }

      // 2. When no neural checkpoint server is attached, serve honestly via the local pure-Python engine.
      try {
        if (taskType === "summarizer" || taskType === "quiz") {
          const intel = await runIntelligenceCli(taskType, prompt.trim());
          return res.json({
            status: "success",
            provider: "brainstine",
            model: "brainstine-local-intelligence-v2.0",
            neural_checkpoint_online: false,
            model_used: false,
            latency_ms: Date.now() - startedAt,
            reply: intel.text,
            ...intel,
          });
        }

        const kbResult = await runKnowledgeCli(["ask", "--question", prompt.trim()]);
        const isVisual = Boolean(kbResult?.visual_plan);
        const textOut = isVisual
          ? `${kbResult.visual_plan.honest_disclosure}\n\nPrepared instruction:\n${kbResult.visual_plan.structured_prompt}`
          : String(kbResult.task_formatted_answer || kbResult.answer || "No grounded evidence found.");

        return res.json({
          status: "success",
          provider: "brainstine",
          model: "brainstine-knowledge-engine-v2.0",
          neural_checkpoint_online: false,
          model_used: false,
          answer_mode: isVisual ? "visual_plan_no_backend" : kbResult.answer_mode,
          evidence_status: kbResult.evidence_status || null,
          sources: kbResult.sources || [],
          routing: kbResult.routing || null,
          latency_ms: Date.now() - startedAt,
          text: textOut,
          reply: textOut,
        });
      } catch (err: any) {
        return res.status(500).json({
          status: "error",
          provider: "brainstine",
          error: `Local Brainstine engine error: ${err.message}`,
        });
      }
    }

    // Only if provider === 'simulator' was explicitly selected
    return res.status(400).json({
      status: "error",
      provider: provider,
      error: `Unsupported provider ${provider}. Select 'brainstine' for the independent Transformer model.`,
    });
  });

  // ---------------------------------------------------------------------------
  // Internal Knowledge Engine Bridge (Local SQLite + FTS5/BM25 + TF-IDF)
  // ---------------------------------------------------------------------------
  app.get("/api/knowledge/stats", async (_req, res) => {
    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/stats");
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());
      const data = await runKnowledgeCli(["stats"]);
      return res.json(data);
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.get("/api/knowledge/health", async (_req, res) => {
    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/health");
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());
      const data = await runKnowledgeCli(["check"]);
      return res.json(data);
    } catch (err: any) {
      return res.status(500).json({ ok: false, error: err.message });
    }
  });

  app.get("/api/knowledge/documents", async (req, res) => {
    try {
      const subject = typeof req.query.subject === "string" ? req.query.subject.trim() : "";
      const limit = Math.min(Math.max(Number(req.query.limit || 100), 1), 500);
      const args = ["list", "--limit", String(limit)];
      if (subject) args.push("--subject", subject);
      const data = await runKnowledgeCli(args);
      return res.json(data);
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.post("/api/knowledge/search", async (req, res) => {
    const { query, top_k = 5, subject, doc_ids, use_tfidf = true } = req.body || {};
    if (!query || typeof query !== "string" || !query.trim()) {
      return res.status(400).json({ error: "Missing or empty 'query'." });
    }
    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k, subject, doc_ids, use_tfidf }),
      });
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());

      const args = ["search", "--query", query.trim(), "--top-k", String(Math.min(Math.max(Number(top_k) || 5, 1), 50))];
      if (typeof subject === "string" && subject.trim()) args.push("--subject", subject.trim());
      if (Array.isArray(doc_ids)) {
        for (const id of doc_ids) {
          if (typeof id === "string" && /^[A-Za-z0-9_.:#-]+$/.test(id)) {
            args.push("--doc-id", id);
          }
        }
      }
      if (!use_tfidf) args.push("--no-tfidf");
      return res.json(await runKnowledgeCli(args));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.post("/api/knowledge/ask", async (req, res) => {
    const { question, top_k = 4, subject, doc_ids, use_tfidf = true, use_model = true } = req.body || {};
    if (!question || typeof question !== "string" || !question.trim()) {
      return res.status(400).json({ error: "Missing or empty 'question'." });
    }
    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k, subject, doc_ids, use_tfidf, use_model }),
      });
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());

      const args = ["ask", "--question", question.trim(), "--top-k", String(Math.min(Math.max(Number(top_k) || 4, 1), 20))];
      if (typeof subject === "string" && subject.trim()) args.push("--subject", subject.trim());
      if (Array.isArray(doc_ids)) {
        for (const id of doc_ids) {
          if (typeof id === "string" && /^[A-Za-z0-9_.:#-]+$/.test(id)) {
            args.push("--doc-id", id);
          }
        }
      }
      if (!use_tfidf) args.push("--no-tfidf");
      return res.json(await runKnowledgeCli(args));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.delete("/api/knowledge/documents/:docId", async (req, res) => {
    const docId = String(req.params.docId || "").trim();
    if (!docId || !/^[A-Za-z0-9_.:#-]+$/.test(docId)) {
      return res.status(400).json({ error: "Invalid document ID." });
    }
    try {
      const data = await runKnowledgeCli(["delete", docId]);
      return res.json(data);
    } catch (err: any) {
      return res.status(404).json({ error: err.message });
    }
  });

  app.post("/api/knowledge/ingest", async (req, res) => {
    const {
      text,
      title = "",
      source_name = "user_upload",
      license,
      attribution,
      subject,
      topic,
      source_url = "file://web-ingest",
    } = req.body || {};

    if (!text || typeof text !== "string" || !text.trim()) {
      return res.status(400).json({ error: "Missing or empty 'text'." });
    }
    if (!license || typeof license !== "string" || !license.trim()) {
      return res.status(400).json({ error: "Missing required 'license' metadata." });
    }
    if (!attribution || typeof attribution !== "string" || !attribution.trim()) {
      return res.status(400).json({ error: "Missing required 'attribution' metadata." });
    }

    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, title, source_name, license, attribution, subject, topic, source_url }),
      });
      if (pyResp) {
        const body = await pyResp.json().catch(() => ({}));
        return res.status(pyResp.status).json(body);
      }

      const tmpFile = path.join(os.tmpdir(), `brainstine_ingest_${Date.now()}_${Math.random().toString(36).slice(2)}.json`);
      try {
        fs.writeFileSync(
          tmpFile,
          JSON.stringify([{ text, title, subject, topic, license, attribution, source_url }]),
          "utf-8"
        );
        const args = [
          "ingest",
          "--input", tmpFile,
          "--source-name", String(source_name).trim(),
          "--license", license.trim(),
          "--attribution", attribution.trim(),
          "--url", String(source_url),
        ];
        if (typeof subject === "string" && subject.trim()) args.push("--subject", subject.trim());
        if (typeof topic === "string" && topic.trim()) args.push("--topic", topic.trim());
        const data = await runKnowledgeCli(args);
        return res.status(data.documents_added > 0 ? 201 : 200).json(data);
      } finally {
        try {
          if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);
        } catch {
          // ignore cleanup failure
        }
      }
    } catch (err: any) {
      return res.status(400).json({ error: err.message });
    }
  });

  app.get("/api/knowledge/categories", async (_req, res) => {
    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/categories");
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());
      return res.json(await runKnowledgeCli(["categories"]));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.get("/api/knowledge/coverage", async (_req, res) => {
    try {
      const pyResp = await fetchPythonServer("/v1/knowledge/coverage");
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());
      return res.json(await runKnowledgeCli(["coverage"]));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.get("/api/knowledge/entities", async (req, res) => {
    try {
      const name = typeof req.query.name === "string" ? req.query.name.trim() : "";
      const limit = Math.min(Math.max(Number(req.query.limit || 30), 1), 100);
      const args = ["entities", "--limit", String(limit)];
      if (name) args.push("--name", name);
      return res.json(await runKnowledgeCli(args));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.get("/api/knowledge/related", async (req, res) => {
    const topic = typeof req.query.topic === "string" ? req.query.topic.trim() : "";
    if (!topic) return res.status(400).json({ error: "Missing 'topic' query parameter." });
    try {
      const limit = Math.min(Math.max(Number(req.query.limit || 10), 1), 50);
      return res.json(await runKnowledgeCli(["related", "--topic", topic, "--limit", String(limit)]));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.post("/api/route", async (req, res) => {
    const { request, prompt, has_context = false } = req.body || {};
    const text = String(request || prompt || "").trim();
    if (!text) return res.status(400).json({ error: "Missing or empty 'request'." });
    try {
      const pyResp = await fetchPythonServer("/v1/route", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request: text, has_context: Boolean(has_context) }),
      });
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());
      const args = ["route", "--request", text];
      if (has_context) args.push("--has-context");
      return res.json(await runKnowledgeCli(args));
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  app.post("/api/visual/plan", async (req, res) => {
    const { request, prompt, modality = "image", operation = "generation" } = req.body || {};
    const text = String(request || prompt || "").trim();
    if (!text) return res.status(400).json({ error: "Missing or empty 'request'." });
    const safeMod = modality === "video" ? "video" : "image";
    const safeOp = operation === "understanding" ? "understanding" : "generation";
    try {
      const pyResp = await fetchPythonServer("/v1/visual/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request: text, modality: safeMod, operation: safeOp }),
      });
      if (pyResp && pyResp.ok) return res.json(await pyResp.json());
      return res.json(
        await runKnowledgeCli(["visual-plan", "--request", text, "--modality", safeMod, "--operation", safeOp])
      );
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    }
  });

  // Vite middleware for development frontend
  const vite = await createViteServer({
    server: { middlewareMode: true },
    appType: "spa",
  });

  app.use(vite.middlewares);

  const port = Number(process.env.PORT || 3000);
  app.listen(port, "0.0.0.0", () => {
    console.log(`Brainstine Model Lab server running at http://0.0.0.0:${port}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});

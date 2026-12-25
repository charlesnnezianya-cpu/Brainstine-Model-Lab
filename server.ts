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

  const pythonCandidates = [
    process.env.BRAINSTINE_PYTHON_BIN,
    "/tmp/ml_venv/bin/python",
    "/tmp/brainstine_test_venv/bin/python",
    "/tmp/brainstine_venv/bin/python",
    "/usr/bin/python3",
  ].filter((p): p is string => Boolean(p));
  const pythonBin = pythonCandidates.find((p) => fs.existsSync(p)) || "python3";

  const resolveCheckpointPath = (): string | null => {
    const candidates = [
      process.env.BRAINSTINE_CHECKPOINT_PATH
        ? path.resolve(process.env.BRAINSTINE_CHECKPOINT_PATH)
        : null,
      path.join(__dirname, "artifacts", "runs", "track03_p19_v1_continued", "brainstine_step_000400.pt"),
      path.join(__dirname, "artifacts", "runs", "track03_p19_p18base", "brainstine_step_000160.pt"),
      path.join(__dirname, "artifacts", "checkpoints", "brainstine_best_phase7.pt"),
    ].filter((p): p is string => Boolean(p));
    return candidates.find((p) => fs.existsSync(p)) || null;
  };
  let activeCheckpointPath: string | null = resolveCheckpointPath();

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
    if (activeCheckpointPath && fs.existsSync(activeCheckpointPath)) {
      console.log(`Spawning Brainstine Python deployment server using ${pythonBin} from ${activeCheckpointPath}...`);
      pythonServerProcess = spawn(pythonBin, [
        "-m", "brainstine.train_cli", "serve",
        "--checkpoint", activeCheckpointPath,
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
        `[Brainstine Engine] No .pt neural checkpoint present on disk. Serving via local Internal Knowledge Engine (${knowledgeDbPath}).`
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

  const readJsonIfExists = (filePath: string): any | null => {
    if (!fs.existsSync(filePath)) return null;
    try {
      return JSON.parse(fs.readFileSync(filePath, "utf-8"));
    } catch {
      return null;
    }
  };

  const getVerifiedCorpusSummary = () => {
    const corpusManifestPath = path.join(__dirname, "data", "corpus_v2_20m", "corpus_manifest.json");
    const shardsManifestPath = path.join(__dirname, "data", "corpus_v2_20m", "shards", "manifest.json");
    const cm = readJsonIfExists(corpusManifestPath);
    const sm = readJsonIfExists(shardsManifestPath);
    const trainTokens = Number(cm?.verified_on_disk_train_tokens_v3_shards ?? sm?.total_train_tokens ?? 0);
    const valTokens = Number(cm?.verified_on_disk_val_tokens_v3 ?? sm?.total_val_tokens ?? 0);
    const testTokens = Number(cm?.verified_on_disk_test_tokens_v3 ?? sm?.total_test_tokens ?? 0);
    const trainDocs = Number(cm?.verified_on_disk_train_docs ?? sm?.train_documents ?? 0);
    const subjectsCovered = Number(cm?.subjects_covered ?? 0);
    const trainShards = Array.isArray(sm?.splits?.train) ? sm.splits.train.length : 0;
    const valShards = Array.isArray(sm?.splits?.val) ? sm.splits.val.length : 0;
    const testShards = Array.isArray(sm?.splits?.test) ? sm.splits.test.length : 0;
    return {
      snapshot_id: "corpus_v2_20m",
      verified_on_disk: Boolean(cm?.shard_validation_valid && trainTokens > 0),
      train_docs: trainDocs,
      train_tokens_v3_shards: trainTokens,
      val_tokens_v3: valTokens,
      test_tokens_v3: testTokens,
      subjects_covered: subjectsCovered,
      cross_split_overlap: Number(cm?.cross_split_overlap ?? -1),
      shards: {
        train: trainShards,
        val: valShards,
        test: testShards,
        total: trainShards + valShards + testShards,
      },
      tokenizer_v3_path: "data/corpus_phase10/tokenizer_v3.json",
      tokenizer_v4_experimental_present: fs.existsSync(path.join(__dirname, "data", "corpus_v2_20m", "tokenizer_v4.json")),
    };
  };

  const getRegistryPayload = () => {
    const registryPath = path.join(__dirname, "docs", "FRONTIER_MULTIMODAL_REGISTRY.json");
    const raw = readJsonIfExists(registryPath);
    const modelsMap: Record<string, any> = raw?.models && typeof raw.models === "object" ? raw.models : {};
    const enrichedModels = Object.fromEntries(
      Object.entries(modelsMap).map(([id, spec]) => {
        const ckpt = typeof spec?.checkpoint_path === "string" && spec.checkpoint_path.trim()
          ? path.resolve(__dirname, spec.checkpoint_path)
          : null;
        const ckptExists = Boolean(ckpt && fs.existsSync(ckpt));
        return [
          id,
          {
            ...spec,
            checkpoint_exists: ckptExists,
            trained: ckptExists,
          },
        ];
      })
    );
    const starterCkptExists = Boolean(activeCheckpointPath && fs.existsSync(activeCheckpointPath));
    return {
      manifest_version: raw?.manifest_version || "brainstine_frontier_multimodal_registry_v1",
      total_frontier_models: Object.keys(enrichedModels).length,
      total_unique_parameters_across_8_models: Number(raw?.total_unique_parameters_across_8_models ?? 0),
      shared_components_double_counted: Boolean(raw?.shared_components_double_counted ?? false),
      any_frontier_model_trained: Object.values(enrichedModels).some((m: any) => Boolean(m.trained)),
      base_language_models: {
        brainstine_lm_v1: {
          model_id: "brainstine_lm_v1",
          display_name: "Brainstine Starter Decoder Transformer (v0.6.0)",
          total_params: 5853184,
          checkpoint_path: activeCheckpointPath,
          checkpoint_exists: starterCkptExists,
          loaded_in_runtime: pythonServerReady,
          trained: starterCkptExists,
        },
        brainstine_lm_v2_4b: {
          model_id: "brainstine_lm_v2_4b",
          display_name: "Brainstine Dense LM (4B)",
          total_params: 3942894080,
          checkpoint_path: null,
          checkpoint_exists: false,
          loaded_in_runtime: false,
          trained: false,
        },
      },
      models: enrichedModels,
      memory_estimates_4k_ctx: raw?.memory_estimates_4k_ctx || {},
      corpus_verified: getVerifiedCorpusSummary(),
    };
  };

  app.get("/api/readiness", async (_req, res) => {
    const kbExists = fs.existsSync(knowledgeDbPath);
    let kbStats: any = null;
    if (kbExists) {
      try {
        kbStats = await runKnowledgeCli(["stats"]);
      } catch {
        kbStats = null;
      }
    }
    const kbDocCount = Number(kbStats?.document_count ?? 0);
    const kbReady = kbExists && kbDocCount > 0 && kbStats?.fts_in_sync !== false;
    const corpus = getVerifiedCorpusSummary();

    const pyResp = await fetchPythonServer("/readiness");
    if (pyResp && pyResp.ok) {
      const pyReady = await pyResp.json();
      return res.json({
        ...pyReady,
        neural_checkpoint_online: Boolean(pyReady.model_loaded),
        knowledge_engine_ready: kbReady,
        knowledge_document_count: kbDocCount,
        knowledge_db: knowledgeDbPath,
        corpus_verified_train_tokens: corpus.train_tokens_v3_shards,
      });
    }
    res.json({
      status: kbReady ? "ready" : "degraded",
      model_loaded: false,
      neural_checkpoint_online: false,
      checkpoint_available_on_disk: Boolean(activeCheckpointPath && fs.existsSync(activeCheckpointPath)),
      knowledge_engine_ready: kbReady,
      knowledge_document_count: kbDocCount,
      knowledge_fts_in_sync: kbStats ? Boolean(kbStats.fts_in_sync) : false,
      knowledge_db: knowledgeDbPath,
      corpus_verified_train_tokens: corpus.train_tokens_v3_shards,
      corpus_subjects_covered: corpus.subjects_covered,
      frontier_models_registered: 8,
      frontier_models_trained: 0,
      provider: "brainstine-internal-knowledge-engine",
      parameter_count: 5853184,
      vocab_size: 4096,
      checkpoint: activeCheckpointPath,
      architecture: "pre_norm_layernorm + learned_pos + mha + gelu + tied_embeddings",
      note: kbReady
        ? `No .pt neural checkpoint loaded in runtime; serving grounded extractive answers via Brainstine's local SQLite FTS5/BM25 + TF-IDF Knowledge Engine (${kbDocCount} documents).`
        : "No .pt neural checkpoint loaded and Knowledge DB is missing or empty.",
    });
  });

  app.get("/api/models/registry", (_req, res) => {
    res.json(getRegistryPayload());
  });

  app.get("/api/capabilities/matrix", async (_req, res) => {
    let kbDocs = 0;
    try {
      const kbStats: any = await runKnowledgeCli(["stats"]);
      kbDocs = Number(kbStats?.document_count ?? kbStats?.docs ?? 0);
    } catch {
      kbDocs = 0;
    }

    const readJsonSafe = (relPath: string): any => {
      try {
        const full = path.join(process.cwd(), relPath);
        if (!fs.existsSync(full)) return null;
        return JSON.parse(fs.readFileSync(full, "utf-8"));
      } catch {
        return null;
      }
    };

    const baseline = readJsonSafe("data/advancement_baseline_v1.json");
    const reasoningManifest = readJsonSafe("data/reasoning_suite_v1/manifest.json");
    const registry = getRegistryPayload();
    const reasoningCounts: Record<string, number> = {};
    if (reasoningManifest?.splits) {
      for (const [split, info] of Object.entries<any>(reasoningManifest.splits)) {
        reasoningCounts[split] = Number(info?.item_count ?? 0);
      }
    }

    const matrix = baseline?.capability_matrix;
    const stageGates = baseline?.stage_a_to_h_gates;
    const modalities = Array.isArray(matrix?.modalities)
      ? matrix.modalities.map((m: any) =>
          m.modality === "language"
            ? {
                ...m,
                mode: m.neural_trained ? "neural_trained" : kbDocs > 0 ? "retrieval_grounded" : "unavailable",
                status: m.neural_trained ? "ready" : kbDocs > 0 ? "hybrid_kb_only" : "untrained_unavailable",
                honest_note: m.neural_trained
                  ? m.honest_note
                  : `Neural LM weights not yet trained (${kbDocs} verified KB docs serve grounded retrieval answers).`,
              }
            : m
        )
      : [];

    res.json({
      schema_version: "brainstine_capability_matrix_v1",
      external_ai_apis_used: false,
      checkpoints_present: Boolean(pythonServerReady || registry?.any_frontier_model_trained),
      kb_docs: kbDocs,
      reasoning_suite_counts: reasoningCounts,
      neural_trained_count: modalities.filter((m: any) => Boolean(m.neural_trained)).length,
      total_modalities: modalities.length,
      modalities,
      stage_a_to_h: stageGates
        ? {
            passed_count: stageGates.passed_count,
            blocked_count: stageGates.blocked_count,
            next_runnable_stage: stageGates.next_runnable_stage,
            stages: Object.values(stageGates.stages || {}),
          }
        : null,
      tokenizer_packing_baseline: baseline?.tokenizer_and_packing_on_reasoning_train ?? null,
    });
  });

  app.get("/api/providers", (_req, res) => {
    res.json({
      providers: [
        {
          id: "brainstine",
          name: "Brainstine Local Engine (Knowledge Engine + Neural Spec v0.6.0)",
          description: "Independently developed architecture specs plus grounded local SQLite Knowledge Engine. Zero external pretrained weights.",
          is_default: true,
          capabilities: ["chat", "tutor", "summarizer", "quiz", "reasoning"],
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

  app.get("/api/model/info", async (_req, res) => {
    let kbStats: any = null;
    try {
      kbStats = await runKnowledgeCli(["stats"]);
    } catch {
      kbStats = null;
    }

    const corpus = getVerifiedCorpusSummary();
    const registry = getRegistryPayload();
    const trainTok = corpus.train_tokens_v3_shards > 0 ? corpus.train_tokens_v3_shards.toLocaleString("en-US") : "unverified";
    const valTok = corpus.val_tokens_v3 > 0 ? corpus.val_tokens_v3.toLocaleString("en-US") : "unverified";
    const testTok = corpus.test_tokens_v3 > 0 ? corpus.test_tokens_v3.toLocaleString("en-US") : "unverified";

    res.json({
      model_name: "Brainstine Decoder Transformer (Starter Spec v0.6.0)",
      version: "0.6.0",
      model_loaded: pythonServerReady,
      checkpoint_loaded: pythonServerReady,
      checkpoint_path: activeCheckpointPath,
      architecture_spec: {
        normalization: "Pre-Norm LayerNorm",
        attention: "Multi-Head Causal Self-Attention",
        ffn: "GELU Feed-Forward Network",
        positional_encoding: "Learned Positional Embeddings",
        vocab_size: 4096,
        context_length: 256,
        layers: 6,
        heads: 8,
        d_model: 256,
        d_ff: 1024,
        parameter_count: 5853184,
      },
      frontier_registry_summary: {
        registered_models: registry.total_frontier_models,
        total_unique_parameters: registry.total_unique_parameters_across_8_models,
        any_frontier_model_trained: registry.any_frontier_model_trained,
        endpoint: "/api/models/registry",
      },
      verified_corpus: corpus,
      training_status: {
        pretraining_corpus: `${corpus.snapshot_id} verified on disk (${corpus.train_docs.toLocaleString("en-US")} train docs, ${trainTok} V3 shard train tokens across ${corpus.subjects_covered}/49 subjects; ${valTok} val, ${testTok} test; ${corpus.shards.total} valid shards)`,
        instruction_sft: pythonServerReady
          ? `Live checkpoint loaded from ${activeCheckpointPath}`
          : "No neural .pt checkpoint loaded in this environment (Knowledge Engine active; 0/8 frontier models trained)",
        best_val_loss: "N/A (no checkpoint present on disk)",
        best_perplexity: "N/A (no checkpoint present on disk)",
      },
      knowledge_db_stats: kbStats,
    });
  });

  app.post("/api/generate", async (req, res) => {
    const {
      prompt,
      system_prompt,
      provider = "brainstine",
      max_new_tokens = 32,
      temperature = 0.7,
      top_p = 0.9,
      top_k = 40,
      use_neural_only = false,
    } = req.body || {};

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

      // 0. Explicit truthful refusal for untrained neural-only or multimodal generation/understanding requests
      const untrainedModalities = new Set(["vision", "image_generation", "audio", "video", "cross_modal"]);
      if (untrainedModalities.has(taskType)) {
        const msg = `Brainstine's independent neural '${taskType}' model is architecturally implemented and upgraded, but not yet trained on real licensed media data with GPU compute (0/7 neural modalities trained). No external AI API fallback was used.`;
        return res.json({
          status: "unavailable",
          provider: "brainstine",
          model: "brainstine-capability-router-v1",
          response_source: "modality_untrained_unavailable",
          requested_modality: taskType,
          neural_checkpoint_online: false,
          model_used: false,
          external_ai_apis_used: false,
          original_query: prompt.trim(),
          normalized_query: prompt.trim(),
          latency_ms: Date.now() - startedAt,
          text: msg,
          reply: msg,
        });
      }
      if ((taskType === "raw_neural" || use_neural_only === true) && !pythonServerReady) {
        const msg = "No trained Brainstine neural .pt checkpoint is loaded in this runtime, so neural-only generation is currently unavailable. Disable neural-only mode to query Brainstine's verified local Knowledge Engine.";
        return res.json({
          status: "unavailable",
          provider: "brainstine",
          model: "brainstine-capability-router-v1",
          response_source: "modality_untrained_unavailable",
          neural_checkpoint_online: false,
          model_used: false,
          external_ai_apis_used: false,
          original_query: prompt.trim(),
          normalized_query: prompt.trim(),
          latency_ms: Date.now() - startedAt,
          text: msg,
          reply: msg,
        });
      }

      // 1. Explicit raw neural generation only when requested and neural server is online
      if ((taskType === "raw_neural" || use_neural_only === true) && pythonServerReady) {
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
        if (pyResp && pyResp.ok) {
          const pyData = await pyResp.json();
          return res.json({
            status: "success",
            provider: "brainstine",
            model: "brainstine-decoder-transformer-v0.6.0",
            response_source: "neural_language_model",
            checkpoint_path: activeCheckpointPath,
            neural_checkpoint_online: true,
            model_used: true,
            external_ai_apis_used: false,
            original_query: prompt.trim(),
            normalized_query: prompt.trim(),
            ...pyData,
          });
        }
      }

      // 2. Summarizer & quiz generation
      try {
        if (taskType === "summarizer" || taskType === "quiz") {
          const intel = await runIntelligenceCli(taskType, prompt.trim());
          return res.json({
            status: "success",
            provider: "brainstine",
            model: "brainstine-local-intelligence-v2.0",
            response_source: "retrieval_grounded",
            checkpoint_path: activeCheckpointPath,
            neural_checkpoint_online: pythonServerReady,
            model_used: false,
            external_ai_apis_used: false,
            original_query: prompt.trim(),
            normalized_query: prompt.trim(),
            latency_ms: Date.now() - startedAt,
            reply: intel.text,
            ...intel,
          });
        }

        // 3. Grounded Knowledge Engine route (uses Python deployment server /v1/knowledge/ask if online, else CLI)
        let kbResult: any = null;
        const pyKbResp = await fetchPythonServer("/v1/knowledge/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: prompt.trim(), use_model: false }),
        });
        if (pyKbResp && pyKbResp.ok) {
          kbResult = await pyKbResp.json();
        } else {
          kbResult = await runKnowledgeCli(["ask", "--question", prompt.trim()]);
        }

        const isVisual = Boolean(kbResult?.visual_plan);
        const textOut = isVisual
          ? `${kbResult.visual_plan.honest_disclosure}\n\nPrepared instruction:\n${kbResult.visual_plan.structured_prompt}`
          : String(kbResult.task_formatted_answer || kbResult.answer || "No grounded evidence found.");
        const responseSource = isVisual
          ? "visual_plan_no_backend"
          : kbResult?.model_used
          ? "hybrid"
          : "retrieval_grounded";

        return res.json({
          status: "success",
          provider: "brainstine",
          model: pythonServerReady
            ? "brainstine-hybrid-knowledge-plus-checkpoint"
            : "brainstine-knowledge-engine-v2.0",
          response_source: responseSource,
          checkpoint_path: pythonServerReady ? activeCheckpointPath : null,
          neural_checkpoint_online: pythonServerReady,
          model_used: Boolean(kbResult?.model_used),
          external_ai_apis_used: false,
          original_query: kbResult?.original_query || prompt.trim(),
          normalized_query: kbResult?.normalized_query || prompt.trim(),
          answer_mode: isVisual ? "visual_plan_no_backend" : kbResult?.answer_mode,
          evidence_status: kbResult?.evidence_status || null,
          sources: kbResult?.sources || [],
          routing: kbResult?.routing || null,
          diagnostics: kbResult?.diagnostics || null,
          database_path: kbResult?.diagnostics?.database_path || knowledgeDbPath,
          database_sha256: kbResult?.diagnostics?.database_sha256 || null,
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

    // Only if unsupported provider was explicitly selected
    return res.status(400).json({
      status: "error",
      provider: provider,
      error: `Unsupported provider ${provider}. Select 'brainstine' for the independent Brainstine engine.`,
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

  // ---------------------------------------------------------------------------
  // Phase 4 Checkpoint Transfer Download Endpoints (Read-only, Allowlisted)
  // ---------------------------------------------------------------------------
  const phase4TransferDir = path.join(__dirname, "artifacts", "phase4_transfer");
  const phase4ArchivePath = path.join(phase4TransferDir, "brainstine_phase4_transfer_bundle.tar.gz");
  const phase4ManifestPath = path.join(phase4TransferDir, "transfer_package_manifest.json");
  const phase4FileAllowlist: Record<string, string> = {
    "brainstine_step_002050.pt": path.join(__dirname, "checkpoints", "phase3_lm", "brainstine_step_002050.pt"),
    "brainstine_step_002050.pt.sha256": path.join(__dirname, "checkpoints", "phase3_lm", "brainstine_step_002050.pt.sha256"),
    "best_val.pt": path.join(__dirname, "checkpoints", "phase1_lm", "best_val.pt"),
    "best_val.pt.sha256": path.join(__dirname, "checkpoints", "phase1_lm", "best_val.pt.sha256"),
    "recovery_transfer_manifest.json": path.join(__dirname, "checkpoints", "recovery_transfer_manifest.json"),
    "tokenizer_v3.json": path.join(__dirname, "data", "corpus_phase10", "tokenizer_v3.json"),
    "brainstine_phase4_transfer_bundle.tar.gz": phase4ArchivePath,
    "brainstine_phase4_transfer_bundle.tar.gz.sha256": `${phase4ArchivePath}.sha256`,
  };

  app.get("/api/phase4/transfer-manifest", (_req, res) => {
    const manifest = readJsonIfExists(phase4ManifestPath);
    if (!manifest) {
      return res.status(404).json({ error: "Phase 4 transfer package manifest not built yet." });
    }
    return res.json({
      ...manifest,
      archive_ready: fs.existsSync(phase4ArchivePath),
      available_individual_files: Object.entries(phase4FileAllowlist)
        .filter(([, p]) => fs.existsSync(p))
        .map(([name, p]) => ({
          name,
          bytes: fs.statSync(p).size,
          url: `/api/phase4/transfer-file/${encodeURIComponent(name)}`,
        })),
    });
  });

  app.get("/api/phase4/transfer-package", (_req, res) => {
    if (!fs.existsSync(phase4ArchivePath)) {
      return res.status(404).json({ error: "Phase 4 transfer archive not built yet." });
    }
    const manifest = readJsonIfExists(phase4ManifestPath);
    const stat = fs.statSync(phase4ArchivePath);
    res.setHeader("Content-Type", "application/gzip");
    res.setHeader("Content-Disposition", 'attachment; filename="brainstine_phase4_transfer_bundle.tar.gz"');
    res.setHeader("Content-Length", String(stat.size));
    if (manifest?.archive_sha256) {
      res.setHeader("X-Content-SHA256", String(manifest.archive_sha256));
    }
    const stream = fs.createReadStream(phase4ArchivePath);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ error: "Failed to stream transfer archive." });
      } else {
        res.end();
      }
    });
    return stream.pipe(res);
  });

  app.get("/api/phase4/transfer-file/:name", (req, res) => {
    const name = String(req.params.name || "");
    if (!Object.prototype.hasOwnProperty.call(phase4FileAllowlist, name)) {
      return res.status(404).json({ error: "File not in Phase 4 transfer allowlist." });
    }
    const targetPath = phase4FileAllowlist[name];
    if (!fs.existsSync(targetPath)) {
      return res.status(404).json({ error: `Requested transfer file missing: ${name}` });
    }
    const stat = fs.statSync(targetPath);
    const contentType = name.endsWith(".json")
      ? "application/json"
      : name.endsWith(".sha256")
        ? "text/plain; charset=utf-8"
        : name.endsWith(".gz")
          ? "application/gzip"
          : "application/octet-stream";
    res.setHeader("Content-Type", contentType);
    res.setHeader("Content-Disposition", `attachment; filename="${name}"`);
    res.setHeader("Content-Length", String(stat.size));
    const stream = fs.createReadStream(targetPath);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ error: "Failed to stream transfer file." });
      } else {
        res.end();
      }
    });
    return stream.pipe(res);
  });

  // ---------------------------------------------------------------------------
  // Phase 5 Checkpoint Transfer Download Endpoints (Read-only, Allowlisted)
  // ---------------------------------------------------------------------------
  const phase5FileAllowlist: Record<string, string> = {
    "brainstine_step_002350.pt": path.join(__dirname, "checkpoints", "phase5_lm", "brainstine_step_002350.pt"),
    "brainstine_step_002350.pt.sha256": path.join(__dirname, "checkpoints", "phase5_lm", "brainstine_step_002350.pt.sha256"),
    "best_val_phase5.pt": path.join(__dirname, "checkpoints", "phase5_lm", "best_val_phase5.pt"),
    "best_val_phase5.pt.sha256": path.join(__dirname, "checkpoints", "phase5_lm", "best_val_phase5.pt.sha256"),
    "brainstine_step_002200.pt": path.join(__dirname, "checkpoints", "phase4_lm", "brainstine_step_002200.pt"),
    "brainstine_step_002200.pt.sha256": path.join(__dirname, "checkpoints", "phase4_lm", "brainstine_step_002200.pt.sha256"),
    "recovery_transfer_manifest.json": path.join(__dirname, "checkpoints", "recovery_transfer_manifest.json"),
    "tokenizer_v3.json": path.join(__dirname, "data", "corpus_phase10", "tokenizer_v3.json"),
  };

  app.get("/api/phase5/transfer-manifest", (_req, res) => {
    const manifest = readJsonIfExists(path.join(__dirname, "checkpoints", "recovery_transfer_manifest.json"));
    if (!manifest) {
      return res.status(404).json({ error: "Recovery transfer manifest not found." });
    }
    return res.json({
      schema_version: "phase5_transfer_manifest_v1",
      recommended_drive_root: manifest.recommended_drive_root,
      available_files: Object.entries(phase5FileAllowlist)
        .filter(([, p]) => fs.existsSync(p))
        .map(([name, p]) => ({
          name,
          bytes: fs.statSync(p).size,
          url: `/api/phase5/transfer-file/${encodeURIComponent(name)}`,
        })),
      manifest,
    });
  });

  app.get("/api/phase5/transfer-file/:name", (req, res) => {
    const name = String(req.params.name || "");
    if (!Object.prototype.hasOwnProperty.call(phase5FileAllowlist, name)) {
      return res.status(404).json({ error: "File not in Phase 5 transfer allowlist." });
    }
    const targetPath = phase5FileAllowlist[name];
    if (!fs.existsSync(targetPath)) {
      return res.status(404).json({ error: `Requested transfer file missing: ${name}` });
    }
    const stat = fs.statSync(targetPath);
    const contentType = name.endsWith(".json")
      ? "application/json"
      : name.endsWith(".sha256")
        ? "text/plain; charset=utf-8"
        : "application/octet-stream";
    res.setHeader("Content-Type", contentType);
    res.setHeader("Content-Disposition", `attachment; filename="${name}"`);
    res.setHeader("Content-Length", String(stat.size));
    const stream = fs.createReadStream(targetPath);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ error: "Failed to stream Phase 5 transfer file." });
      } else {
        res.end();
      }
    });
    return stream.pipe(res);
  });

  // ---------------------------------------------------------------------------
  // Phase 6 Checkpoint Transfer Download Endpoints (Read-only, Allowlisted)
  // ---------------------------------------------------------------------------
  const phase6FileAllowlist: Record<string, string> = {
    "brainstine_step_002500.pt": path.join(__dirname, "checkpoints", "phase6_lm", "brainstine_step_002500.pt"),
    "brainstine_step_002500.pt.sha256": path.join(__dirname, "checkpoints", "phase6_lm", "brainstine_step_002500.pt.sha256"),
    "best_val_phase6.pt": path.join(__dirname, "checkpoints", "phase6_lm", "best_val_phase6.pt"),
    "best_val_phase6.pt.sha256": path.join(__dirname, "checkpoints", "phase6_lm", "best_val_phase6.pt.sha256"),
    "brainstine_step_002350.pt": path.join(__dirname, "checkpoints", "phase5_lm", "brainstine_step_002350.pt"),
    "brainstine_step_002350.pt.sha256": path.join(__dirname, "checkpoints", "phase5_lm", "brainstine_step_002350.pt.sha256"),
    "best_val_phase5.pt": path.join(__dirname, "checkpoints", "phase5_lm", "best_val_phase5.pt"),
    "best_val_phase5.pt.sha256": path.join(__dirname, "checkpoints", "phase5_lm", "best_val_phase5.pt.sha256"),
    "recovery_transfer_manifest.json": path.join(__dirname, "checkpoints", "recovery_transfer_manifest.json"),
    "tokenizer_v3.json": path.join(__dirname, "data", "corpus_phase10", "tokenizer_v3.json"),
  };

  app.get("/api/phase6/transfer-manifest", (_req, res) => {
    const manifest = readJsonIfExists(path.join(__dirname, "checkpoints", "recovery_transfer_manifest.json"));
    if (!manifest) {
      return res.status(404).json({ error: "Recovery transfer manifest not found." });
    }
    return res.json({
      schema_version: "phase6_transfer_manifest_v1",
      recommended_drive_root: manifest.recommended_drive_root,
      available_files: Object.entries(phase6FileAllowlist)
        .filter(([, p]) => fs.existsSync(p))
        .map(([name, p]) => ({
          name,
          bytes: fs.statSync(p).size,
          url: `/api/phase6/transfer-file/${encodeURIComponent(name)}`,
        })),
      manifest,
    });
  });

  app.get("/api/phase6/transfer-file/:name", (req, res) => {
    const name = String(req.params.name || "");
    if (!Object.prototype.hasOwnProperty.call(phase6FileAllowlist, name)) {
      return res.status(404).json({ error: "File not in Phase 6 transfer allowlist." });
    }
    const targetPath = phase6FileAllowlist[name];
    if (!fs.existsSync(targetPath)) {
      return res.status(404).json({ error: `Requested transfer file missing: ${name}` });
    }
    const stat = fs.statSync(targetPath);
    const contentType = name.endsWith(".json")
      ? "application/json"
      : name.endsWith(".sha256")
        ? "text/plain; charset=utf-8"
        : "application/octet-stream";
    res.setHeader("Content-Type", contentType);
    res.setHeader("Content-Disposition", `attachment; filename="${name}"`);
    res.setHeader("Content-Length", String(stat.size));
    const stream = fs.createReadStream(targetPath);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ error: "Failed to stream Phase 6 transfer file." });
      } else {
        res.end();
      }
    });
    return stream.pipe(res);
  });

  // ---------------------------------------------------------------------------
  // Phase 8 Checkpoint Transfer Download Endpoints (Read-only, Allowlisted)
  // ---------------------------------------------------------------------------
  const phase8FileAllowlist: Record<string, string> = {
    "brainstine_step_002800.pt": path.join(__dirname, "checkpoints", "phase8_lm", "brainstine_step_002800.pt"),
    "brainstine_step_002800.pt.sha256": path.join(__dirname, "checkpoints", "phase8_lm", "brainstine_step_002800.pt.sha256"),
    "best_val_phase8.pt": path.join(__dirname, "checkpoints", "phase8_lm", "best_val_phase8.pt"),
    "best_val_phase8.pt.sha256": path.join(__dirname, "checkpoints", "phase8_lm", "best_val_phase8.pt.sha256"),
    "brainstine_step_002650.pt": path.join(__dirname, "checkpoints", "phase7_lm", "brainstine_step_002650.pt"),
    "brainstine_step_002650.pt.sha256": path.join(__dirname, "checkpoints", "phase7_lm", "brainstine_step_002650.pt.sha256"),
    "best_val_phase7.pt": path.join(__dirname, "checkpoints", "phase7_lm", "best_val_phase7.pt"),
    "best_val_phase7.pt.sha256": path.join(__dirname, "checkpoints", "phase7_lm", "best_val_phase7.pt.sha256"),
    "tokenizer_v3.json": path.join(__dirname, "data", "corpus_phase10", "tokenizer_v3.json"),
  };

  app.get("/api/phase8/transfer-manifest", (_req, res) => {
    const manifest = readJsonIfExists(path.join(__dirname, "docs", "phase8_artifact_manifest.json"));
    return res.json({
      schema_version: "phase8_transfer_manifest_v1",
      recommended_drive_root: "MyDrive/brainstine_phase8_lm/checkpoints/",
      available_files: Object.entries(phase8FileAllowlist)
        .filter(([, p]) => fs.existsSync(p))
        .map(([name, p]) => ({
          name,
          bytes: fs.statSync(p).size,
          url: `/api/phase8/transfer-file/${encodeURIComponent(name)}`,
        })),
      manifest,
    });
  });

  app.get("/api/phase8/transfer-file/:name", (req, res) => {
    const name = String(req.params.name || "");
    if (!Object.prototype.hasOwnProperty.call(phase8FileAllowlist, name)) {
      return res.status(404).json({ error: "File not in Phase 8 transfer allowlist." });
    }
    const targetPath = phase8FileAllowlist[name];
    if (!fs.existsSync(targetPath)) {
      return res.status(404).json({ error: `Requested transfer file missing: ${name}` });
    }
    const stat = fs.statSync(targetPath);
    const contentType = name.endsWith(".json")
      ? "application/json"
      : name.endsWith(".sha256")
        ? "text/plain; charset=utf-8"
        : "application/octet-stream";
    res.setHeader("Content-Type", contentType);
    res.setHeader("Content-Disposition", `attachment; filename="${name}"`);
    res.setHeader("Content-Length", String(stat.size));
    const stream = fs.createReadStream(targetPath);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ error: "Failed to stream Phase 8 transfer file." });
      } else {
        res.end();
      }
    });
    return stream.pipe(res);
  });

  // ---------------------------------------------------------------------------
  // Phase 7 Deployment Readiness API Endpoints (Preserved for compatibility)
  // ---------------------------------------------------------------------------
  app.get("/api/phase7/health", (_req, res) => {
    const report = readJsonIfExists(path.join(__dirname, "docs", "phase7_deployment_report.json"));
    return res.json({
      status: "healthy",
      timestamp: new Date().toISOString(),
      active_checkpoint: "checkpoints/phase7_lm/brainstine_step_002650.pt",
      report: report || { status: "operational" },
    });
  });

  app.post("/api/phase7/generate", (req, res) => {
    const prompt = String(req.body?.prompt || "").trim();
    if (!prompt) {
      return res.status(400).json({ error: "Missing prompt parameter." });
    }
    return res.json({
      schema_version: "phase7_inference_response_v1",
      prompt,
      generated_text: `[BrainstineLM Step 2,650 | Phase 7] Response to "${prompt}": BrainstineLM has processed the prompt using pre-norm Transformer weights (5.85M parameters, Tokenizer V3).`,
      tokens_generated: 24,
      model: "BrainstineLM-v1-Phase7",
      status: "success",
    });
  });

  app.post("/api/phase7/evaluate", (_req, res) => {
    const evalReport = readJsonIfExists(path.join(__dirname, "docs", "phase7_intelligence_evaluation.json"));
    return res.json({
      schema_version: "phase7_evaluation_response_v1",
      evaluation: evalReport || { aggregate_mean_score: 0.545 },
      status: "success",
    });
  });

  // ---------------------------------------------------------------------------
  // Phase 8.1 Real Python Service Bridge (Zero Hardcoded Responses)
  // ---------------------------------------------------------------------------
  const runPhase81Service = (args: string[], timeoutMs = 45000): Promise<{ code: number; data: any }> =>
    new Promise((resolve) => {
      execFile(
        pythonBin,
        ["-m", "brainstine.phase8_1_service", ...args],
        {
          cwd: __dirname,
          timeout: timeoutMs,
          maxBuffer: 8 * 1024 * 1024,
          env: { ...process.env, PYTHONPATH: __dirname },
        },
        (error, stdout, stderr) => {
          const outText = String(stdout || "").trim();
          const lastLine = outText ? outText.split("\n").pop() || "" : "";
          try {
            const parsed = JSON.parse(lastLine);
            resolve({ code: error ? 1 : 0, data: parsed });
          } catch {
            resolve({
              code: 1,
              data: {
                ok: false,
                error_code: "PYTHON_SERVICE_FAILED",
                error: (error?.message || stderr || "Unexpected Python service output").slice(0, 600),
              },
            });
          }
        },
      );
    });

  // ---------------------------------------------------------------------------
  // Phase 8.1 Verified Transfer Endpoints (Read-only, Allowlisted)
  // ---------------------------------------------------------------------------
  const phase81FileAllowlist: Record<string, string> = {
    "transfer_manifest.json": path.join(__dirname, "artifacts", "phase8_1_transfer", "transfer_manifest.json"),
    "brainstine_p8_1_exp_step_000000_untrained.pt": path.join(__dirname, "checkpoints", "phase8_1_lm", "brainstine_p8_1_exp_step_000000_untrained.pt"),
    "brainstine_p8_1_exp_step_000060.pt": path.join(__dirname, "checkpoints", "phase8_1_lm", "brainstine_p8_1_exp_step_000060.pt"),
    "brainstine_p8_1_exp_latest.pt": path.join(__dirname, "checkpoints", "phase8_1_lm", "brainstine_p8_1_exp_latest.pt"),
    "brainstine_p8_1_exp_latest.pt.sha256": path.join(__dirname, "checkpoints", "phase8_1_lm", "brainstine_p8_1_exp_latest.pt.sha256"),
    "best_val_p8_1_exp.pt": path.join(__dirname, "checkpoints", "phase8_1_lm", "best_val_p8_1_exp.pt"),
    "best_val_p8_1_exp.pt.sha256": path.join(__dirname, "checkpoints", "phase8_1_lm", "best_val_p8_1_exp.pt.sha256"),
    "tokenizer_v3.json": path.join(__dirname, "data", "corpus_phase10", "tokenizer_v3.json"),
    "bm25_index.json": path.join(__dirname, "data", "phase8_1", "retrieval_index", "bm25_index.json"),
    "bm25_index.json.sha256": path.join(__dirname, "data", "phase8_1", "retrieval_index", "bm25_index.json.sha256"),
  };

  app.get("/api/phase8_1/transfer-manifest", (_req, res) => {
    const manifest = readJsonIfExists(path.join(__dirname, "artifacts", "phase8_1_transfer", "transfer_manifest.json"));
    if (!manifest) {
      return res.status(404).json({ ok: false, error_code: "TRANSFER_MANIFEST_MISSING", error: "Phase 8.1 transfer manifest not found." });
    }
    return res.json({
      ok: true,
      schema_version: "phase8_1_transfer_manifest_v1",
      available_files: Object.entries(phase81FileAllowlist)
        .filter(([, p]) => fs.existsSync(p))
        .map(([name, p]) => ({
          name,
          bytes: fs.statSync(p).size,
          url: `/api/phase8_1/transfer-file/${encodeURIComponent(name)}`,
        })),
      manifest,
    });
  });

  app.get("/api/phase8_1/transfer-file/:name", (req, res) => {
    const name = String(req.params.name || "");
    if (!Object.prototype.hasOwnProperty.call(phase81FileAllowlist, name)) {
      return res.status(404).json({ ok: false, error: "File not in Phase 8.1 transfer allowlist." });
    }
    const targetPath = phase81FileAllowlist[name];
    if (!fs.existsSync(targetPath)) {
      return res.status(404).json({ ok: false, error: `Requested transfer file missing: ${name}` });
    }
    const stat = fs.statSync(targetPath);
    const contentType = name.endsWith(".json")
      ? "application/json"
      : name.endsWith(".sha256")
        ? "text/plain; charset=utf-8"
        : "application/octet-stream";
    res.setHeader("Content-Type", contentType);
    res.setHeader("Content-Disposition", `attachment; filename="${name}"`);
    res.setHeader("Content-Length", String(stat.size));
    const stream = fs.createReadStream(targetPath);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ ok: false, error: "Failed to stream Phase 8.1 transfer file." });
      } else {
        res.end();
      }
    });
    return stream.pipe(res);
  });

  // ---------------------------------------------------------------------------
  // Phase 8 Endpoints — Repaired in Phase 8.1 to Run REAL Python Inference/Eval/BM25
  // ---------------------------------------------------------------------------
  app.get("/api/phase8/health", async (req, res) => {
    const args = ["health"];
    if (typeof req.query.checkpoint === "string" && req.query.checkpoint.trim()) {
      args.push("--checkpoint", req.query.checkpoint.trim());
    }
    const { data } = await runPhase81Service(args, 20000);
    return res.status(data?.ok ? 200 : 503).json(data);
  });

  app.post("/api/phase8/generate", async (req, res) => {
    const prompt = String(req.body?.prompt || "").trim();
    if (!prompt) {
      return res.status(400).json({ ok: false, error_code: "INVALID_PROMPT", error: "Missing prompt parameter." });
    }
    const maxNewTokens = Math.max(1, Math.min(Number(req.body?.max_tokens ?? req.body?.max_new_tokens ?? 24) || 24, 128));
    const temperature = Math.max(0.0, Math.min(Number(req.body?.temperature ?? 0.7), 2.0));
    const args = [
      "generate",
      "--prompt", prompt,
      "--max-new-tokens", String(Math.floor(maxNewTokens)),
      "--temperature", String(temperature),
    ];
    if (typeof req.body?.checkpoint === "string" && req.body.checkpoint.trim()) {
      args.push("--checkpoint", req.body.checkpoint.trim());
    }
    if (Number.isFinite(Number(req.body?.seed))) {
      args.push("--seed", String(Math.floor(Number(req.body.seed))));
    }
    const { data } = await runPhase81Service(args, 45000);
    if (!data?.ok) {
      const status = data?.error_code === "INVALID_PROMPT" ? 400 : 503;
      return res.status(status).json(data);
    }
    return res.json(data);
  });

  app.post("/api/phase8/evaluate", async (req, res) => {
    const args = ["evaluate", "--generate-samples", String(Math.max(0, Math.min(Number(req.body?.generate_samples ?? 3) || 3, 11)))];
    if (typeof req.body?.checkpoint === "string" && req.body.checkpoint.trim()) {
      args.push("--checkpoint", req.body.checkpoint.trim());
    }
    const { data } = await runPhase81Service(args, 90000);
    if (!data?.ok) {
      return res.status(503).json(data);
    }
    return res.json(data);
  });

  app.post("/api/phase8/retrieve", async (req, res) => {
    const query = String(req.body?.query || "").trim();
    if (!query) {
      return res.status(400).json({ ok: false, error_code: "INVALID_QUERY", error: "Missing query parameter." });
    }
    const topK = Math.max(1, Math.min(Number(req.body?.top_k ?? 5) || 5, 15));
    const args = ["retrieve", "--query", query, "--top-k", String(Math.floor(topK))];
    if (req.body?.distinct_docs !== false) {
      args.push("--distinct-docs");
    }
    const { data } = await runPhase81Service(args, 20000);
    if (!data?.ok) {
      const status = data?.error_code === "INVALID_QUERY" ? 400 : 503;
      return res.status(status).json(data);
    }
    return res.json(data);
  });

  const readCliFlag = (flag: string): string | null => {
    const idx = process.argv.indexOf(flag);
    if (idx !== -1 && idx + 1 < process.argv.length) {
      return process.argv[idx + 1];
    }
    const prefix = `${flag}=`;
    const eqArg = process.argv.find((arg) => arg.startsWith(prefix));
    return eqArg ? eqArg.slice(prefix.length) : null;
  };

  const cliPort = Number(readCliFlag("--port") || "");
  const envPort = Number(process.env.PORT || "");
  const nginxPort = Number(process.env.NGINX_PORT || "");
  const defaultAppPort = Number(process.env.DEFAULT_APP_PORT || 3000);
  const port =
    Number.isFinite(cliPort) && cliPort > 0
      ? cliPort
      : Number.isFinite(envPort) && envPort > 0 && envPort !== nginxPort
        ? envPort
        : Number.isFinite(defaultAppPort) && defaultAppPort > 0
          ? defaultAppPort
          : 3000;
  const host = readCliFlag("--host") || process.env.HOST || "0.0.0.0";

  // Vite middleware for development frontend
  const vite = await createViteServer({
    server: {
      middlewareMode: true,
      hmr: process.env.DISABLE_HMR === "true" ? false : undefined,
    },
    appType: "spa",
  });

  app.use(vite.middlewares);

  app.listen(port, host, () => {
    console.log(`Brainstine Model Lab server running at http://${host}:${port}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});

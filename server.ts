import "dotenv/config";
import express from "express";
import type { Request, Response } from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MAX_IMAGE_BYTES = 6 * 1024 * 1024; // 6 MB decoded image limit
const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/png"]);

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { "User-Agent": "aistudio-build" } },
});

interface FocusRegion {
  x: number;
  y: number;
  radius: number;
  intensity: number;
  label: string;
}

interface ModelOutputPayload {
  isRetinalFundus: boolean;
  prediction: "Normal" | "Diabetic Retinopathy";
  confidence: number;
  summary: string;
  observations: string;
  focusRegions: FocusRegion[];
}

const ANALYSIS_RESPONSE_SCHEMA = {
  type: "object",
  properties: {
    isRetinalFundus: {
      type: "boolean",
      description:
        "True if the uploaded image appears to be a colour retinal fundus photograph; false for unrelated photos, charts, screenshots, or documents.",
    },
    prediction: {
      type: "string",
      enum: ["Normal", "Diabetic Retinopathy"],
      description:
        "Binary classification result. Use 'Normal' when no clear signs of diabetic retinopathy are visible, or 'Diabetic Retinopathy' when suspicious signs are present.",
    },
    confidence: {
      type: "number",
      description:
        "Estimated confidence percentage between 50 and 99 for the predicted binary class.",
    },
    summary: {
      type: "string",
      description:
        "One short plain-language line, e.g. 'Possible signs of diabetic retinopathy detected' or 'No signs detected'.",
    },
    observations: {
      type: "string",
      description:
        "One concise educational sentence naming the retinal landmarks or visual cues that influenced focus (for example, microaneurysm-like spots, hard exudates, hemorrhages, optic disc margin, or uniform vascular arcade).",
    },
    focusRegions: {
      type: "array",
      description:
        "2 to 5 normalized Gaussian attention regions inside the circular retinal field highlighting where the model focused.",
      items: {
        type: "object",
        properties: {
          x: {
            type: "number",
            description: "Horizontal center normalized from 0 (left) to 1 (right).",
          },
          y: {
            type: "number",
            description: "Vertical center normalized from 0 (top) to 1 (bottom).",
          },
          radius: {
            type: "number",
            description: "Normalized Gaussian radius between 0.06 and 0.24.",
          },
          intensity: {
            type: "number",
            description: "Relative attention weight between 0.35 and 1.0.",
          },
          label: {
            type: "string",
            description: "Short anatomical or visual region label (2 to 5 words).",
          },
        },
        required: ["x", "y", "radius", "intensity", "label"],
      },
    },
  },
  required: [
    "isRetinalFundus",
    "prediction",
    "confidence",
    "summary",
    "observations",
    "focusRegions",
  ],
};

function hasValidMagicBytes(buffer: Buffer, mimeType: string): boolean {
  if (buffer.length < 12) {
    return false;
  }
  if (mimeType === "image/jpeg") {
    return buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff;
  }
  if (mimeType === "image/png") {
    return (
      buffer[0] === 0x89 &&
      buffer[1] === 0x50 &&
      buffer[2] === 0x4e &&
      buffer[3] === 0x47 &&
      buffer[4] === 0x0d &&
      buffer[5] === 0x0a &&
      buffer[6] === 0x1a &&
      buffer[7] === 0x0a
    );
  }
  return false;
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, value));
}

function sanitizePayload(raw: unknown): ModelOutputPayload {
  const obj = typeof raw === "object" && raw !== null ? (raw as Record<string, unknown>) : {};
  const isRetinalFundus = Boolean(obj.isRetinalFundus);
  const prediction: "Normal" | "Diabetic Retinopathy" =
    obj.prediction === "Diabetic Retinopathy" ? "Diabetic Retinopathy" : "Normal";
  const confidence = Math.round(clamp(Number(obj.confidence ?? 65), 50, 99) * 10) / 10;
  const fallbackSummary =
    prediction === "Diabetic Retinopathy"
      ? "Possible signs of diabetic retinopathy detected"
      : "No signs detected";
  const summary =
    typeof obj.summary === "string" && obj.summary.trim().length > 0
      ? obj.summary.trim().slice(0, 180)
      : fallbackSummary;
  const observations =
    typeof obj.observations === "string" && obj.observations.trim().length > 0
      ? obj.observations.trim().slice(0, 320)
      : "Attention centered across the macula, optic disc margin, and main retinal vessel arcades.";

  const rawRegions = Array.isArray(obj.focusRegions) ? obj.focusRegions : [];
  const focusRegions: FocusRegion[] = rawRegions
    .slice(0, 6)
    .map((item) => {
      const r = typeof item === "object" && item !== null ? (item as Record<string, unknown>) : {};
      return {
        x: clamp(Number(r.x ?? 0.5), 0.08, 0.92),
        y: clamp(Number(r.y ?? 0.5), 0.08, 0.92),
        radius: clamp(Number(r.radius ?? 0.14), 0.06, 0.25),
        intensity: clamp(Number(r.intensity ?? 0.75), 0.3, 1.0),
        label:
          typeof r.label === "string" && r.label.trim().length > 0
            ? r.label.trim().slice(0, 60)
            : "Retinal region",
      };
    });

  if (focusRegions.length === 0) {
    focusRegions.push(
      { x: 0.5, y: 0.5, radius: 0.16, intensity: 0.8, label: "Macular region" },
      { x: 0.32, y: 0.48, radius: 0.12, intensity: 0.55, label: "Optic disc margin" }
    );
  }

  return {
    isRetinalFundus,
    prediction,
    confidence,
    summary,
    observations,
    focusRegions,
  };
}

function getHttpStatusFromError(error: unknown): number {
  const errObj = error as { status?: number; code?: number; message?: string } | null;
  if (errObj?.status && errObj.status >= 400 && errObj.status < 600) {
    return errObj.status;
  }
  const msg = String(errObj?.message ?? "");
  if (msg.includes("429") || msg.includes("RESOURCE_EXHAUSTED")) return 429;
  if (msg.includes("403") || msg.includes("PERMISSION_DENIED")) return 403;
  if (msg.includes("400") || msg.includes("API_KEY_INVALID")) return 400;
  return 500;
}

const app = express();
app.disable("x-powered-by");
app.use(express.json({ limit: "10mb" }));

app.get("/api/health", (_req: Request, res: Response) => {
  res.json({ status: "ok" });
});

app.post("/api/analyze", async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(500).json({
        error: "Analysis service is not configured yet. Please check that GEMINI_API_KEY is set.",
      });
      return;
    }

    const body = req.body as { imageBase64?: unknown; mimeType?: unknown } | undefined;
    const rawMime = typeof body?.mimeType === "string" ? body.mimeType.trim().toLowerCase() : "";
    const rawBase64 = typeof body?.imageBase64 === "string" ? body.imageBase64.trim() : "";

    if (!ALLOWED_MIME_TYPES.has(rawMime)) {
      res.status(400).json({
        error: "Unsupported file format. Please upload a JPG or PNG retinal image.",
      });
      return;
    }

    if (!rawBase64) {
      res.status(400).json({
        error: "No image data was received. Please select a JPG or PNG file and try again.",
      });
      return;
    }

    const cleanedBase64 = rawBase64.replace(/^data:image\/(?:jpeg|png);base64,/i, "");
    if (!/^[A-Za-z0-9+/=\s]+$/.test(cleanedBase64)) {
      res.status(400).json({
        error: "The uploaded file could not be read as a valid image.",
      });
      return;
    }

    const buffer = Buffer.from(cleanedBase64, "base64");
    if (buffer.length === 0) {
      res.status(400).json({
        error: "The uploaded file is empty. Please choose a valid retinal photograph.",
      });
      return;
    }

    if (buffer.length > MAX_IMAGE_BYTES) {
      res.status(413).json({
        error: "File is too large. Please upload a JPG or PNG image under 6 MB.",
      });
      return;
    }

    if (!hasValidMagicBytes(buffer, rawMime)) {
      res.status(400).json({
        error: "This file does not appear to be a valid JPG or PNG image.",
      });
      return;
    }

    const requestPromise = ai.interactions.create({
      model: "gemini-3.5-flash-lite",
      store: false,
      system_instruction:
        "You are an educational retinal screening demonstration inspired by RETFound (Nature, 2023). " +
        "Evaluate the uploaded image strictly as a 2-class educational demonstration: 'Normal' vs 'Diabetic Retinopathy'. " +
        "First verify whether the image is actually a colour retinal fundus photograph. If it is not (e.g., portrait, document, object, screenshot), set isRetinalFundus to false. " +
        "If it is a retinal fundus photograph, inspect the optic disc, macula, retinal vessels, and fundus background for visual cues associated with diabetic retinopathy (such as microaneurysms, dot/blot hemorrhages, hard exudates, cotton wool spots, venous beading, or neovascularization). " +
        "Place 2 to 4 normalized Gaussian attention regions inside the visible retinal tissue directly over the coordinates where those visual cues (or representative central landmarks when normal) appear. " +
        "Keep observations to one brief sentence and do not claim a medical diagnosis.",
      generation_config: {
        thinking_level: "minimal",
      },
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: ANALYSIS_RESPONSE_SCHEMA,
      },
      input: [
        {
          type: "image",
          mime_type: rawMime,
          data: buffer.toString("base64"),
        },
        {
          type: "text",
          text:
            "Analyze this image for RetinaCheck (Normal vs Diabetic Retinopathy). Return JSON matching the schema.",
        },
      ],
    });

    let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
    const timeoutPromise = new Promise<never>((_, reject) => {
      timeoutHandle = setTimeout(() => {
        const err = new Error("Analysis request timed out.") as Error & { status?: number };
        err.status = 504;
        reject(err);
      }, 25000);
    });

    const interaction = await Promise.race([requestPromise, timeoutPromise]).finally(() => {
      if (timeoutHandle) clearTimeout(timeoutHandle);
    });

    const outputText = interaction.output_text?.trim();
    if (!outputText) {
      res.status(502).json({
        error: "The analysis model returned an empty response. Please try again.",
      });
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(outputText);
    } catch {
      res.status(502).json({
        error: "Could not parse the analysis response. Please try again.",
      });
      return;
    }

    const result = sanitizePayload(parsed);

    if (!result.isRetinalFundus) {
      res.status(422).json({
        error:
          "This image does not look like a colour retinal fundus photograph. Please upload a retinal scan (JPG or PNG).",
      });
      return;
    }

    res.json({
      prediction: result.prediction,
      confidence: result.confidence,
      summary: result.summary,
      observations: result.observations,
      focusRegions: result.focusRegions,
    });
  } catch (error) {
    const status = getHttpStatusFromError(error);
    console.error("RetinaCheck /api/analyze error:", error);

    if (status === 504) {
      res.status(504).json({
        error: "Analysis took too long and timed out. Please try again.",
      });
      return;
    }
    if (status === 429) {
      res.status(429).json({
        error: "Too many analysis requests right now. Please wait a moment and try again.",
      });
      return;
    }
    if (status === 403 || status === 400) {
      res.status(status).json({
        error: "Unable to complete analysis due to API configuration. Please check Settings > Secrets.",
      });
      return;
    }

    res.status(500).json({
      error: "Something went wrong while analyzing the image. Please try again.",
    });
  }
});

async function startServer() {
  const isProd = process.env.NODE_ENV === "production";

  if (!isProd) {
    const { createServer } = await import("vite");
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get("*", (_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, "index.html"));
      });
    }
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`RetinaCheck server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start RetinaCheck server:", err);
  process.exit(1);
});

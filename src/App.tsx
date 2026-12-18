import { useEffect, useState } from "react";
import { AlertCircle, Loader2, X } from "lucide-react";
import { AboutSection } from "./components/AboutSection";
import { HeatmapViewer } from "./components/HeatmapViewer";
import { UploadBox } from "./components/UploadBox";
import type { AnalysisResult, SelectedImage } from "./types";

const MAX_FILE_BYTES = 6 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);
const UPLOAD_MAX_DIM = 512;

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== "string") {
        reject(new Error("Could not read file contents."));
        return;
      }
      const commaIndex = result.indexOf(",");
      resolve(commaIndex >= 0 ? result.slice(commaIndex + 1) : result);
    };
    reader.onerror = () => reject(new Error("Could not read file contents."));
    reader.readAsDataURL(file);
  });
}

/**
 * Downscales large fundus photographs to max 512px JPEG solely for the API payload
 * so uploads and model vision processing stay fast while keeping full-res local preview.
 */
function prepareFastUploadPayload(
  img: HTMLImageElement,
  fallbackFile: File,
  fallbackMime: "image/jpeg" | "image/png"
): Promise<{ base64: string; mimeType: "image/jpeg" | "image/png" }> {
  const natW = img.naturalWidth || 0;
  const natH = img.naturalHeight || 0;
  if (natW === 0 || natH === 0) {
    return readFileAsBase64(fallbackFile).then((base64) => ({
      base64,
      mimeType: fallbackMime,
    }));
  }

  const scale = Math.min(1, UPLOAD_MAX_DIM / Math.max(natW, natH));
  const targetW = Math.max(1, Math.round(natW * scale));
  const targetH = Math.max(1, Math.round(natH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return readFileAsBase64(fallbackFile).then((base64) => ({
      base64,
      mimeType: fallbackMime,
    }));
  }

  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, targetW, targetH);
  ctx.drawImage(img, 0, 0, targetW, targetH);

  const dataUrl = canvas.toDataURL("image/jpeg", 0.84);
  const commaIndex = dataUrl.indexOf(",");
  return Promise.resolve({
    base64: commaIndex >= 0 ? dataUrl.slice(commaIndex + 1) : dataUrl,
    mimeType: "image/jpeg",
  });
}

export default function App() {
  const [selectedImage, setSelectedImage] = useState<SelectedImage | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);

  useEffect(() => {
    return () => {
      if (selectedImage?.previewUrl) {
        URL.revokeObjectURL(selectedImage.previewUrl);
      }
    };
  }, [selectedImage?.previewUrl]);

  const handleFileSelected = async (file: File) => {
    setErrorMessage(null);
    setResult(null);

    const lowerName = file.name.toLowerCase();
    const isJpegExt = lowerName.endsWith(".jpg") || lowerName.endsWith(".jpeg");
    const isPngExt = lowerName.endsWith(".png");
    const inferredMime: "image/jpeg" | "image/png" | null =
      file.type === "image/jpeg" || (file.type === "" && isJpegExt)
        ? "image/jpeg"
        : file.type === "image/png" || (file.type === "" && isPngExt)
          ? "image/png"
          : null;

    if (!inferredMime || (file.type && !ALLOWED_TYPES.has(file.type))) {
      setErrorMessage("Invalid file type. Please upload a colour retinal photograph in JPG or PNG format.");
      return;
    }

    if (file.size === 0) {
      setErrorMessage("This file appears to be empty. Please choose another JPG or PNG image.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      setErrorMessage(
        `This file is ${formatFileSize(file.size)}. Please upload a JPG or PNG image smaller than 6 MB.`
      );
      return;
    }

    try {
      const previewUrl = URL.createObjectURL(file);

      // Verify image decodes in browser and prepare a compact upload payload
      const loadedImg = await new Promise<HTMLImageElement>((resolve, reject) => {
        const probe = new Image();
        probe.onload = () => resolve(probe);
        probe.onerror = () => reject(new Error("Invalid image data."));
        probe.src = previewUrl;
      }).catch(() => {
        URL.revokeObjectURL(previewUrl);
        throw new Error("This file could not be decoded as a valid image. Please try another JPG or PNG.");
      });

      const uploadPayload = await prepareFastUploadPayload(loadedImg, file, inferredMime);

      setSelectedImage((prev) => {
        if (prev?.previewUrl) {
          URL.revokeObjectURL(prev.previewUrl);
        }
        return {
          file,
          name: file.name,
          sizeBytes: file.size,
          mimeType: uploadPayload.mimeType,
          previewUrl,
          base64: uploadPayload.base64,
        };
      });
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Could not load the selected image. Please try another JPG or PNG file.";
      setErrorMessage(msg);
    }
  };

  const handleClearImage = () => {
    if (selectedImage?.previewUrl) {
      URL.revokeObjectURL(selectedImage.previewUrl);
    }
    setSelectedImage(null);
    setResult(null);
    setErrorMessage(null);
  };

  const handleAnalyze = async () => {
    if (!selectedImage || isAnalyzing) {
      return;
    }

    setIsAnalyzing(true);
    setErrorMessage(null);
    setResult(null);

    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 30000);

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          imageBase64: selectedImage.base64,
          mimeType: selectedImage.mimeType,
        }),
      });

      const payload = (await response.json().catch(() => ({}))) as Partial<AnalysisResult> & {
        error?: string;
      };

      if (!response.ok) {
        throw new Error(
          payload.error || "Unable to analyze this image right now. Please try again."
        );
      }

      if (
        (payload.prediction !== "Normal" && payload.prediction !== "Diabetic Retinopathy") ||
        typeof payload.confidence !== "number" ||
        !Array.isArray(payload.focusRegions)
      ) {
        throw new Error("Received an unexpected response from the server. Please try again.");
      }

      setResult({
        prediction: payload.prediction,
        confidence: payload.confidence,
        summary:
          payload.summary ||
          (payload.prediction === "Diabetic Retinopathy"
            ? "Possible signs of diabetic retinopathy detected"
            : "No signs detected"),
        observations: payload.observations || "",
        focusRegions: payload.focusRegions,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setErrorMessage("Analysis took too long and timed out. Please try again.");
      } else {
        const message =
          err instanceof Error ? err.message : "Something went wrong during analysis.";
        setErrorMessage(message);
      }
    } finally {
      window.clearTimeout(timeoutId);
      setIsAnalyzing(false);
    }
  };

  const isDR = result?.prediction === "Diabetic Retinopathy";

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A]">
      <main className="mx-auto flex w-full max-w-[820px] flex-col gap-8 px-5 py-12 sm:px-8 sm:py-16">
        {/* 1. Title & one-line description */}
        <header className="space-y-2.5 text-center sm:text-left">
          <h1 className="text-[clamp(2rem,4vw,2.75rem)] font-bold leading-tight tracking-tight text-[#0F172A]">
            RetinaCheck
          </h1>
          <p className="max-w-2xl text-[15.5px] leading-relaxed text-[#475569]">
            A simple retinal screening demo inspired by RETFound (Nature, 2023), showing how a
            pretrained model adapts to disease detection with very few labelled images.
          </p>
        </header>

        {/* 2. Upload box */}
        <section aria-label="Upload retinal image" className="space-y-3">
          <UploadBox
            disabled={isAnalyzing}
            hasImage={Boolean(selectedImage)}
            onFileSelected={handleFileSelected}
          />

          {errorMessage && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-[13.5px] leading-snug text-[#991B1B]"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{errorMessage}</span>
            </div>
          )}
        </section>

        {/* 3. Image preview */}
        {selectedImage && (
          <section
            aria-label="Image preview"
            className="rounded-xl border border-[#E2E8F0] bg-white p-5 sm:p-6 space-y-4"
          >
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <h2 className="text-[14px] font-semibold text-[#0F172A]">Preview</h2>
                <p className="truncate text-[12.5px] text-[#64748B]">
                  <span>{selectedImage.name}</span>
                  <span aria-hidden="true"> · </span>
                  <span className="font-mono tabular-nums">
                    {formatFileSize(selectedImage.sizeBytes)}
                  </span>
                </p>
              </div>
              <button
                type="button"
                onClick={handleClearImage}
                disabled={isAnalyzing}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[12.5px] font-medium text-[#475569] transition-colors hover:bg-[#F1F5F9] hover:text-[#0F172A] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
                Remove
              </button>
            </div>

            <div className="mx-auto max-w-sm overflow-hidden rounded-lg border border-[#E2E8F0] bg-[#0F172A]">
              <img
                src={selectedImage.previewUrl}
                alt={`Preview of uploaded retinal photograph ${selectedImage.name}`}
                referrerPolicy="no-referrer"
                className="aspect-square w-full object-contain"
              />
            </div>
          </section>
        )}

        {/* 4. Analyze button */}
        <div className="flex flex-col items-stretch sm:items-start">
          <button
            type="button"
            onClick={handleAnalyze}
            disabled={!selectedImage || isAnalyzing}
            className="inline-flex min-h-[44px] w-full sm:w-auto items-center justify-center gap-2 rounded-lg bg-[#2563EB] px-7 py-2.5 text-[15px] font-medium text-white transition-colors hover:bg-[#1D4ED8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB] focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:bg-[#94A3B8]"
          >
            {isAnalyzing && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
            <span>{isAnalyzing ? "Analyzing retinal image..." : "Analyze"}</span>
          </button>
        </div>

        {/* 5. Results card */}
        {result && selectedImage && (
          <section
            aria-label="Analysis results"
            aria-live="polite"
            className="rounded-xl border border-[#E2E8F0] bg-white p-5 sm:p-7 space-y-6"
          >
            {/* Prediction + Confidence row */}
            <div className="flex flex-col gap-4 border-b border-[#E2E8F0] pb-5 sm:flex-row sm:items-end sm:justify-between">
              <div className="space-y-1.5">
                <p className="text-[12.5px] font-medium text-[#64748B]">Predicted class</p>
                <p
                  className={`text-[26px] font-bold leading-tight tracking-tight ${
                    isDR ? "text-[#B45309]" : "text-[#047857]"
                  }`}
                >
                  {result.prediction}
                </p>
                <p className="text-[15px] font-medium text-[#0F172A]">{result.summary}</p>
              </div>

              <div className="sm:text-right">
                <p className="text-[12.5px] font-medium text-[#64748B]">Confidence</p>
                <p className="font-mono text-[28px] font-semibold leading-tight tabular-nums text-[#0F172A]">
                  {result.confidence.toFixed(1)}
                  <span className="ml-0.5 text-[15px] font-normal text-[#64748B]">%</span>
                </p>
              </div>
            </div>

            {/* Confidence bar */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[12px] text-[#64748B]">
                <span>0%</span>
                <span>Confidence for {result.prediction}</span>
                <span>100%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[#F1F5F9]">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    isDR ? "bg-[#D97706]" : "bg-[#059669]"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, result.confidence))}%` }}
                />
              </div>
            </div>

            {result.observations && (
              <p className="text-[14px] leading-relaxed text-[#475569]">
                {result.observations}
              </p>
            )}

            {/* Side-by-side original and heatmap */}
            <HeatmapViewer
              imageUrl={selectedImage.previewUrl}
              imageAlt={`Original uploaded retinal photograph ${selectedImage.name}`}
              focusRegions={result.focusRegions}
            />

            {/* Inline disclaimer */}
            <p className="border-t border-[#E2E8F0] pt-4 text-[13px] font-medium text-[#64748B]">
              This is a student demo, not a medical diagnosis.
            </p>
          </section>
        )}

        {/* 6. Collapsible "About this project" */}
        <AboutSection />

        {/* 7. Disclaimer footer */}
        <footer className="border-t border-[#E2E8F0] pt-6 text-center text-[12.5px] leading-relaxed text-[#64748B]">
          <p className="font-medium text-[#475569]">
            This is a student demo, not a medical diagnosis.
          </p>
          <p className="mt-1">
            RetinaCheck educational project <span aria-hidden="true">·</span> Inspired by Zhou et
            al., RETFound (Nature, 2023)
          </p>
        </footer>
      </main>
    </div>
  );
}

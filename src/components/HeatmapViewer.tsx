import { useEffect, useRef, useState } from "react";
import type { FocusRegion } from "../types";

interface HeatmapViewerProps {
  imageUrl: string;
  imageAlt: string;
  focusRegions: FocusRegion[];
}

/**
 * Maps a normalized attention value [0, 1] to an RGB + alpha color
 * using a calibrated Turbo/Jet-inspired scientific ramp (cool blue -> cyan -> yellow -> red).
 */
function sampleHeatmapColor(t: number): [number, number, number, number] {
  const v = Math.max(0, Math.min(1, t));

  // Threshold very low values so non-relevant retinal background stays clear
  if (v < 0.08) {
    return [0, 0, 0, 0];
  }

  const stops: Array<[number, number, number, number]> = [
    [0.08, 29, 78, 216], // cobalt blue
    [0.32, 6, 182, 212], // cyan
    [0.56, 250, 204, 21], // yellow
    [0.78, 249, 115, 22], // orange
    [1.0, 220, 38, 38], // deep red
  ];

  let lower = stops[0];
  let upper = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (v >= stops[i][0] && v <= stops[i + 1][0]) {
      lower = stops[i];
      upper = stops[i + 1];
      break;
    }
  }

  const span = upper[0] - lower[0] || 1;
  const f = (v - lower[0]) / span;
  const r = Math.round(lower[1] + (upper[1] - lower[1]) * f);
  const g = Math.round(lower[2] + (upper[2] - lower[2]) * f);
  const b = Math.round(lower[3] + (upper[3] - lower[3]) * f);

  // Smooth alpha ramp so peak regions read clearly while edges feather softly
  const alpha = Math.min(235, Math.round(Math.pow((v - 0.08) / 0.92, 0.72) * 235));
  return [r, g, b, alpha];
}

export function HeatmapViewer({ imageUrl, imageAlt, focusRegions }: HeatmapViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [opacity, setOpacity] = useState(0.62);
  const [renderError, setRenderError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      setRenderError(false);

      // Keep crisp resolution while bounding offscreen pixel work for responsiveness
      const maxDim = 640;
      const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
      const width = Math.max(1, Math.round((img.naturalWidth || 512) * scale));
      const height = Math.max(1, Math.round((img.naturalHeight || 512) * scale));

      canvas.width = width;
      canvas.height = height;

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      // 1. Draw the original retinal fundus photograph
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0, width, height);

      if (opacity <= 0.01 || focusRegions.length === 0) {
        return;
      }

      // 2. Compute smooth normalized Gaussian attention map
      const offscreen = document.createElement("canvas");
      offscreen.width = width;
      offscreen.height = height;
      const offCtx = offscreen.getContext("2d");
      if (!offCtx) return;

      const imgData = offCtx.createImageData(width, height);
      const data = imgData.data;
      const field = new Float32Array(width * height);
      let maxVal = 0;

      const minSide = Math.min(width, height);

      for (const region of focusRegions) {
        const cx = region.x * width;
        const cy = region.y * height;
        const sigma = Math.max(12, region.radius * minSide * 0.72);
        const invTwoSigmaSq = 1 / (2 * sigma * sigma);
        const weight = region.intensity;

        const cutoff = Math.ceil(sigma * 3.1);
        const xStart = Math.max(0, Math.floor(cx - cutoff));
        const xEnd = Math.min(width - 1, Math.ceil(cx + cutoff));
        const yStart = Math.max(0, Math.floor(cy - cutoff));
        const yEnd = Math.min(height - 1, Math.ceil(cy + cutoff));

        for (let y = yStart; y <= yEnd; y++) {
          const dy = y - cy;
          const dySq = dy * dy;
          const rowOffset = y * width;
          for (let x = xStart; x <= xEnd; x++) {
            const dx = x - cx;
            const contrib = weight * Math.exp(-(dx * dx + dySq) * invTwoSigmaSq);
            const idx = rowOffset + x;
            const nextVal = field[idx] + contrib;
            field[idx] = nextVal;
            if (nextVal > maxVal) {
              maxVal = nextVal;
            }
          }
        }
      }

      const norm = maxVal > 0 ? 1 / maxVal : 1;
      for (let i = 0; i < field.length; i++) {
        const [r, g, b, a] = sampleHeatmapColor(field[i] * norm);
        const p = i * 4;
        data[p] = r;
        data[p + 1] = g;
        data[p + 2] = b;
        data[p + 3] = a;
      }

      offCtx.putImageData(imgData, 0, 0);

      // 3. Composite heatmap over original retinal image
      ctx.save();
      ctx.globalAlpha = opacity;
      ctx.drawImage(offscreen, 0, 0);
      ctx.restore();
    };

    img.onerror = () => {
      if (!cancelled) {
        setRenderError(true);
      }
    };

    img.src = imageUrl;

    return () => {
      cancelled = true;
    };
  }, [imageUrl, focusRegions, opacity]);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 items-stretch">
        <figure className="flex flex-col gap-2">
          <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-[#E2E8F0] bg-[#0F172A]">
            <img
              src={imageUrl}
              alt={imageAlt}
              referrerPolicy="no-referrer"
              className="h-full w-full object-contain"
            />
          </div>
          <figcaption className="flex items-center justify-between text-[12px] text-[#64748B]">
            <span className="font-medium text-[#334155]">Original image</span>
            <span>Fundus view</span>
          </figcaption>
        </figure>

        <figure className="flex flex-col gap-2">
          <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-[#E2E8F0] bg-[#0F172A]">
            {renderError ? (
              <div className="flex h-full w-full items-center justify-center px-4 text-center text-[13px] text-[#CBD5E1]">
                Heatmap preview unavailable for this file.
              </div>
            ) : (
              <canvas
                ref={canvasRef}
                aria-label="Attention heatmap overlay highlighting retinal regions that influenced the prediction"
                className="h-full w-full object-contain"
              />
            )}
          </div>
          <figcaption className="flex items-center justify-between text-[12px] text-[#64748B]">
            <span className="font-medium text-[#334155]">Attention heatmap</span>
            <span>Model focus overlay</span>
          </figcaption>
        </figure>
      </div>

      {/* Heatmap opacity control & calibrated color legend */}
      <div className="flex flex-col gap-4 border-t border-[#E2E8F0] pt-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <label
            htmlFor="heatmap-opacity"
            className="whitespace-nowrap text-[12px] font-medium text-[#475569]"
          >
            Overlay opacity
          </label>
          <input
            id="heatmap-opacity"
            type="range"
            min={0}
            max={100}
            value={Math.round(opacity * 100)}
            onChange={(event) => setOpacity(Number(event.target.value) / 100)}
            className="heatmap-slider w-32 sm:w-36"
          />
          <span className="w-10 text-right font-mono text-[12px] tabular-nums text-[#334155]">
            {Math.round(opacity * 100)}%
          </span>
        </div>

        <div className="flex items-center gap-2.5 text-[12px] text-[#64748B]">
          <span>Low</span>
          <div
            aria-hidden="true"
            className="h-2 w-28 rounded-full"
            style={{
              background:
                "linear-gradient(90deg, #1d4ed8 0%, #06b6d4 32%, #facc15 58%, #f97316 80%, #dc2626 100%)",
            }}
          />
          <span>High focus</span>
        </div>
      </div>

      {focusRegions.length > 0 && (
        <div className="text-[13px] text-[#64748B]">
          <span className="font-medium text-[#334155]">Highlighted regions: </span>
          {focusRegions.map((region, idx) => (
            <span key={`${region.label}-${idx}`}>
              {region.label}
              {idx < focusRegions.length - 1 ? " · " : ""}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

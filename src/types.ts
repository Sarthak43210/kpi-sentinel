export type DiseaseClass = "Normal" | "Diabetic Retinopathy";

export interface FocusRegion {
  x: number;
  y: number;
  radius: number;
  intensity: number;
  label: string;
}

export interface AnalysisResult {
  prediction: DiseaseClass;
  confidence: number;
  summary: string;
  observations: string;
  focusRegions: FocusRegion[];
}

export interface SelectedImage {
  file: File;
  name: string;
  sizeBytes: number;
  mimeType: "image/jpeg" | "image/png";
  previewUrl: string;
  base64: string;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface GeneratePayload {
  prompt: string;
  num_images?: number;
}

export interface GeneratedImage {
  image_id: number;
  file_path: string;
  variant_index: number;
  seed: number;
  cfg_scale: number;
  steps: number;
  scheduler: string;
}

export interface GenerationResponse {
  prompt_id: number;
  images: GeneratedImage[];
}

export async function requestGeneration(payload: GeneratePayload): Promise<GenerationResponse> {
  const response = await fetch(`${API_URL}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ num_images: 4, ...payload }),
  });
  if (!response.ok) {
    throw new Error(`Generation failed with status ${response.status}`);
  }
  return response.json();
}

export interface FeedbackPayload {
  prompt_id: number;
  winner_image_id: number;
  loser_image_ids: number[];
}

export async function submitFeedback(payload: FeedbackPayload): Promise<void> {
  const response = await fetch(`${API_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(`Feedback failed with status ${response.status}`);
  }
}

"use client";

import { useCallback, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { useToast } from "@/components/ui/use-toast";
import {
  requestGeneration,
  submitFeedback,
  type GenerationResponse,
  type GeneratedImage,
} from "@/lib/api";
const STATIC_PREFIX = process.env.NEXT_PUBLIC_STATIC_PREFIX ?? "";

function resolveImageUrl(filePath: string): string {
  const marker = "/images";
  const idx = filePath.lastIndexOf(marker);
  const relative = idx >= 0 ? filePath.slice(idx) : filePath;
  if (!STATIC_PREFIX) return relative;
  return `${STATIC_PREFIX.replace(/\/$/, "")}${relative}`;
}

export default function HomePage() {
  const [prompt, setPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<GenerationResponse | null>(null);
  const { toast } = useToast();

  const canSubmit = prompt.trim().length > 0 && !loading;

  const handleGenerate = useCallback(async () => {
    if (!canSubmit) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await requestGeneration({ prompt: prompt.trim() });
      setResult(data);
    } catch (err) {
      console.error(err);
      setError(err instanceof Error ? err.message : "Unexpected error");
    } finally {
      setLoading(false);
    }
  }, [canSubmit, prompt]);

  const sendFeedback = useCallback(
    async (winnerId: number) => {
      if (!result) return;
      const losers = result.images.filter((img) => img.image_id !== winnerId).map((img) => img.image_id);
      try {
        await submitFeedback({
          prompt_id: result.prompt_id,
          winner_image_id: winnerId,
          loser_image_ids: losers,
        });
        toast({ title: "Feedback received", description: "Thanks for training the model!" });
      } catch (err) {
        console.error(err);
        toast({
          title: "Feedback error",
          description: err instanceof Error ? err.message : "Unknown issue",
        });
      }
    },
    [result, toast]
  );

  const images = useMemo(() => result?.images ?? [], [result]);

  return (
    <div className="mx-auto flex min-h-screen w-full max-w-5xl flex-col gap-6 px-6 py-12">
      <Card className="bg-card/60 backdrop-blur">
        <CardHeader>
          <h1 className="text-3xl font-semibold">Stable Diffusion RLHF Playground</h1>
          <p className="text-muted-foreground">Describe what you want and teach the model by picking your favourite frame.</p>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row">
            <Input
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="e.g. cinematic portrait of a cyberpunk explorer"
              disabled={loading}
            />
            <Button onClick={handleGenerate} disabled={!canSubmit} className="shrink-0">
              {loading ? "Generating…" : "Generate"}
            </Button>
          </div>
          {error && <p className="text-sm text-destructive">{error}</p>}
        </CardContent>
      </Card>

      <div className="grid flex-1 grid-cols-1 gap-4 sm:grid-cols-2">
        {loading && Array.from({ length: 4 }).map((_, idx) => (
          <div key={idx} className="aspect-square animate-pulse rounded-xl border border-border bg-muted/40" />
        ))}
        {!loading && images.length > 0 &&
          images.map((image) => (
            <button
              key={image.image_id}
              onClick={() => sendFeedback(image.image_id)}
              className="group relative aspect-square overflow-hidden rounded-xl border border-border bg-card/80 transition hover:border-primary"
            >
              <img
                src={resolveImageUrl(image.file_path)}
                alt={`Variant ${image.variant_index}`}
                className="h-full w-full object-cover"
              />
              <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-gradient-to-t from-black/70 to-transparent px-3 py-2 text-xs text-white opacity-0 transition group-hover:opacity-100">
                <span>Pick this</span>
                <span>Seed {image.seed}</span>
              </div>
            </button>
          ))}
      </div>
    </div>
  );
}

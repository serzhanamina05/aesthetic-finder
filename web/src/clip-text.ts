import { AutoTokenizer, CLIPTextModelWithProjection } from "@huggingface/transformers";
import type { ProgressCallback } from "@huggingface/transformers";

export const MODEL_ID = "Xenova/clip-vit-base-patch32";
export const MODEL_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523";
export const CONTEXT_LENGTH = 77;

export async function loadTextEncoder(
  device: "wasm" | "cpu",
  progress_callback?: ProgressCallback,
  dtype: "q4f16" | "fp32" = "q4f16",
  modelId = MODEL_ID,
) {
  const options = { revision: MODEL_REVISION, progress_callback, local_files_only: modelId !== MODEL_ID };
  const [tokenizer, model] = await Promise.all([
    AutoTokenizer.from_pretrained(modelId, options),
    CLIPTextModelWithProjection.from_pretrained(modelId, { ...options, device, dtype }),
  ]);

  return async (text: string): Promise<Float32Array> => {
    const tokens = tokenizer(text, {
      truncation: true,
      padding: false,
      max_length: CONTEXT_LENGTH,
    });

    // OpenAI CLIP keeps the EOS token if truncation fills the entire window.
    const end = tokenizer.eos_token_id;
    if (end == null) throw new Error("The CLIP tokenizer has no end token.");
    const ids = tokens.input_ids.data;
    if (ids.length === CONTEXT_LENGTH) ids[CONTEXT_LENGTH - 1] = BigInt(end);

    const output = await model(tokens);
    return Float32Array.from(output.text_embeds.data as Float32Array);
  };
}

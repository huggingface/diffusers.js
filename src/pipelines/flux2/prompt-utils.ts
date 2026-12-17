import type { Qwen2Tokenizer } from "../../models/flux2/flux2-components.ts";

export const FLUX2_TEXT_SEQUENCE_LENGTH = 512;

/** Render one user turn and right-pad to the text encoder's fixed window. */
export function tokenizeFlux2Prompt({ tokenizer, config, chat_template }: Qwen2Tokenizer, prompt: string) {
  const { ids } = tokenizer.encode(chat_template.render({
    messages: [{ role: "user", content: prompt }],
    tools: null,
    bos_token: config.bos_token,
    eos_token: config.eos_token,
    add_generation_prompt: true,
    enable_thinking: false,
  }));
  const inputIds = new Uint32Array(FLUX2_TEXT_SEQUENCE_LENGTH);
  const tokenCount = Math.min(inputIds.length, ids.length);
  inputIds.set(ids.length > tokenCount ? ids.slice(0, tokenCount) : ids);
  if (tokenCount < inputIds.length) {
    const padId = tokenizer.token_to_id(config.pad_token);
    if (padId === undefined) throw new Error("The FLUX.2 tokenizer has no padding token");
    inputIds.fill(padId, tokenCount);
  }
  return { inputIds, tokenCount, sourceTokenCount: ids.length };
}

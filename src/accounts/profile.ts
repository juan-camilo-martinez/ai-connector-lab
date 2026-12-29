import type { Thinking } from '../connector.ts';

/**
 * What is known of a model an account offers. `null` is "nobody said": an unknown price is not a price of zero, and a
 * capability nobody states is not one the model has.
 */
export interface ModelProfile {
  /** The name to ask the provider for. */
  id: string;
  /** Whether it writes text and nothing else, so a chat can use it. */
  chat: boolean | null;
  contextTokens: number | null;
  /** In US dollars per million tokens. */
  price: Price | null;
  tools: boolean | null;
  schemas: boolean | null;
  images: boolean | null;
  /** The Artificial Analysis intelligence index. */
  intelligence: number | null;
  /** The levels its thinking can be set to. */
  thinking: Thinking[] | null;
  /** Who made it, in the catalogue's words, and when it came out, in seconds. */
  maker: string | null;
  released: number | null;
}

export interface Price {
  input: number;
  output: number;
}

/** What an answer costs, with the three tokens read for each one written that a chat usually has. */
export function blended({ input, output }: Price): number {
  return (3 * input + output) / 4;
}

export const UNKNOWN: Omit<ModelProfile, 'id'> = {
  chat: null, contextTokens: null, price: null, tools: null, schemas: null, images: null, intelligence: null, thinking: null,
  maker: null, released: null,
};

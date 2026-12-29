import { listAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import type { Refusal, Scene } from './scene.ts';

export interface SimulatedRequest {
  path: string;
  headers: Record<string, string | undefined>;
  body: Json;
}

/** One provider's side of the wire. */
export interface Format {
  path: string;
  /** The credential the request carries. */
  credential(headers: SimulatedRequest['headers']): string | undefined;
  /** What is wrong with a request, in the words of a provider that answers 400, or null. */
  problem(request: SimulatedRequest, given: Given): string | null;
  /** The stream of an answer. The last events are left out where the scene cuts it. */
  stream(scene: Scene, model: string, given: Given): string[];
  refusal(kind: Refusal, credential: string): { status: number; body: unknown };
  /** What a request says, for the cases that check it. */
  read(body: Json): RequestFacts;
}

/** The reasoning a simulated provider gave, by the id of the first call it came with. */
export type Given = Map<string, string>;

export interface RequestFacts {
  model: string;
  results: { id: string; text: string }[];
  /** The schema, wherever the format carries it. */
  schema: unknown;
  tools: { name: string; description: string; schema: unknown }[];
  system: string;
  /** What the visitor wrote, one text for each message. */
  said: string[];
  /** The most tokens the answer may take. */
  limit: number | null;
}

export function textIn(content: unknown): string {
  return typeof content === 'string' ? content : listAt({ content }, 'content').map((part) => textAt(part, 'text')).join('');
}

export const sse = (event: Json): string => `data: ${JSON.stringify(event)}\n\n`;
export const namedSse = (event: Json): string => `event: ${String(event.type)}\n${sse(event)}`;

/** The fields a request carries that its format does not have. */
export function unknownField(body: Json, known: string[]): string | null {
  const field = Object.keys(body).find((key) => !known.includes(key));
  return field ? `Unknown parameter: '${field}'.` : null;
}

/** What a simulated model does with one request, in no provider's format. Each simulator tells it in its own. */
export interface Scene {
  /** The model reasons first, and its provider wants that reasoning back with the next request. */
  reasoning?: boolean;
  /** The pieces of the answer, as they are streamed. */
  text?: string[];
  calls?: SceneCall[];
  end?: 'complete' | 'length' | 'blocked';
  /** The connection closes before the answer ends. */
  cut?: boolean;
  /** The provider fails after the text. */
  failure?: boolean;
  /** The provider refuses the request with a status of its own. */
  refusal?: Refusal;
  /** The stream stays open after the text, until the client leaves. */
  hold?: boolean;
}

export interface SceneCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export type Refusal = 'credential' | 'credit' | 'limit' | 'model' | 'down';

/** The JSON of a call's arguments in pieces, cut where no field ends. */
export function pieces(text: string, size = 5): string[] {
  return text.match(new RegExp(`.{1,${size}}`, 'gsu')) ?? [];
}

export const USAGE = { input: 120, output: 30, cached: 20 };

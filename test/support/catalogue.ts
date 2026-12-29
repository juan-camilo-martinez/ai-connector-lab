import type { Json } from '../../src/json.ts';

interface Facts {
  /** Dollars per million tokens, read and written. */
  price: [number, number];
  intelligence?: number;
  writes?: string[];
  reads?: string[];
  supports?: string[];
  context?: number;
  expires?: string;
  /** The levels its thinking takes. */
  levels?: string[];
  /** When it came out, in seconds. */
  released?: number;
}

/** An entry in the shape of OpenRouter's public list. The models of the tests are made up, and so are their figures. */
export function catalogueEntry(id: string, facts: Facts): Json {
  return {
    id,
    canonical_slug: `${id}-20261211`,
    context_length: facts.context ?? 200_000,
    architecture: { input_modalities: facts.reads ?? ['text', 'image'], output_modalities: facts.writes ?? ['text'] },
    pricing: { prompt: String(facts.price[0] / 1e6), completion: String(facts.price[1] / 1e6) },
    supported_parameters: facts.supports ?? ['tools', 'structured_outputs'],
    expiration_date: facts.expires ?? null,
    created: facts.released ?? 1_790_000_000,
    reasoning: facts.levels ? { supported_efforts: facts.levels } : null,
    ...(facts.intelligence && { benchmarks: { artificial_analysis: { intelligence_index: facts.intelligence } } }),
  };
}

import { THINKING } from '../connector.ts';
import type { Fetch, Thinking } from '../connector.ts';
import { listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import type { ModelProfile, Price } from './profile.ts';

export const CATALOGUE_URL = 'https://openrouter.ai/api/v1/models';

/** What OpenRouter publishes of the models of every maker, for the accounts that only list names. */
export class Catalogue {
  readonly #byName = new Map<string, Omit<ModelProfile, 'id'>>();

  constructor(list: unknown, now = new Date()) {
    for (const entry of listAt(list, 'data')) {
      const id = textAt(entry, 'id');
      if (id.includes(':') || id.startsWith('~')) {
        continue;
      }
      const profile = profileOf(entry, now);
      // The public name wins over a dated one that another entry carries.
      this.#byName.set(nameOf(id), profile);
      const dated = nameOf(textAt(entry, 'canonical_slug'));
      this.#byName.set(dated, this.#byName.get(dated) ?? profile);
    }
  }

  /** What is published of a maker's model, whether the account lists it by its name or by a dated version of it. */
  find(maker: string, id: string): Omit<ModelProfile, 'id'> | undefined {
    const name = nameOf(`${maker}/${id}`);
    return this.#byName.get(name) ?? this.#byName.get(name.replace(/-(\d{4}-\d{2}-\d{2}|\d{8})$/, ''));
  }
}

/** Reads the public list. The request says nothing of the account: the models are matched here. */
export async function readCatalogue(send: Fetch = fetch): Promise<Catalogue> {
  const response = await send(CATALOGUE_URL, { signal: AbortSignal.timeout(15_000) });
  if (!response.ok) {
    throw new Error(`The catalogue answered HTTP ${response.status}`);
  }
  return new Catalogue(await response.json());
}

export function profileOf(entry: Json, now = new Date()): Omit<ModelProfile, 'id'> {
  const architecture = objectAt(entry, 'architecture');
  const parameters = Array.isArray(entry.supported_parameters) ? entry.supported_parameters : null;
  const retired = Date.parse(textAt(entry, 'expiration_date')) <= now.getTime();
  return {
    chat: retired ? false : onlyText(architecture.output_modalities),
    contextTokens: numberAt(entry, 'context_length'),
    price: priceOf(objectAt(entry, 'pricing')),
    tools: parameters && parameters.includes('tools'),
    schemas: parameters && parameters.includes('structured_outputs'),
    images: includes(architecture.input_modalities, 'image'),
    intelligence: numberAt(objectAt(objectAt(entry, 'benchmarks'), 'artificial_analysis'), 'intelligence_index'),
    thinking: levelsIn(objectAt(entry, 'reasoning').supported_efforts),
    maker: textAt(entry, 'id').split('/')[0] || null,
    released: numberAt(entry, 'created'),
  };
}

export function onlyText(modalities: unknown): boolean | null {
  return Array.isArray(modalities) ? modalities.length === 1 && modalities[0] === 'text' : null;
}

function levelsIn(list: unknown): Thinking[] | null {
  return Array.isArray(list) ? THINKING.filter((level) => list.includes(level)) : null;
}

export function includes(list: unknown, value: string): boolean | null {
  return Array.isArray(list) ? list.includes(value) : null;
}

// Dollars per token, as text. A model whose price changes with each request says -1.
function priceOf(pricing: Json): Price | null {
  const input = Number.parseFloat(textAt(pricing, 'prompt')) * 1e6;
  const output = Number.parseFloat(textAt(pricing, 'completion')) * 1e6;
  return input >= 0 && output >= 0 ? { input, output } : null;
}

// Makers write `claude-opus-5-6` where the catalogue writes `claude-opus-5.6`.
function nameOf(id: string): string {
  return id.toLowerCase().replaceAll(/[._]/g, '-');
}


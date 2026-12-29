import type { ProviderSession } from '@tensorpass/aiconnect';
import { WalletRequestError, refusalCodeOf } from '@tensorpass/aiconnect';
import { THINKING, createSession, detailOf, refusalOf } from '../connector.ts';
import type { AccountOptions, Thinking, Wire } from '../connector.ts';
import { anthropicWire } from '../connectors/anthropic.ts';
import { DEEPSEEK, OPENROUTER, chatWire } from '../connectors/chatCompletions.ts';
import type { Dialect } from '../connectors/chatCompletions.ts';
import { geminiWire } from '../connectors/gemini.ts';
import { grokWire, openAiWire } from '../connectors/openai.ts';
import { isObject, listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { includes, onlyText, profileOf } from './catalogue.ts';
import type { Catalogue } from './catalogue.ts';
import { UNKNOWN } from './profile.ts';
import type { ModelProfile } from './profile.ts';

/** An account a person connected: what answers with its models, and which ones it has. */
export interface Account {
  providerId: string;
  providerName: string;
  open(model: string, thinking?: Thinking): ProviderSession;
  /** Asks the provider for the account's models now, and completes them with the catalogue where one is given. */
  models(catalogue?: Catalogue): Promise<ModelProfile[]>;
}

/** Where a provider lists an account's models, and how it writes them. */
interface Listing {
  path: string;
  /** The path of the next page, or null at the last one. */
  next?(page: unknown): string | null;
  read(page: unknown): ModelProfile[];
  /** The name the catalogue gives the maker. OpenRouter's own list needs no completing. */
  maker?: string;
}

const PAGES = 20;

const anthropicListing: Listing = {
  path: '/v1/models?limit=1000',
  maker: 'anthropic',
  next: (page) => ((page as Json).has_more ? `/v1/models?limit=1000&after_id=${encodeURIComponent(textAt(page, 'last_id'))}` : null),
  read: (page) => listAt(page, 'data').map((model) => {
    const supports = (capability: string) => {
      const { supported } = objectAt(model.capabilities, capability);
      return typeof supported === 'boolean' ? supported : null;
    };
    return {
      ...UNKNOWN,
      id: textAt(model, 'id'),
      chat: textAt(model, 'lifecycle') !== 'retired',
      contextTokens: numberAt(model, 'max_input_tokens'),
      tools: true,
      schemas: supports('structured_outputs'),
      images: supports('image_input'),
      thinking: isObject(objectAt(model, 'capabilities').effort)
        ? THINKING.filter((level) => objectAt(objectAt(model.capabilities, 'effort'), level).supported === true) : null,
    };
  }),
};

// OpenAI gives only names, and lists the models that draw, speak and embed among the ones that chat.
const namesListing = (maker?: string): Listing => ({
  path: '/models',
  ...(maker && { maker }),
  read: (page) => listAt(page, 'data').map((model) => ({
    ...UNKNOWN,
    id: textAt(model, 'id'),
    chat: onlyText(model.output_modalities),
    contextTokens: numberAt(model, 'context_window') ?? numberAt(model, 'context_length'),
    images: includes(model.input_modalities, 'image'),
  })),
});

const geminiListing: Listing = {
  path: '/models?pageSize=1000',
  maker: 'google',
  next: (page) => {
    const token = textAt(page, 'nextPageToken');
    return token ? `/models?pageSize=1000&pageToken=${encodeURIComponent(token)}` : null;
  },
  read: (page) => listAt(page, 'models').map((model) => ({
    ...UNKNOWN,
    id: textAt(model, 'name').replace('models/', ''),
    // Its models that draw and speak generate content too, so this only rules the others out.
    chat: includes(model.supportedGenerationMethods, 'generateContent') === false ? false : null,
    contextTokens: numberAt(model, 'inputTokenLimit'),
  })),
};

// In US cents per 100 million tokens.
const GROK_PRICE = 1e-4;

const grokListing: Listing = {
  path: '/language-models',
  maker: 'x-ai',
  read: (page) => listAt(page, 'models').map((model) => {
    const input = numberAt(model, 'prompt_text_token_price');
    const output = numberAt(model, 'completion_text_token_price');
    return {
      ...UNKNOWN,
      id: textAt(model, 'id'),
      chat: onlyText(model.output_modalities),
      images: includes(model.input_modalities, 'image'),
      price: input === null || output === null ? null : { input: input * GROK_PRICE, output: output * GROK_PRICE },
    };
  }),
};

// What this account may use, which its privacy settings and its provider keys narrow.
const openRouterListing: Listing = {
  path: '/models/user',
  read: (page) => listAt(page, 'data').map((model) => {
    const id = textAt(model, 'id');
    // A batch variant answers hours later.
    return { id, ...profileOf(model), ...(id.endsWith(':batch') && { chat: false }) };
  }),
};

function account(wire: Wire, listing: Listing, options: AccountOptions): Account {
  return {
    providerId: wire.providerId,
    providerName: wire.providerName,
    open: (model, thinking) => createSession(wire, { ...options, model, thinking }),
    async models(catalogue) {
      const found: ModelProfile[] = [];
      let path: string | null = listing.path;
      for (let page = 0; path !== null && page < PAGES; page += 1) {
        const list = await readList(wire, path, options);
        found.push(...listing.read(list));
        path = listing.next?.(list) ?? null;
      }
      const { maker } = listing;
      return found.filter(({ id }) => id).map((model) => (
        maker && catalogue ? completed(model, catalogue.find(maker, model.id)) : model));
    },
  };
}

/** What the account says of its model wins over what the catalogue says. */
function completed(model: ModelProfile, published: Omit<ModelProfile, 'id'> | undefined): ModelProfile {
  if (!published) {
    return model;
  }
  return {
    id: model.id,
    chat: model.chat === false ? false : published.chat ?? model.chat,
    contextTokens: model.contextTokens ?? published.contextTokens,
    price: model.price ?? published.price,
    tools: model.tools ?? published.tools,
    schemas: model.schemas ?? published.schemas,
    images: model.images ?? published.images,
    intelligence: published.intelligence,
    thinking: model.thinking ?? published.thinking,
    maker: published.maker,
    released: published.released,
  };
}

async function readList(wire: Wire, path: string, options: AccountOptions): Promise<unknown> {
  const credential = (await options.credential()).trim();
  let response: Response;
  try {
    response = await (options.fetch ?? fetch)((options.baseUrl ?? wire.baseUrl) + path, {
      headers: wire.headers(credential), signal: AbortSignal.timeout(20_000),
    });
  } catch {
    throw new WalletRequestError(`${wire.providerName}: the list of models could not be read`, 502, undefined, 'provider_unreachable');
  }
  if (response.ok) {
    return response.json();
  }
  const { message, code } = refusalOf(await response.text());
  throw new WalletRequestError(
    detailOf(wire, message, credential), response.status, undefined,
    refusalCodeOf(response.status, wire.codeOf?.(response.status, message) ?? code),
  );
}

export const ACCOUNTS = {
  anthropic: (options: AccountOptions) => account(anthropicWire(), anthropicListing, options),
  openai: (options: AccountOptions) => account(openAiWire(), namesListing('openai'), options),
  google: (options: AccountOptions) => account(geminiWire(), geminiListing, options),
  xai: (options: AccountOptions) => account(grokWire(), grokListing, options),
  deepseek: (options: AccountOptions) => account(chatWire(DEEPSEEK), namesListing('deepseek'), options),
  openrouter: (options: AccountOptions) => account(chatWire(OPENROUTER), openRouterListing, options),
} satisfies Record<string, (options: AccountOptions) => Account>;

export type ProviderId = keyof typeof ACCOUNTS;

/** Any other provider, or a local server, that speaks Chat Completions and lists its models at `/models`. */
export function compatibleAccount(dialect: Dialect, options: AccountOptions): Account {
  return account(chatWire(dialect), namesListing(), options);
}

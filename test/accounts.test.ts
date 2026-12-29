import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { failureCodeOf } from '@tensorpass/aiconnect';
import { ACCOUNTS, compatibleAccount } from '../src/accounts/account.ts';
import type { ProviderId } from '../src/accounts/account.ts';
import { Catalogue } from '../src/accounts/catalogue.ts';
import type { ModelProfile } from '../src/accounts/profile.ts';
import { anthropicFormat } from '../src/simulators/anthropic.ts';
import { deepSeekFormat, openRouterFormat } from '../src/simulators/chatCompletions.ts';
import type { Format } from '../src/simulators/format.ts';
import { geminiFormat } from '../src/simulators/gemini.ts';
import { grokFormat, openAiFormat } from '../src/simulators/responses.ts';
import { simulate } from '../src/simulators/server.ts';
import { catalogueEntry } from './support/catalogue.ts';

const KEY = 'an-account-key';

const catalogue = new Catalogue({
  data: [
    catalogueEntry('anthropic/claude-large-9.1', { price: [4, 20], intelligence: 60 }),
    catalogueEntry('openai/gpt-large', { price: [8, 40], intelligence: 61 }),
    catalogueEntry('openai/gpt-draws', { price: [8, 15], writes: ['image', 'text'] }),
    catalogueEntry('google/gemini-gas', { price: [1.5, 7.5], intelligence: 55 }),
    catalogueEntry('google/gemini-sings', { price: [0, 0], writes: ['text', 'audio'] }),
    catalogueEntry('x-ai/grok-9', { price: [99, 99], intelligence: 34 }),
    catalogueEntry('deepseek/deepseek-v9', { price: [0.1, 0.3], intelligence: 40 }),
    catalogueEntry('openai/gpt-past', { price: [1, 2], expires: '2020-01-01' }),
  ],
});

const found = (models: ModelProfile[], id: string): ModelProfile => {
  const model = models.find((other) => other.id === id);
  assert.ok(model, `${id} was not detected`);
  return model;
};

interface Listed {
  provider: ProviderId;
  format: Format;
  lists: Record<string, unknown>;
  check(models: ModelProfile[]): void;
}

const LISTED: Listed[] = [
  {
    provider: 'anthropic',
    format: anthropicFormat,
    lists: {
      '/v1/models?limit=1000': {
        data: [{ id: 'claude-large-9-1', type: 'model', lifecycle: 'active', max_input_tokens: 1_000_000, capabilities: { structured_outputs: { supported: true }, image_input: { supported: true }, effort: { supported: true, low: { supported: true }, medium: { supported: false }, high: { supported: true } } } }],
        has_more: true, last_id: 'claude-large-9-1',
      },
      '/v1/models?limit=1000&after_id=claude-large-9-1': {
        data: [
          { id: 'claude-large-9-1-20260101', type: 'model', lifecycle: 'active', max_input_tokens: 200_000, capabilities: null },
          { id: 'claude-gone', type: 'model', lifecycle: 'retired', max_input_tokens: 1000, capabilities: null },
        ],
        has_more: false, last_id: 'claude-gone',
      },
    },
    check(models) {
      assert.deepEqual(found(models, 'claude-large-9-1'), {
        id: 'claude-large-9-1', chat: true, contextTokens: 1_000_000, price: { input: 4, output: 20 }, tools: true, schemas: true,
        images: true, intelligence: 60, thinking: ['low', 'high'], maker: 'anthropic', released: 1_790_000_000,
      });
      assert.equal(found(models, 'claude-large-9-1-20260101').intelligence, 60, 'a dated version was not recognised');
      assert.equal(found(models, 'claude-gone').chat, false);
    },
  },
  {
    provider: 'openai',
    format: openAiFormat,
    lists: { '/models': { object: 'list', data: ['gpt-large', 'gpt-large-2026-12-11', 'gpt-draws', 'embeds-things', 'gpt-past'].map((id) => ({ id, object: 'model', created: 1, owned_by: 'openai' })) } },
    check(models) {
      assert.equal(found(models, 'gpt-large').chat, true);
      assert.equal(found(models, 'gpt-large-2026-12-11').price?.output, 40);
      assert.equal(found(models, 'gpt-draws').chat, false);
      assert.equal(found(models, 'gpt-past').chat, false);
      assert.deepEqual(found(models, 'embeds-things'), {
        id: 'embeds-things', chat: null, contextTokens: null, price: null, tools: null, schemas: null, images: null, intelligence: null,
        thinking: null, maker: null, released: null,
      }, 'something was made up about a model nobody describes');
    },
  },
  {
    provider: 'google',
    format: geminiFormat,
    lists: {
      '/models?pageSize=1000': { models: [{ name: 'models/gemini-gas', inputTokenLimit: 1000, supportedGenerationMethods: ['generateContent'] }], nextPageToken: 'a b' },
      '/models?pageSize=1000&pageToken=a%20b': { models: [
        { name: 'models/gemini-sings', supportedGenerationMethods: ['generateContent'] },
        { name: 'models/gemini-embeds', supportedGenerationMethods: ['embedContent'] },
      ] },
    },
    check(models) {
      assert.equal(found(models, 'gemini-gas').chat, true);
      assert.equal(found(models, 'gemini-gas').contextTokens, 1000, "the account's own limit did not win");
      assert.equal(found(models, 'gemini-sings').chat, false);
      assert.equal(found(models, 'gemini-embeds').chat, false);
    },
  },
  {
    provider: 'xai',
    format: grokFormat,
    lists: { '/language-models': { models: [{ id: 'grok-9', input_modalities: ['text', 'image'], output_modalities: ['text'], prompt_text_token_price: 12_500, completion_text_token_price: 25_000 }] } },
    check(models) {
      const { price, images, intelligence } = found(models, 'grok-9');
      assert.deepEqual({ price, images, intelligence }, { price: { input: 1.25, output: 2.5 }, images: true, intelligence: 34 });
    },
  },
  {
    provider: 'deepseek',
    format: deepSeekFormat,
    lists: { '/models': { object: 'list', data: [{ id: 'deepseek-v9', object: 'model', owned_by: 'deepseek', context_window: 128_000, input_modalities: ['text'], output_modalities: ['text'] }] } },
    check(models) {
      const { chat, contextTokens, images, intelligence } = found(models, 'deepseek-v9');
      assert.deepEqual({ chat, contextTokens, images, intelligence }, { chat: true, contextTokens: 128_000, images: false, intelligence: 40 });
    },
  },
  {
    provider: 'openrouter',
    format: openRouterFormat,
    lists: { '/models/user': { data: [
      catalogueEntry('maker/model', { price: [1, 2], intelligence: 45 }),
      catalogueEntry('maker/model:batch', { price: [0.5, 1], intelligence: 45 }),
      catalogueEntry('openrouter/auto', { price: [-1e6, -1e6] }),
    ] } },
    check(models) {
      assert.deepEqual(found(models, 'maker/model').price, { input: 1, output: 2 });
      assert.equal(found(models, 'maker/model:batch').chat, false);
      assert.equal(found(models, 'openrouter/auto').price, null, 'a price that changes was read as a number');
    },
  },
];

describe('the models of an account', () => {
  for (const { provider, format, lists, check } of LISTED) {
    it(`are detected with a ${provider} account`, async () => {
      const server = await simulate(format, [], KEY, lists);
      try {
        const account = ACCOUNTS[provider]({ credential: () => KEY, baseUrl: server.baseUrl });
        check(await account.models(catalogue));
      } finally {
        await server.close();
      }
    });

    it(`are not read with a refused ${provider} key, which stays hidden`, async () => {
      const server = await simulate(format, [], KEY, lists);
      try {
        const account = ACCOUNTS[provider]({ credential: () => 'a-refused-key', baseUrl: server.baseUrl });
        await assert.rejects(account.models(catalogue), (error: Error) => {
          assert.ok(['account_signed_out', 'account_key_invalid'].includes(String(failureCodeOf(error))));
          return !error.message.includes('a-refused-key');
        });
      } finally {
        await server.close();
      }
    });
  }

  it('are detected with any other provider that lists them, such as a local server', async () => {
    const server = await simulate(deepSeekFormat, [], KEY, { '/models': { data: [{ id: 'local-model' }] } });
    try {
      const dialect = { providerId: 'local', providerName: 'My computer', baseUrl: server.baseUrl, schemas: true };
      const [model] = await compatibleAccount(dialect, { credential: () => KEY }).models(catalogue);
      assert.equal(model?.id, 'local-model');
      assert.equal(model.price, null);
    } finally {
      await server.close();
    }
  });
});

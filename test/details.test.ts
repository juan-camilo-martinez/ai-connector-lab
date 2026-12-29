import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { failureCodeOf } from '@tensorpass/aiconnect';
import type { ChatMessage, ChatRequest, ProviderSession, ToolDefinition } from '@tensorpass/aiconnect';
import { ACCOUNTS } from '../src/accounts/account.ts';
import { profileOf } from '../src/accounts/catalogue.ts';
import { SUBJECTS } from '../src/conformance/subjects.ts';
import type { ConnectorOptions } from '../src/connector.ts';
import { anthropicSession } from '../src/connectors/anthropic.ts';
import { openAiSession } from '../src/connectors/openai.ts';
import { deepSeekSession, openRouterSession } from '../src/connectors/chatCompletions.ts';
import { geminiSession } from '../src/connectors/gemini.ts';
import { listAt } from '../src/json.ts';
import type { Json } from '../src/json.ts';
import { assessmentOf } from '../src/router/judge.ts';
import { ladderOf } from '../src/router/roles.ts';
import { rulesJudge } from '../src/router/rules.ts';
import { anthropicFormat } from '../src/simulators/anthropic.ts';
import { simulate } from '../src/simulators/server.ts';
import { TurnMemory } from '../src/turnMemory.ts';
import { catalogueEntry } from './support/catalogue.ts';

const KEY = 'an-account-key';
const TOOL: ToolDefinition = { name: 'look', description: 'Looks.', inputSchema: { type: 'object', properties: {} } };
const PICTURE = 'data:image/png;base64,iVBORw0KGgo=';

/** The body each connector sends for a request, by the name of its provider. */
async function bodies(request: ChatRequest): Promise<Record<string, Json>> {
  const sent = await Promise.all(SUBJECTS.map(async ({ name, format, open }) => {
    const provider = await simulate(format, [{ text: ['ok'] }], KEY);
    try {
      await open({ baseUrl: provider.baseUrl, model: 'a-model', credential: () => KEY }).chat(request);
      return [name, provider.requests[0]!.body] as const;
    } finally {
      await provider.close();
    }
  }));
  return Object.fromEntries(sent);
}

describe('a request', () => {
  it('carries a picture in the form each provider reads', async () => {
    const sent = await bodies({ messages: [{ role: 'user', content: [{ type: 'text', text: 'What is it?' }, { type: 'image', url: PICTURE }] }] });
    for (const [name, body] of Object.entries(sent)) {
      assert.ok(JSON.stringify(body).includes('iVBORw0KGgo='), `${name} lost the picture`);
      assert.ok(JSON.stringify(body).includes('What is it?'), `${name} lost the text`);
    }
    assert.ok(JSON.stringify(sent.Claude).includes('"media_type":"image/png"'));
    for (const name of ['DeepSeek', 'OpenRouter']) {
      assert.deepEqual(listAt(sent[name], 'messages').at(-1)?.content, [
        { type: 'text', text: 'What is it?' }, { type: 'image_url', image_url: { url: PICTURE } },
      ]);
    }
    // Without it, these providers never say what an answer used.
    assert.deepEqual([sent.DeepSeek?.stream_options, sent.OpenRouter?.stream_options], [{ include_usage: true }, { include_usage: true }]);
    assert.ok(JSON.stringify(sent.Gemini).includes('"mime_type":"image/png"'));
  });

  it('carries the temperature where the provider takes one, also when it is zero', async () => {
    const sent = await bodies({ messages: [{ role: 'user', content: 'hi' }], options: { temperature: 0, topP: 0.5 } });
    const own = ({ temperature, top_p }: Json) => [temperature, top_p];
    assert.deepEqual([own(sent.DeepSeek!), own(sent.OpenRouter!), own(sent.Gemini?.generation_config as Json)], [[0, 0.5], [0, 0.5], [0, 0.5]]);
    assert.deepEqual([own(sent.Claude!), own(sent.OpenAI!), own(sent.Grok!)], Array(3).fill([undefined, undefined]));
  });

  it('tells each provider how long to think in its own words', async () => {
    const messages: ChatMessage[] = [{ role: 'user', content: 'hi' }];
    const asked = async (thinking?: 'low') => Object.fromEntries(await Promise.all(SUBJECTS.map(async ({ name, format, open }) => {
      const provider = await simulate(format, [{ text: ['ok'] }], KEY);
      try {
        await open({ baseUrl: provider.baseUrl, model: 'a-model', credential: () => KEY, thinking }).chat({ messages });
        assert.deepEqual(provider.problems, [], name);
        const { output_config: claude, reasoning, generation_config: gemini, reasoning_effort: chat } = provider.requests[0]!.body;
        return [name, claude ?? reasoning ?? gemini ?? chat];
      } finally {
        await provider.close();
      }
    })));
    assert.deepEqual(await asked('low'), {
      Claude: { effort: 'low' }, OpenAI: { effort: 'low' }, Grok: { effort: 'low' }, Gemini: { thinking_level: 'low' }, DeepSeek: 'low', OpenRouter: 'low',
    });
    assert.ok(Object.values(await asked()).every((level) => level === undefined));
  });

  it('carries a schema where its provider takes one, and in the instructions where it does not', async () => {
    const schema = { type: 'object', properties: {} };
    const sent = await bodies({ messages: [{ role: 'user', content: 'hi' }], options: { responseFormat: { type: 'json', name: 'x', schema } } });
    assert.equal((sent.OpenRouter?.response_format as Json).type, 'json_schema');
    assert.deepEqual(sent.DeepSeek?.response_format, { type: 'json_object' });
  });

  it('asks for one call at a time only where the site does', async () => {
    const messages = [{ role: 'user' as const, content: 'hi' }];
    const one = await bodies({ messages, tools: [TOOL], options: { parallelToolCalls: false } });
    const many = await bodies({ messages, tools: [TOOL] });
    for (const name of ['OpenAI', 'Grok', 'DeepSeek', 'OpenRouter']) {
      assert.equal(one[name]?.parallel_tool_calls, false, name);
      assert.ok(!('parallel_tool_calls' in many[name]!), name);
    }
    assert.deepEqual(one.Claude?.tool_choice, { type: 'auto', disable_parallel_tool_use: true });
    assert.deepEqual(many.Claude?.tool_choice, { type: 'auto' });
  });

  it('for JSON without a schema, or after an empty answer, is one its provider takes', async () => {
    const messages: ChatMessage[] = [{ role: 'user', content: 'hi' }, { role: 'assistant', content: '' }, { role: 'user', content: 'and?' }];
    for (const { name, format, open } of SUBJECTS) {
      const provider = await simulate(format, [{ text: ['{}'] }], KEY);
      try {
        const session = open({ baseUrl: provider.baseUrl, model: 'a-model', credential: () => KEY });
        await session.chat({ messages, options: { responseFormat: { type: 'json' } } });
        assert.deepEqual(provider.problems, [], name);
      } finally {
        await provider.close();
      }
    }
  });

  it('with a file is refused before it leaves', async () => {
    for (const { name, open } of SUBJECTS) {
      const session = open({ baseUrl: 'http://127.0.0.1:9', model: 'a-model', credential: () => KEY });
      await assert.rejects(
        session.chat({ messages: [{ role: 'user', content: [{ type: 'file', name: 'a.pdf', url: 'data:application/pdf;base64,AA==' }] }] }),
        (error) => failureCodeOf(error) === 'provider_refused', name,
      );
    }
  });
});

describe('an answer', () => {
  it('fails when an event in the middle of it cannot be read', async () => {
    for (const { name, open } of SUBJECTS) {
      const session = open({
        baseUrl: 'http://unused.test', model: 'a-model', credential: () => KEY,
        fetch: async () => new Response('data: {"half":\n\ndata: [DONE]\n\n'),
      });
      await assert.rejects(session.chat({ messages: [{ role: 'user', content: 'hi' }] }), (error: Error) => /not JSON/.test(error.message), name);
    }
  });

  it('ends when its provider goes silent', async () => {
    const { open, format } = SUBJECTS[0]!;
    const provider = await simulate(format, [{ text: ['One '], hold: true }], KEY);
    try {
      const session = open({ baseUrl: provider.baseUrl, model: 'a-model', credential: () => KEY, silenceMs: 200 });
      await assert.rejects(session.chat({ messages: [{ role: 'user', content: 'hi' }] }), (error) => failureCodeOf(error) === 'answer_interrupted');
    } finally {
      await provider.close();
    }
  });
});

describe('what a provider signed', () => {
  /** The bodies sent for each request, where every answer is the same text with reasoning of its own. */
  const recorded = (reasoning: (count: number) => string) => {
    const sent: Json[] = [];
    const session = deepSeekSession({
      model: 'a-model', credential: () => KEY,
      fetch: async (_url, init) => {
        sent.push(JSON.parse(String(init.body)) as Json);
        return new Response(`data: {"choices":[{"delta":{"reasoning_content":"${reasoning(sent.length)}","content":"Yes."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`);
      },
    });
    return { sent, session };
  };
  const reasoningIn = (body: Json | undefined) => listAt(body, 'messages').flatMap(({ reasoning_content: own }) => (own ? [own] : []));

  it('never reaches another chat of the same account', async () => {
    const { sent, session } = recorded((count) => `chat ${count}`);
    const chats: ChatMessage[][] = [[{ role: 'user', content: 'Is it open?' }], [{ role: 'user', content: 'Is it a secret?' }]];
    for (const chat of chats) {
      chat.push((await session.chat({ messages: chat })).message, { role: 'user', content: 'And now?' });
    }
    await session.chat({ messages: chats[0]! });
    assert.deepEqual(reasoningIn(sent[2]), ['chat 1']);
  });

  it('goes back to its own turn when two answers are equal', async () => {
    const { sent, session } = recorded((count) => `turn ${count}`);
    const chat: ChatMessage[] = [{ role: 'user', content: 'Sure?' }];
    for (let turn = 0; turn < 2; turn += 1) {
      chat.push((await session.chat({ messages: chat })).message, { role: 'user', content: 'Sure?' });
    }
    await session.chat({ messages: chat });
    assert.deepEqual(reasoningIn(sent[2]), ['turn 1', 'turn 2']);
  });
});

describe('an answer in an unusual shape', () => {
  const answering = (open: (options: ConnectorOptions) => ProviderSession, events: unknown[]) => open({
    model: 'a-model', credential: () => KEY, fetch: async () => new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('')),
  }).chat({ messages: [{ role: 'user', content: 'hi' }] });
  const chunk = (delta: Json, finish_reason: string | null = null) => ({ choices: [{ index: 0, delta, finish_reason }] });

  it('keeps its calls where the server ends them with `stop` or numbers none', async () => {
    const { message, finishReason } = await answering(deepSeekSession, [
      chunk({ tool_calls: [{ id: 'a', function: { name: 'look', arguments: '{"x"' } }] }),
      chunk({ tool_calls: [{ function: { arguments: ':1}' } }] }),
      chunk({ tool_calls: [{ id: 'b', function: { name: 'look', arguments: '{}' } }] }, 'stop'),
    ]);
    assert.equal(finishReason, 'toolCalls');
    assert.deepEqual(message.toolCalls, [{ id: 'a', name: 'look', arguments: { x: 1 } }, { id: 'b', name: 'look', arguments: {} }]);
  });

  it('that a policy refuses reads as refused, and one the provider fails as an outage', async () => {
    const wires: [string, (options: ConnectorOptions) => ProviderSession, (code: string) => Json, string][] = [
      ['Claude', anthropicSession, (type) => ({ type: 'error', error: { type, message: 'no' } }), 'overloaded_error'],
      ['OpenAI', openAiSession, (code) => ({ type: 'response.failed', response: { error: { code, message: 'no' } } }), 'server_error'],
      ['Gemini', geminiSession, (code) => ({ event_type: 'error', error: { code, message: 'no' } }), 'service_unavailable'],
      ['DeepSeek', deepSeekSession, (code) => ({ error: { code, message: 'no' } }), 'server_error'],
    ];
    for (const [name, open, event, outage] of wires) {
      await assert.rejects(answering(open, [event('a_new_policy')]), (error) => failureCodeOf(error) === 'provider_refused', name);
      await assert.rejects(answering(open, [event(outage)]), (error) => failureCodeOf(error) === 'provider_down', name);
    }
  });

  it('from Gemini that asks to be continued is not a finished one', async () => {
    const end = (status: string) => [{ event_type: 'interaction.completed', interaction: { status } }];
    assert.equal((await answering(geminiSession, end('requires_continuation'))).finishReason, 'length');
    assert.equal((await answering(geminiSession, end('completed'))).finishReason, 'stop');
    await assert.rejects(answering(geminiSession, end('a-new-status')));
  });
});

it('a key pasted with a line break stays out of the errors', async () => {
  const session = deepSeekSession({
    model: 'a-model', credential: () => `${KEY}\n`, fetch: async () => Response.json({ error: { message: `Bad key ${KEY}` } }, { status: 401 }),
  });
  await assert.rejects(session.chat({ messages: [{ role: 'user', content: 'hi' }] }), (error: Error) => !error.message.includes(KEY));
});

it('an instruction to call a tool reaches Claude, which takes no forced choice', async () => {
  const sent = await bodies({ messages: [{ role: 'user', content: 'hi' }], tools: [TOOL], options: { toolChoice: 'required' } });
  assert.match(String(sent.Claude?.system), /Call one of the tools/);
  assert.equal(sent.OpenAI?.tool_choice, 'required');
});

it('the reasoning OpenRouter streams in pieces goes back whole', async () => {
  const sent: Json[] = [];
  const piece = (detail: Json) => `data: ${JSON.stringify({ choices: [{ delta: { reasoning_details: [{ index: 0, type: 'reasoning.summary', ...detail }] } }] })}\n\n`;
  const session = openRouterSession({
    model: 'a-model', credential: () => KEY,
    fetch: async (_url, init) => {
      sent.push(JSON.parse(String(init.body)) as Json);
      return new Response(`${piece({ summary: 'One, ' })}${piece({ summary: 'two.', id: 'r1' })}data: {"choices":[{"delta":{"content":"Yes."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`);
    },
  });
  const chat: ChatMessage[] = [{ role: 'user', content: 'Sure?' }];
  chat.push((await session.chat({ messages: chat })).message, { role: 'user', content: 'Sure?' });
  await session.chat({ messages: chat });
  assert.deepEqual(listAt(sent[1], 'messages')[1]?.reasoning_details, [{ index: 0, type: 'reasoning.summary', summary: 'One, two.', id: 'r1' }]);
});

it('a price that changes with each request is not known', () => {
  assert.equal(profileOf(catalogueEntry('a/router', { price: [-1e6, 5] })).price, null);
  assert.equal(profileOf(catalogueEntry('a/router', { price: [5, -1e6] })).price, null);
});

describe('a role', () => {
  const needs = { tools: false, schema: false, images: false, tokens: 0 };
  const model = (id: string, price: [number, number], intelligence?: number) => (
    { id, ...profileOf(catalogueEntry(id, { price, ...(intelligence && { intelligence }) })) });

  it('goes to a free variant only where a person allows it', () => {
    const models = [model('a/paid', [1, 1], 40), model('a/paid:free', [0, 0], 40)];
    assert.equal(ladderOf(models, needs)?.roles.fast.id, 'a/paid');
    assert.equal(ladderOf(models, needs, { allowFree: true })?.roles.fast.id, 'a/paid:free');
  });

  it('never goes to a model whose price nobody knows while another one can answer', () => {
    const unknown = { ...model('a/mystery', [1, 1], 99), price: null };
    assert.equal(ladderOf([unknown, model('a/known', [1, 1], 40)], needs)?.roles.strong.id, 'a/known');
  });

  it('goes to a model that reads the whole conversation', () => {
    const models = [{ ...model('a/short', [1, 1], 60), contextTokens: 1000 }, { ...model('a/long', [2, 2], 40), contextTokens: 9000 }];
    assert.equal(ladderOf(models, { ...needs, tokens: 1000 })?.roles.strong.id, 'a/short');
    assert.equal(ladderOf(models, { ...needs, tokens: 1001 })?.roles.strong.id, 'a/long');
    assert.equal(ladderOf(models, { ...needs, tokens: 9001 }), null);
  });
});

describe('a judge', () => {
  it('is believed only when its answer makes sense', () => {
    const good = { effort: 'medium', confidence: 1, stakes: 0 };
    assert.deepEqual(assessmentOf(good), good);
    for (const bad of [{ ...good, confidence: 1.1 }, { ...good, stakes: -0.1 }, { ...good, stakes: '1' }, { ...good, effort: 'easy' }, null, []]) {
      assert.throws(() => assessmentOf(bad), JSON.stringify(bad));
    }
  });

  it('made of rules takes no word for a greeting because it starts like one', async () => {
    for (const message of ['HIV test came back positive, what now?', 'His heart stopped, what do I do?', 'Hice un pago doble, ¿lo recupero?']) {
      const { effort, confidence, stakes } = await rulesJudge({ message, before: '' });
      assert.ok(effort !== 'trivial' || confidence < 0.6 || stakes >= 0.5, message);
    }
    assert.equal((await rulesJudge({ message: 'Hola!', before: '' })).effort, 'trivial');
  });

  it('made of rules weighs what a short reply agrees to', async () => {
    assert.equal((await rulesJudge({ message: 'yes', before: 'Shall I delete your account?' })).stakes, 1);
    assert.equal((await rulesJudge({ message: 'yes', before: 'Shall I show more shoes?' })).stakes, 0);
  });
});

it("Claude's own list is enough without the catalogue", async () => {
  const list = { data: [{ id: 'claude-x', lifecycle: 'active', max_input_tokens: 1000, capabilities: { structured_outputs: { supported: false }, image_input: { supported: true } } }], has_more: false };
  const server = await simulate(anthropicFormat, [], KEY, { '/v1/models?limit=1000': list });
  try {
    const [model] = await ACCOUNTS.anthropic({ credential: () => KEY, baseUrl: server.baseUrl }).models();
    assert.deepEqual([model?.chat, model?.schemas, model?.images, model?.price], [true, false, true, null]);
  } finally {
    await server.close();
  }
});

it('two turns with the same words and other calls are kept apart', () => {
  const memory = new TurnMemory<string>();
  const turn = (id: string): ChatMessage[] => [
    { role: 'user', content: 'hi' }, { role: 'assistant', content: '', toolCalls: [{ id, name: 'look', arguments: {} }] },
  ];
  memory.save(turn('a'), 'first');
  memory.save(turn('b'), 'second');
  assert.deepEqual(memory.findAll(turn('a')), [undefined, 'first']);
  assert.deepEqual(memory.findAll([{ role: 'system', content: 'Renewed.' }, ...turn('b')]).at(-1), 'second');
});

it('the memory of turns forgets the ones nobody uses first', () => {
  const memory = new TurnMemory<string>({ limit: 2 });
  const turn = (content: string): ChatMessage[] => [{ role: 'user', content }];
  memory.save(turn('a'), 'a');
  memory.save(turn('b'), 'b');
  memory.findAll(turn('a'));
  memory.save(turn('c'), 'c');
  assert.deepEqual(['a', 'b', 'c'].map((name) => memory.findAll(turn(name))[0]), ['a', undefined, 'c']);
});

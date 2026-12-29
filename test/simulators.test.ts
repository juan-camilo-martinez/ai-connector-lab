// The simulated providers and the connectors share an author, so the providers' own libraries read the simulators too.
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import Anthropic from '@anthropic-ai/sdk';
import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';
import { anthropicFormat } from '../src/simulators/anthropic.ts';
import { deepSeekFormat, openRouterFormat } from '../src/simulators/chatCompletions.ts';
import { geminiFormat } from '../src/simulators/gemini.ts';
import { grokFormat, openAiFormat } from '../src/simulators/responses.ts';
import type { Format } from '../src/simulators/format.ts';
import type { Scene } from '../src/simulators/scene.ts';
import { simulate } from '../src/simulators/server.ts';
import type { Simulator } from '../src/simulators/server.ts';

const KEY = 'a-test-key';
const ARGUMENTS = { product: 'café ☕' };
const SCENE: Scene = { reasoning: true, text: ['Déjame ', 'mirar ☕.'], calls: [{ id: 'call_1', name: 'get_price', arguments: ARGUMENTS }] };
const PARAMETERS = { type: 'object', properties: { product: { type: 'string' } } } as const;

async function on(format: Format, scene: Scene, run: (provider: Simulator) => Promise<void>): Promise<void> {
  const provider = await simulate(format, [scene], KEY);
  try {
    await run(provider);
    assert.deepEqual(provider.problems, []);
  } finally {
    await provider.close();
  }
}

describe("the providers' own libraries", () => {
  it('Anthropic reads the simulated Claude', () => on(anthropicFormat, SCENE, async ({ baseUrl }) => {
    const client = new Anthropic({ apiKey: KEY, baseURL: baseUrl, maxRetries: 0 });
    const message = await client.messages.stream({
      model: 'claude-haiku-5-5', max_tokens: 1000, messages: [{ role: 'user', content: 'hi' }],
      tools: [{ name: 'get_price', input_schema: { ...PARAMETERS } }],
    }).finalMessage();
    assert.deepEqual(message.content.map((block) => block.type), ['thinking', 'text', 'tool_use']);
    const [, text, call] = message.content;
    assert.ok(text?.type === 'text' && call?.type === 'tool_use');
    assert.equal(text.text, 'Déjame mirar ☕.');
    assert.deepEqual(call.input, ARGUMENTS);
    assert.equal(message.stop_reason, 'tool_use');
  }));

  for (const [name, format] of [['OpenAI', openAiFormat], ['Grok', grokFormat]] as const) {
    it(`OpenAI reads the simulated ${name}`, () => on(format, SCENE, async ({ baseUrl }) => {
      const client = new OpenAI({ apiKey: KEY, baseURL: baseUrl, maxRetries: 0 });
      const response = await client.responses.stream({
        model: 'a-model', input: [{ role: 'user', content: 'hi' }],
        tools: [{ type: 'function', name: 'get_price', parameters: { ...PARAMETERS }, strict: false }],
      }).finalResponse();
      assert.equal(response.output_text, 'Déjame mirar ☕.');
      const call = response.output.find((item) => item.type === 'function_call');
      assert.deepEqual(JSON.parse(call?.arguments ?? ''), ARGUMENTS);
    }));
  }

  for (const [name, format] of [['DeepSeek', deepSeekFormat], ['OpenRouter', openRouterFormat]] as const) {
    it(`OpenAI reads the simulated ${name}`, () => on(format, SCENE, async ({ baseUrl }) => {
      const client = new OpenAI({ apiKey: KEY, baseURL: baseUrl, maxRetries: 0 });
      const completion = await client.chat.completions.stream({
        model: 'a-model', messages: [{ role: 'user', content: 'hi' }], stream_options: { include_usage: true },
        tools: [{ type: 'function', function: { name: 'get_price', parameters: { ...PARAMETERS } } }],
      }).finalChatCompletion();
      const choice = completion.choices[0];
      assert.equal(choice?.message.content, 'Déjame mirar ☕.');
      assert.equal(choice?.finish_reason, 'tool_calls');
      const call = choice?.message.tool_calls?.[0];
      assert.ok(call?.type === 'function');
      assert.deepEqual(JSON.parse(call.function.arguments), ARGUMENTS);
    }));
  }

  it('Google reads the simulated Gemini', () => on({ ...geminiFormat, path: '/v1/interactions' }, SCENE, async ({ baseUrl }) => {
    const client = new GoogleGenAI({ apiKey: KEY, httpOptions: { baseUrl } });
    const stream = await client.interactions.create({
      model: 'gemini-helium', store: false, stream: true, input: [{ type: 'user_input', content: [{ type: 'text', text: 'hi' }] }],
      tools: [{ type: 'function', name: 'get_price', parameters: { ...PARAMETERS } }],
    });
    let text = '';
    let input = '';
    let status: string | undefined;
    for await (const event of stream) {
      if (event.event_type === 'step.delta' && event.delta.type === 'text') {
        text += event.delta.text;
      } else if (event.event_type === 'step.delta' && event.delta.type === 'arguments_delta') {
        input += event.delta.arguments;
      } else if (event.event_type === 'interaction.completed') {
        status = event.interaction.status;
      }
    }
    assert.equal(text, 'Déjame mirar ☕.');
    assert.deepEqual(JSON.parse(input), ARGUMENTS);
    assert.equal(status, 'requires_action');
  }));
});

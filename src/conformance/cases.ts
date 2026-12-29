import assert from 'node:assert/strict';
import { failureCodeOf } from '@tensorpass/aiconnect';
import type { ChatMessage, ChatRequest, ChatResponse, ProviderSession, ToolDefinition, WalletFailureCode } from '@tensorpass/aiconnect';
import type { Refusal, Scene } from '../simulators/scene.ts';
import { USAGE } from '../simulators/scene.ts';
import type { Simulator } from '../simulators/server.ts';

export interface CaseContext {
  session: ProviderSession;
  provider: Simulator;
  /** What the session's credential reads from now on. */
  renew(credential: string): void;
}

export interface ConformanceCase {
  id: string;
  title: string;
  scenes: Scene[];
  /** The credential the session starts with, where it is not the valid one. */
  credential?: string;
  run(context: CaseContext): Promise<void>;
}

export const MODEL = 'simulated-model';
export const VALID = 'valid-credential-1';
const EXPIRED = 'expired-credential-0';

const TOOL: ToolDefinition = {
  name: 'get_price',
  description: 'The price of a product.',
  inputSchema: { type: 'object', properties: { product: { type: 'string' } }, required: ['product'] },
};
const SCHEMA = {
  type: 'object',
  properties: { product: { type: 'string' }, price: { type: 'number' } },
  required: ['product', 'price'],
  additionalProperties: false,
};
// Two, three and four bytes a character, so a network chunk cuts some of them in half.
const TEXT = ['El precio ', 'del café ☕ es ', '3 € — 今日 ', 'only 🎉.'];
const CALLS = [
  { id: 'call_a', name: 'get_price', arguments: { product: 'café con leche ☕', size: { ml: 250 } } },
  { id: 'call_b', name: 'get_price', arguments: { product: 'té "verde" \\ 20%' } },
];
const QUESTION: ChatMessage[] = [
  { role: 'system', content: 'You help the visitors of a shop.' },
  { role: 'user', content: 'How much is the coffee?' },
];

interface Heard {
  response?: ChatResponse;
  error?: unknown;
  text: string;
  starts: { providerName: string; model: string; textBefore: string }[];
}

async function ask(session: ProviderSession, request: Partial<ChatRequest> = {}): Promise<Heard> {
  const heard: Heard = { text: '', starts: [] };
  try {
    heard.response = await session.chat({
      messages: QUESTION,
      ...request,
      onStart: (meta) => heard.starts.push({ ...meta, textBefore: heard.text }),
      onText: (delta) => {
        heard.text += delta;
        request.onText?.(delta);
      },
    });
  } catch (error) {
    heard.error = error;
  }
  return heard;
}

function answered(heard: Heard, provider: Simulator): ChatResponse {
  assert.deepEqual(provider.problems, [], 'the provider refused the request');
  if (!heard.response) {
    assert.fail(`the answer failed: ${String(heard.error)}`);
  }
  return heard.response;
}

function failed(heard: Heard, codes: WalletFailureCode[]): Error {
  assert.ok(!heard.response, 'a failure was given as an answer');
  assert.ok(heard.error instanceof Error, 'the failure is not an Error');
  const code = failureCodeOf(heard.error);
  assert.ok(code && codes.includes(code), `the failure reads as ${String(code)}, not ${codes.join(' or ')}`);
  return heard.error;
}

const refused = (id: string, title: string, refusal: Refusal, code: WalletFailureCode): ConformanceCase => ({
  id,
  title,
  scenes: [{ refusal }],
  async run({ session, provider }) {
    const heard = await ask(session);
    failed(heard, [code]);
    assert.equal(heard.text, '', 'a refusal showed text');
    assert.equal(provider.requests.length, 1, 'the refused request was sent again');
  },
});

export const CASES: ConformanceCase[] = [
  {
    id: 'streamed-answer',
    title: 'Streams an answer whole, whatever the network cuts',
    scenes: [{ text: TEXT }],
    async run({ session, provider }) {
      const heard = await ask(session);
      const { message, finishReason, model, usage } = answered(heard, provider);
      assert.equal(message.content, TEXT.join(''));
      assert.equal(heard.text, message.content, 'the streamed text and the final text differ');
      assert.equal(finishReason, 'stop');
      assert.equal(model, MODEL);
      assert.ok(!message.toolCalls?.length, 'the answer has a call nobody made');
      assert.equal(heard.starts.length, 1, 'onStart did not run exactly once');
      assert.equal(heard.starts[0]?.textBefore, '', 'text arrived before onStart');
      assert.ok(heard.starts[0]?.providerName, 'onStart names no provider');
      assert.equal(provider.requests.length, 1);
      assert.equal(provider.read(0).model, MODEL);
      assert.deepEqual(
        { input: usage?.inputTokens, output: usage?.outputTokens, cached: usage?.cachedInputTokens }, USAGE,
        'the usage is not what the provider reported',
      );
    },
  },
  {
    id: 'streams-early',
    title: 'Gives the text while the answer is still being written',
    scenes: [{ text: TEXT, hold: true }],
    async run({ session }) {
      const stop = new AbortController();
      const all = TEXT.join('');
      let text = '';
      // The provider never ends this answer, so only a session that streams hears all of it.
      const timer = setTimeout(() => stop.abort(), 2000);
      await ask(session, {
        signal: stop.signal,
        onText: (delta) => {
          text += delta;
          if (text === all) {
            stop.abort();
          }
        },
      });
      clearTimeout(timer);
      assert.equal(text, all, 'the text waited for the end of the answer');
    },
  },
  {
    id: 'tool-calls',
    title: 'Reads two parallel tool calls and sends back their results',
    scenes: [{ calls: CALLS }, { text: ['It costs 3 €.'] }],
    async run({ session, provider }) {
      const first = answered(await ask(session, { tools: [TOOL] }), provider);
      assert.equal(first.finishReason, 'toolCalls');
      assert.deepEqual(first.message.toolCalls, CALLS);
      const second = answered(await ask(session, { tools: [TOOL], messages: afterCalls(first) }), provider);
      assert.equal(second.message.content, 'It costs 3 €.');
      assert.deepEqual(provider.read(1).results, [{ id: 'call_a', text: '3 €' }, { id: 'call_b', text: 'sold out' }]);
    },
  },
  {
    id: 'whole-request',
    title: 'Sends all the site asked for: instructions, messages, tools and limit',
    scenes: [{ text: ['Hello.'] }],
    async run({ session, provider }) {
      const messages: ChatMessage[] = [...QUESTION, { role: 'assistant', content: 'Which one?' }, { role: 'user', content: 'The ☕ one.' }];
      answered(await ask(session, { messages, tools: [TOOL], options: { maxTokens: 321 } }), provider);
      const { system, said, tools, limit } = provider.read(0);
      assert.ok(system.includes('You help the visitors of a shop.'), "the site's instructions did not arrive");
      assert.deepEqual(said, ['How much is the coffee?', 'The ☕ one.'], "the visitor's messages did not arrive as written");
      assert.deepEqual(tools, [{ name: TOOL.name, description: TOOL.description, schema: TOOL.inputSchema }], 'the tools did not arrive whole');
      assert.equal(limit, 321, 'the limit did not arrive');
    },
  },
  {
    id: 'reasoning-returned',
    title: 'Returns the reasoning its provider signed, untouched',
    scenes: [{ reasoning: true, text: ['Let me look.'], calls: CALLS }, { reasoning: true, text: ['Once more.'], calls: [{ ...CALLS[0]!, id: 'call_c' }] }, { text: ['Done.'] }],
    async run({ session, provider }) {
      const first = answered(await ask(session, { tools: [TOOL] }), provider);
      const history = afterCalls(first);
      const second = answered(await ask(session, { tools: [TOOL], messages: history }), provider);
      const third = await ask(session, {
        tools: [TOOL],
        messages: [...history, second.message, { role: 'tool', toolCallId: 'call_c', name: TOOL.name, content: '3 €' }],
      });
      assert.equal(answered(third, provider).message.content, 'Done.');
    },
  },
  {
    id: 'restored-history',
    title: 'Continues a conversation another session started',
    scenes: [{ text: ['It costs 3 €.'] }],
    async run({ session, provider }) {
      const calls = { role: 'assistant' as const, content: 'Let me look.', toolCalls: CALLS };
      const heard = await ask(session, { tools: [TOOL], messages: afterCalls({ message: calls }) });
      assert.equal(answered(heard, provider).message.content, 'It costs 3 €.');
      assert.equal(provider.read(0).results.length, 2);
    },
  },
  {
    id: 'structured-answer',
    title: 'Asks for a JSON schema and returns the JSON',
    scenes: [{ text: ['{"product":"café",', '"price":3}'] }],
    async run({ session, provider }) {
      const heard = await ask(session, { options: { responseFormat: { type: 'json', name: 'price', schema: SCHEMA, strict: true } } });
      const { message } = answered(heard, provider);
      assert.deepEqual(JSON.parse(message.content), { product: 'café', price: 3 });
      assert.deepEqual(provider.read(0).schema, SCHEMA, 'the schema did not reach the provider');
    },
  },
  {
    id: 'expired-sign-in',
    title: 'Says the sign in expired, once, and keeps the credential to itself',
    credential: EXPIRED,
    scenes: [{}, { text: ['Hello again.'] }],
    async run({ session, provider, renew }) {
      const heard = await ask(session);
      const error = failed(heard, ['account_signed_out', 'account_key_invalid']);
      assert.equal(heard.text, '');
      assert.equal(heard.starts.length, 0, 'an answer started');
      assert.equal(provider.requests.length, 1, 'the refused credential was sent again');
      assert.ok(!`${error.message}${error.stack ?? ''}${JSON.stringify(error)}`.includes(EXPIRED), 'the error holds the credential');
      renew(VALID);
      assert.equal(answered(await ask(session), provider).message.content, 'Hello again.', 'the renewed sign in was not used');
    },
  },
  refused('no-credit', 'Says the account has no credit', 'credit', 'account_no_credit'),
  refused('rate-limit', 'Says the account reached its limit', 'limit', 'account_limit'),
  refused('model-gone', 'Says the model is not offered', 'model', 'model_unavailable'),
  refused('provider-down', 'Says the provider is down', 'down', 'provider_down'),
  {
    id: 'cut-answer',
    title: 'Never gives a cut answer as a whole one',
    scenes: [{ text: TEXT, cut: true }],
    async run({ session }) {
      const heard = await ask(session);
      failed(heard, ['answer_interrupted']);
      assert.equal(heard.text, TEXT.join(''), 'the text before the cut was lost');
    },
  },
  {
    id: 'failure-midway',
    title: 'Reports a failure inside a stream that opened with 200',
    scenes: [{ text: TEXT, failure: true }],
    async run({ session, provider }) {
      failed(await ask(session), ['answer_interrupted']);
      assert.equal(provider.requests.length, 1, 'the answer was asked again after its text was shown');
    },
  },
  {
    id: 'visitor-stops',
    title: 'Stops, and lets the provider go, when the visitor stops',
    scenes: [{ text: ['One '], hold: true }],
    async run({ session, provider }) {
      const stop = new AbortController();
      const heard = await ask(session, { signal: stop.signal, onText: () => { stop.abort(); } });
      assert.ok(!heard.response, 'a stopped answer was given as whole');
      assert.equal((heard.error as Error | undefined)?.name, 'AbortError', 'a stop reads as a failure');
      await within(provider.left, 'the connection to the provider stayed open');
    },
  },
  {
    id: 'cut-call',
    title: 'Never runs a tool call that a limit cut in half',
    scenes: [{ text: ['Let me look.'], calls: [CALLS[0]!], end: 'length' }],
    async run({ session, provider }) {
      const { message, finishReason } = answered(await ask(session, { tools: [TOOL] }), provider);
      assert.equal(finishReason, 'length');
      assert.ok(!message.toolCalls?.length, 'half a call reached the tools');
    },
  },
  {
    id: 'blocked-answer',
    title: "Tells an answer its provider's policy blocked from a finished one",
    scenes: [{ text: ['I cannot '], end: 'blocked' }],
    async run({ session, provider }) {
      assert.equal(answered(await ask(session), provider).finishReason, 'contentFilter');
    },
  },
];

function afterCalls({ message }: Pick<ChatResponse, 'message'>): ChatMessage[] {
  return [
    ...QUESTION,
    message,
    { role: 'tool', toolCallId: 'call_a', name: TOOL.name, content: '3 €' },
    { role: 'tool', toolCallId: 'call_b', name: TOOL.name, content: 'sold out' },
  ];
}

async function within(event: Promise<void>, message: string): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<never>((_, reject) => {
    timer = setTimeout(() => { reject(new assert.AssertionError({ message })); }, 1000);
  });
  await Promise.race([event, late]).finally(() => { clearTimeout(timer); });
}

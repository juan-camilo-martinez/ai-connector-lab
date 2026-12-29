import { failureCodeOf } from '@tensorpass/aiconnect';
import type { ProviderSession } from '@tensorpass/aiconnect';
import { ACCOUNTS } from './accounts/account.ts';
import type { ProviderId } from './accounts/account.ts';
import { isObject } from './json.ts';

/** The variable that holds each provider's key. Without it, only the check of a refused key runs. */
export const KEYS: Record<ProviderId, string> = {
  anthropic: 'ANTHROPIC_API_KEY', openai: 'OPENAI_API_KEY', google: 'GEMINI_API_KEY', xai: 'XAI_API_KEY',
  deepseek: 'DEEPSEEK_API_KEY', openrouter: 'OPENROUTER_API_KEY',
};

/** `null` is "not run": it is never counted as passed. */
export interface LiveResult {
  check: string;
  passed: boolean | null;
  detail: string;
}

const REFUSED_KEY = 'invalid-key-for-a-conformance-test';
const TOOL = {
  name: 'get_price', description: 'Gives the price of a product.',
  inputSchema: { type: 'object', properties: { product: { type: 'string' } }, required: ['product'] },
};
const SCHEMA = {
  type: 'object', properties: { capital: { type: 'string' } }, required: ['capital'], additionalProperties: false,
};

const ANSWERS: Record<string, (session: ProviderSession) => Promise<string | null>> = {
  'streams an answer': async (session) => {
    let heard = '';
    const { message } = await session.chat({
      messages: [{ role: 'user', content: 'Answer with one short sentence: what is a café?' }], onText: (delta) => { heard += delta; },
    });
    return message.content && heard === message.content ? null : 'the streamed text and the final text differ';
  },
  'calls a tool and reads its result': async (session) => {
    const question = { role: 'user' as const, content: 'Use the tool to find the price of a coffee, then tell me.' };
    const { message } = await session.chat({ messages: [question], tools: [TOOL] });
    const call = message.toolCalls?.[0];
    if (!call) {
      return 'the model called no tool';
    }
    const results = message.toolCalls!.map(({ id, name }) => ({ role: 'tool' as const, toolCallId: id, name, content: '7431 pesos' }));
    const answer = await session.chat({ messages: [question, message, ...results], tools: [TOOL] });
    return /7[.,\s]?431/.test(answer.message.content) ? null : 'the answer does not hold the result';
  },
  'follows a schema': async (session) => {
    const { message } = await session.chat({
      messages: [{ role: 'user', content: 'What is the capital of Colombia?' }],
      options: { responseFormat: { type: 'json', name: 'capital', schema: SCHEMA, strict: true } },
    });
    const value: unknown = JSON.parse(message.content);
    return isObject(value) && typeof value.capital === 'string' ? null : 'the answer does not match the schema';
  },
};

/** Asks a real provider. The key check is free and needs no account; the others spend a few tokens of the account. */
export async function checkLive(provider: ProviderId, key?: string, model?: string, baseUrl?: string): Promise<LiveResult[]> {
  const open = (credential: string, name: string) => (
    ACCOUNTS[provider]({ credential: () => credential, ...(baseUrl && { baseUrl }) }).open(name));
  const refused = await outcome('says a key is not valid', async () => {
    try {
      await open(REFUSED_KEY, model ?? 'any-model').chat({ messages: [{ role: 'user', content: 'hi' }] });
      return 'the provider answered';
    } catch (error) {
      const code = failureCodeOf(error);
      return code === 'account_signed_out' || code === 'account_key_invalid' ? null : `it reads as ${String(code)}`;
    }
  });
  const answers = Object.entries(ANSWERS).map(([check, run]) => (key && model
    ? outcome(check, () => run(open(key, model)))
    : { check, passed: null, detail: 'not run: no key and model were given' }));
  return [refused, ...await Promise.all(answers)];
}

async function outcome(check: string, run: () => Promise<string | null>): Promise<LiveResult> {
  try {
    const problem = await run();
    return { check, passed: !problem, detail: problem ?? '' };
  } catch (error) {
    return { check, passed: false, detail: error instanceof Error ? error.message : String(error) };
  }
}

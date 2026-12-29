import { listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { namedSse, textIn, unknownField } from './format.ts';
import type { Format } from './format.ts';
import { USAGE, pieces } from './scene.ts';
import type { Refusal, Scene } from './scene.ts';

const FIELDS = [
  'model', 'stream', 'store', 'include', 'instructions', 'input', 'max_output_tokens', 'tools', 'tool_choice',
  'parallel_tool_calls', 'text', 'temperature', 'top_p', 'reasoning',
];

type Refuse = (kind: Refusal, credential: string) => { status: number; body: unknown };

function responsesFormat(refusal: Refuse): Format {
  return {
    path: '/responses',
    credential: (headers) => headers.authorization?.replace('Bearer ', ''),
    problem({ body }, given) {
      const input = listAt(body, 'input');
      for (const call of input.filter((item) => item.type === 'function_call')) {
        if (!input.some((item) => item.type === 'function_call_output' && item.call_id === call.call_id)) {
          return `No tool output found for function call ${String(call.call_id)}.`;
        }
        if (typeof call.arguments !== 'string') {
          return "Invalid type for 'input.arguments': expected a string.";
        }
        const reasoning = given.get(textAt(call, 'call_id'));
        if (reasoning && !input.some((item) => item.type === 'reasoning' && item.encrypted_content === reasoning)) {
          return `Item '${String(call.id)}' of type 'function_call' was provided without its required 'reasoning' item.`;
        }
      }
      if (textAt(objectAt(body.text, 'format'), 'type') === 'json_object' && !/json/i.test(JSON.stringify(input))) {
        return "Response input messages must contain the word 'json' in some form to use 'text.format' of type 'json_object'.";
      }
      const flat = listAt(body, 'tools').every((tool) => tool.type === 'function' && typeof tool.name === 'string');
      return flat ? unknownField(body, FIELDS) : "Missing required parameter: 'tools[0].name'.";
    },
    stream(scene, model, given) {
      const response = { id: 'resp_1', object: 'response', created_at: 1, model, output: [] as Json[] };
      const events: Json[] = [{ type: 'response.created', response: { ...response, status: 'in_progress' } }];
      const output: Json[] = [];
      const item = (started: Json, deltas: Json[], done: Json) => {
        const at = { output_index: output.length, item_id: started.id };
        events.push({ type: 'response.output_item.added', output_index: at.output_index, item: started });
        events.push(...deltas.map((delta) => ({ ...at, ...delta })));
        events.push({ type: 'response.output_item.done', output_index: at.output_index, item: done });
        output.push(done);
      };
      if (scene.reasoning) {
        const encrypted_content = `sealed-${given.size}`;
        given.set(scene.calls?.[0]?.id ?? '', encrypted_content);
        const reasoning = { id: 'rs_1', type: 'reasoning', summary: [] };
        // What the first event carries may be incomplete.
        item({ ...reasoning, encrypted_content: 'sea' }, [], { ...reasoning, encrypted_content });
      }
      if (scene.text) {
        message(scene, item);
      }
      for (const [at, call] of (scene.calls ?? []).entries()) {
        const whole = JSON.stringify(call.arguments);
        const written = scene.end === 'length' ? whole.slice(0, 9) : whole;
        const base = { id: `fc_${at}`, type: 'function_call', call_id: call.id, name: call.name };
        item(
          { ...base, arguments: '', status: 'in_progress' },
          [
            ...pieces(written).map((delta) => ({ type: 'response.function_call_arguments.delta', delta })),
            { type: 'response.function_call_arguments.done', arguments: written, name: call.name },
          ],
          { ...base, arguments: written, status: scene.end === 'length' ? 'incomplete' : 'completed' },
        );
      }
      if (scene.failure) {
        events.push({ type: 'response.failed', response: { ...response, status: 'failed', error: { code: 'server_error', message: 'The server had an error.' } } });
      } else if (!scene.cut && !scene.hold) {
        const cutShort = scene.end === 'length';
        events.push({
          type: cutShort ? 'response.incomplete' : 'response.completed',
          response: {
            ...response, output, status: cutShort ? 'incomplete' : 'completed',
            incomplete_details: cutShort ? { reason: 'max_output_tokens' } : null,
            usage: {
              input_tokens: USAGE.input, output_tokens: USAGE.output, total_tokens: USAGE.input + USAGE.output,
              input_tokens_details: { cached_tokens: USAGE.cached }, output_tokens_details: { reasoning_tokens: 0 },
            },
          },
        });
      }
      return events.map((event, sequence_number) => namedSse({ ...event, sequence_number }));
    },
    refusal,
    read: (body) => ({
      model: textAt(body, 'model'),
      results: listAt(body, 'input').filter((item) => item.type === 'function_call_output')
        .map((item) => ({ id: textAt(item, 'call_id'), text: textAt(item, 'output') })),
      schema: objectAt(body.text, 'format').schema,
      tools: listAt(body, 'tools').map((tool) => ({ name: textAt(tool, 'name'), description: textAt(tool, 'description'), schema: tool.parameters })),
      system: textAt(body, 'instructions'),
      said: listAt(body, 'input').filter((item) => item.role === 'user').map((item) => textIn(item.content)),
      limit: numberAt(body, 'max_output_tokens'),
    }),
  };
}

function message(scene: Scene, item: (started: Json, deltas: Json[], done: Json) => void): void {
  const text = (scene.text ?? []).join('');
  const refused = scene.end === 'blocked';
  const part = refused ? { type: 'refusal', refusal: text } : { type: 'output_text', text, annotations: [] };
  const empty = refused ? { type: 'refusal', refusal: '' } : { type: 'output_text', text: '', annotations: [] };
  const kind = refused ? 'refusal' : 'output_text';
  const base = { id: 'msg_1', type: 'message', role: 'assistant' };
  item(
    { ...base, status: 'in_progress', content: [] },
    [
      { type: 'response.content_part.added', content_index: 0, part: empty },
      ...(scene.text ?? []).map((delta) => ({ type: `response.${kind}.delta`, content_index: 0, delta })),
      ...(scene.cut || scene.hold || scene.failure ? [] : [
        { type: `response.${kind}.done`, content_index: 0, [refused ? 'refusal' : 'text']: text },
        { type: 'response.content_part.done', content_index: 0, part },
      ]),
    ],
    { ...base, status: 'completed', content: [part] },
  );
}

export const openAiFormat = responsesFormat((kind, credential) => {
  const [status, code, message] = {
    // The answer of the real API to an invalid key, 29 December 2026, with the key it repeats left whole.
    credential: [401, 'invalid_api_key', `Incorrect API key provided: ${credential}. You can find your API key at https://platform.openai.com/account/api-keys.`],
    credit: [429, 'insufficient_quota', 'You exceeded your current quota, please check your plan and billing details.'],
    limit: [429, 'rate_limit_exceeded', 'Rate limit reached.'],
    model: [404, 'model_not_found', 'The model does not exist or you do not have access to it.'],
    down: [503, null, 'The server is overloaded or not ready yet.'],
  }[kind] as [number, string | null, string];
  return { status, body: { error: { message, type: 'invalid_request_error', param: null, code } } };
});

export const grokFormat = responsesFormat((kind) => {
  const [status, code, error] = {
    // The answer of the real API to an invalid key, 29 December 2026.
    credential: [400, 'invalid-argument', 'Incorrect API key provided. You can obtain an API key from https://console.x.ai.'],
    credit: [402, 'payment-required', 'Your team has no credits left.'],
    limit: [429, 'resource-exhausted', 'Too many requests.'],
    model: [404, 'not-found', 'The model does not exist.'],
    down: [503, 'unavailable', 'The service is unavailable.'],
  }[kind] as [number, string, string];
  return { status, body: { code, error } };
});

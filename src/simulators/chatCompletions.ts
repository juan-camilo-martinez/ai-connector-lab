import { listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { sse, textIn, unknownField } from './format.ts';
import type { Format } from './format.ts';
import { USAGE, pieces } from './scene.ts';
import type { Refusal } from './scene.ts';

const FIELDS = [
  'model', 'stream', 'stream_options', 'messages', 'max_tokens', 'stop', 'tools', 'tool_choice', 'parallel_tool_calls',
  'response_format', 'temperature', 'top_p', 'reasoning_effort',
];

interface Dialect {
  schemas: boolean;
  /** The reasoning as this provider streams it, and as a message brings it back. */
  reasoningDeltas(value: string): Json[];
  reasoningOf(message: Json): string;
  refusal(kind: Refusal): { status: number; body: unknown };
}

function chatFormat(dialect: Dialect): Format {
  return {
    path: '/chat/completions',
    credential: (headers) => headers.authorization?.replace('Bearer ', ''),
    problem({ body }, given) {
      const messages = listAt(body, 'messages');
      for (const message of messages) {
        const calls = listAt(message, 'tool_calls');
        for (const call of calls) {
          if (typeof objectAt(call, 'function').arguments !== 'string') {
            return 'tool_calls.function.arguments: expected a string';
          }
          if (!messages.some((other) => other.role === 'tool' && other.tool_call_id === call.id)) {
            return "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.";
          }
        }
        const reasoning = given.get(textAt(calls[0], 'id'));
        if (reasoning && dialect.reasoningOf(message) !== reasoning) {
          return 'The reasoning of this turn must be passed back to the API.';
        }
      }
      if (!dialect.schemas && textAt(body.response_format, 'type') === 'json_schema') {
        return "response_format: 'json_schema' is not one of ['text', 'json_object']";
      }
      return unknownField(body, FIELDS);
    },
    stream(scene, model, given) {
      const chunk = (delta: Json, finish_reason: string | null = null): Json => (
        { id: 'gen-1', object: 'chat.completion.chunk', created: 1, model, choices: [{ index: 0, delta, finish_reason }] });
      const events: Json[] = [chunk({ role: 'assistant', content: '' })];
      if (scene.reasoning) {
        const reasoning = `because-${given.size}`;
        given.set(scene.calls?.[0]?.id ?? '', reasoning);
        events.push(...dialect.reasoningDeltas(reasoning).map((delta) => chunk(delta)));
      }
      events.push(...(scene.text ?? []).map((content) => chunk({ content })));
      const calls = scene.calls ?? [];
      events.push(...calls.map((call, index) => (
        chunk({ tool_calls: [{ index, id: call.id, type: 'function', function: { name: call.name, arguments: '' } }] }))));
      // The pieces of parallel calls may arrive interleaved.
      const written = calls.map((call) => pieces(JSON.stringify(call.arguments)).slice(0, scene.end === 'length' ? 2 : undefined));
      for (let at = 0; at < Math.max(0, ...written.map((parts) => parts.length)); at += 1) {
        events.push(...written.flatMap((parts, index) => (parts[at] === undefined
          ? [] : [chunk({ tool_calls: [{ index, function: { arguments: parts[at] } }] })])));
      }
      if (scene.failure) {
        const error = { code: 502, message: 'Provider disconnected mid-stream', metadata: { error_type: 'provider_unavailable' } };
        return [...events, { ...chunk({ content: '' }, 'error'), error }].map(sse);
      }
      if (scene.cut || scene.hold) {
        return events.map(sse);
      }
      const reason = scene.end === 'length' ? 'length'
        : scene.end === 'blocked' ? 'content_filter'
          : scene.calls ? 'tool_calls' : 'stop';
      const usage = {
        prompt_tokens: USAGE.input, completion_tokens: USAGE.output, total_tokens: USAGE.input + USAGE.output,
        prompt_tokens_details: { cached_tokens: USAGE.cached },
      };
      events.push(chunk({}, reason), { ...chunk({}), choices: [], usage });
      // OpenRouter keeps a slow connection open with comments.
      return [': OPENROUTER PROCESSING\n\n', ...events.map(sse), 'data: [DONE]\n\n'];
    },
    refusal: dialect.refusal,
    read: (body) => ({
      model: textAt(body, 'model'),
      results: listAt(body, 'messages').filter((message) => message.role === 'tool')
        .map((message) => ({ id: textAt(message, 'tool_call_id'), text: textAt(message, 'content') })),
      schema: objectAt(body.response_format, 'json_schema').schema
        ?? schemaIn(systemOf(body)),
      tools: listAt(body, 'tools').map(({ function: tool }) => ({ name: textAt(tool, 'name'), description: textAt(tool, 'description'), schema: objectAt({ tool }, 'tool').parameters })),
      system: systemOf(body),
      said: listAt(body, 'messages').filter((message) => message.role === 'user').map((message) => textIn(message.content)),
      limit: numberAt(body, 'max_tokens'),
    }),
  };
}

const systemOf = (body: Json): string => (
  listAt(body, 'messages').filter((message) => message.role === 'system').map((message) => textIn(message.content)).join('\n'));

// DeepSeek takes no schema, so the instructions carry it.
function schemaIn(system: string): unknown {
  const line = system.split('\n').find((text) => text.startsWith('{'));
  return line ? JSON.parse(line) : undefined;
}

export const openRouterFormat = chatFormat({
  schemas: true,
  reasoningDeltas: (value) => [
    { reasoning_details: [{ type: 'reasoning.text', text: value.slice(0, 4), index: 0, format: 'unknown' }] },
    { reasoning_details: [{ type: 'reasoning.text', text: value.slice(4), index: 0, signature: 'sig' }] },
  ],
  reasoningOf: (message) => {
    const details = listAt(message, 'reasoning_details');
    return details.length === 1 && details[0]?.signature === 'sig' ? textAt(details[0], 'text') : '';
  },
  refusal(kind) {
    const [code, message, metadata] = {
      // The answer of the real API to an invalid key, 29 December 2026.
      credential: [401, 'Missing Authentication header'],
      credit: [402, 'Your account or API key has insufficient credits.'],
      limit: [429, 'Rate limit exceeded', { error_type: 'rate_limit_exceeded' }],
      model: [404, 'No endpoints found for this model.'],
      down: [503, 'There is no available model provider.'],
    }[kind] as [number, string, Json?];
    return { status: code, body: { error: { code, message, ...(metadata && { metadata }) } } };
  },
});

export const deepSeekFormat = chatFormat({
  schemas: false,
  reasoningDeltas: (value) => pieces(value, 4).map((reasoning_content) => ({ reasoning_content })),
  reasoningOf: (message) => textAt(message, 'reasoning_content'),
  refusal(kind) {
    const [status, code, message] = {
      // The answer of the real API to an invalid key, 29 December 2026.
      credential: [401, 'authentication_error', 'Authentication Fails, Your api key: ****test is invalid'],
      credit: [402, 'invalid_request_error', 'Insufficient Balance'],
      limit: [429, 'rate_limit_reached_error', 'Rate limit reached.'],
      model: [404, 'invalid_request_error', 'Model Not Exist'],
      down: [503, 'service_unavailable_error', 'Service is too busy.'],
    }[kind] as [number, string, string];
    return { status, body: { error: { message, type: code, param: null, code } } };
  },
});

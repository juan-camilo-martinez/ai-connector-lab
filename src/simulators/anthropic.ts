import { isObject, listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { namedSse, textIn, unknownField } from './format.ts';
import type { Format, Given } from './format.ts';
import { USAGE, pieces } from './scene.ts';
import type { Scene } from './scene.ts';

const FIELDS = [
  'model', 'max_tokens', 'stream', 'system', 'messages', 'tools', 'tool_choice', 'stop_sequences', 'output_config', 'thinking',
  'metadata',
];

export const anthropicFormat: Format = {
  path: '/v1/messages',
  credential: (headers) => headers['x-api-key'] ?? headers.authorization?.replace('Bearer ', ''),
  problem({ headers, body }, given) {
    const messages = listAt(body, 'messages');
    const choice = textAt(body.tool_choice, 'type');
    if (!headers['anthropic-version']) {
      return 'anthropic-version: header is required';
    }
    if (typeof body.max_tokens !== 'number') {
      return 'max_tokens: Field required';
    }
    if (choice === 'any' || choice === 'tool') {
      return 'tool_choice: this model does not accept a forced tool';
    }
    if (messages[0]?.role !== 'user') {
      return 'messages: first message must use the "user" role';
    }
    if (messages.some((message) => message.role === 'assistant' && !listAt(message, 'content').length)) {
      return 'messages: all messages must have non-empty content';
    }
    return unknownField(body, FIELDS) ?? turnProblem(messages, given);
  },
  stream(scene, model, given) {
    const events: Json[] = [{
      type: 'message_start',
      message: {
        id: 'msg_1', type: 'message', role: 'assistant', model, content: [], stop_reason: null, stop_sequence: null,
        usage: { input_tokens: USAGE.input - USAGE.cached, cache_read_input_tokens: USAGE.cached, cache_creation_input_tokens: 0, output_tokens: 1 },
      },
    }];
    let index = 0;
    const block = (content: Json, deltas: Json[]) => {
      events.push({ type: 'content_block_start', index, content_block: content });
      events.push(...deltas.map((delta) => ({ type: 'content_block_delta', index, delta })));
      events.push({ type: 'content_block_stop', index });
      index += 1;
    };
    if (scene.reasoning) {
      const signature = `signed-${given.size}`;
      given.set(scene.calls?.[0]?.id ?? '', signature);
      block({ type: 'thinking', thinking: '', signature: '' }, [{ type: 'signature_delta', signature }]);
    }
    if (scene.text) {
      block({ type: 'text', text: '' }, scene.text.map((text) => ({ type: 'text_delta', text })));
    }
    for (const call of scene.calls ?? []) {
      const json = pieces(JSON.stringify(call.arguments));
      const written = scene.end === 'length' ? json.slice(0, 2) : json;
      block(
        { type: 'tool_use', id: call.id, name: call.name, input: {} },
        written.map((partial_json) => ({ type: 'input_json_delta', partial_json })),
      );
    }
    return finish(events, scene);
  },
  refusal(kind) {
    const [status, type, message] = {
      // The answer of the real API to an invalid key, 29 December 2026.
      credential: [401, 'authentication_error', 'invalid x-api-key'],
      credit: [402, 'billing_error', 'Your credit balance is too low.'],
      limit: [429, 'rate_limit_error', 'This request would exceed your rate limit.'],
      model: [404, 'not_found_error', 'model: not found'],
      down: [529, 'overloaded_error', 'Overloaded'],
    }[kind] as [number, string, string];
    return { status, body: { type: 'error', error: { type, message }, request_id: 'req_1' } };
  },
  read: (body) => ({
    model: textAt(body, 'model'),
    results: listAt(body, 'messages').flatMap((message) => listAt(message, 'content'))
      .filter((block) => block.type === 'tool_result')
      .map((block) => ({ id: textAt(block, 'tool_use_id'), text: textAt(block, 'content') })),
    schema: objectAt(body.output_config, 'format').schema,
    tools: listAt(body, 'tools').map((tool) => ({ name: textAt(tool, 'name'), description: textAt(tool, 'description'), schema: tool.input_schema })),
    system: textIn(body.system),
    said: listAt(body, 'messages').filter(({ role, content }) => role === 'user' && !listAt({ content }, 'content').some(({ type }) => type === 'tool_result'))
      .map(({ content }) => textIn(content)),
    limit: numberAt(body, 'max_tokens'),
  }),
};

function finish(events: Json[], scene: Scene): string[] {
  if (scene.failure) {
    events.push({ type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } });
  } else if (!scene.cut && !scene.hold) {
    const reason = scene.end === 'length' ? 'max_tokens'
      : scene.end === 'blocked' ? 'refusal'
        : scene.calls ? 'tool_use' : 'end_turn';
    events.push(
      { type: 'message_delta', delta: { stop_reason: reason, stop_sequence: null }, usage: { output_tokens: USAGE.output } },
      { type: 'message_stop' },
    );
  }
  return events.map(namedSse);
}

// Every call is answered in the next message, and a signed reasoning block goes back as it came.
function turnProblem(messages: Json[], given: Given): string | null {
  for (const [at, message] of messages.entries()) {
    const blocks = Array.isArray(message.content) ? message.content.filter(isObject) : [];
    const calls = blocks.filter((block) => block.type === 'tool_use');
    const next = listAt(messages[at + 1], 'content').filter((block) => block.type === 'tool_result');
    const open = calls.find((call) => !next.some((result) => result.tool_use_id === call.id));
    if (open) {
      return `messages.${at}: \`tool_use\` ids were found without \`tool_result\` blocks immediately after: ${String(open.id)}`;
    }
    if (calls.some((call) => !isObject(call.input))) {
      return `messages.${at}: tool_use.input: Input should be an object`;
    }
    const signature = given.get(textAt(calls[0], 'id'));
    if (signature && !blocks.some((block) => block.type === 'thinking' && block.signature === signature)) {
      return `messages.${at}: the thinking block of this turn must be passed back unmodified`;
    }
  }
  return null;
}

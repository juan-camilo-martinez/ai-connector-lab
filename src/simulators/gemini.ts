import { isObject, listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { sse, textIn, unknownField } from './format.ts';
import type { Format } from './format.ts';
import { USAGE, pieces } from './scene.ts';

const FIELDS = ['model', 'stream', 'store', 'system_instruction', 'input', 'tools', 'generation_config', 'response_format'];

export const geminiFormat: Format = {
  path: '/interactions',
  credential: (headers) => headers['x-goog-api-key'],
  problem({ body }, given) {
    const steps = listAt(body, 'input');
    if (body.store !== false) {
      return 'this test keeps no conversation: store must be false';
    }
    for (const call of steps.filter((step) => step.type === 'function_call')) {
      if (!isObject(call.arguments)) {
        return "The value of 'arguments' must be an object.";
      }
      if (!steps.some((step) => step.type === 'function_result' && step.call_id === call.id)) {
        return `The function call '${String(call.id)}' has no function_result.`;
      }
      const signature = given.get(textAt(call, 'id'));
      if (signature && !steps.some((step) => step.type === 'thought' && step.signature === signature)) {
        return 'The request is missing a required thought signature.';
      }
    }
    return unknownField(body, FIELDS);
  },
  stream(scene, model, given) {
    const interaction = { id: '', model, object: 'interaction', role: 'model' };
    const events: Json[] = [
      { event_type: 'interaction.created', interaction: { ...interaction, status: 'in_progress' } },
      { event_type: 'interaction.status_update', interaction_id: '', status: 'in_progress' },
    ];
    let index = 0;
    const step = (started: Json, deltas: Json[]) => {
      events.push({ event_type: 'step.start', index, step: started });
      events.push(...deltas.map((delta) => ({ event_type: 'step.delta', index, delta })));
      events.push({ event_type: 'step.stop', index });
      index += 1;
    };
    if (scene.reasoning) {
      const signature = `thought-${given.size}`;
      given.set(scene.calls?.[0]?.id ?? '', signature);
      step({ type: 'thought' }, [{ type: 'thought_signature', signature }]);
    }
    if (scene.text) {
      step({ type: 'model_output' }, scene.text.map((text) => ({ type: 'text', text })));
    }
    for (const call of scene.calls ?? []) {
      const json = pieces(JSON.stringify(call.arguments));
      const written = scene.end === 'length' ? json.slice(0, 2) : json;
      step(
        { type: 'function_call', id: call.id, name: call.name, arguments: {} },
        written.map((text) => ({ type: 'arguments_delta', arguments: text })),
      );
    }
    if (scene.failure) {
      events.push({ event_type: 'error', error: { code: 'service_unavailable', message: 'The service is overloaded.' } });
    } else if (scene.end === 'blocked') {
      events.push({ event_type: 'error', error: { code: 'safety', message: 'Safety violations blocked the request.' } });
    } else if (!scene.cut && !scene.hold) {
      const status = scene.end === 'length' ? 'incomplete' : scene.calls ? 'requires_action' : 'completed';
      events.push({
        event_type: 'interaction.completed',
        interaction: {
          ...interaction, status,
          usage: {
            total_input_tokens: USAGE.input, total_output_tokens: USAGE.output, total_cached_tokens: USAGE.cached,
            total_thought_tokens: 0, total_tokens: USAGE.input + USAGE.output,
          },
        },
      });
    }
    return events.map(sse);
  },
  refusal(kind) {
    if (kind === 'credential') {
      // The answer of the real API to an invalid key, 29 December 2026. Its reference documents a 401 instead.
      return {
        status: 400,
        body: [{
          error: {
            code: 400, message: 'API key not valid. Please pass a valid API key.', status: 'INVALID_ARGUMENT',
            details: [{ '@type': 'type.googleapis.com/google.rpc.ErrorInfo', reason: 'API_KEY_INVALID', domain: 'googleapis.com' }],
          },
        }],
      };
    }
    const [status, code, message] = {
      credit: [402, 'payment_required', 'Your Prepay credit balance is depleted.'],
      limit: [429, 'rate_limit_exceeded', 'You have exceeded the per-minute request limit.'],
      model: [404, 'model_not_found', 'The specified model was not found.'],
      down: [503, 'service_unavailable', 'The service is temporarily overloaded.'],
    }[kind] as [number, string, string];
    return { status, body: { error: { code, message } } };
  },
  read: (body) => ({
    model: textAt(body, 'model'),
    results: listAt(body, 'input').filter((step) => step.type === 'function_result')
      .map((step) => ({ id: textAt(step, 'call_id'), text: listAt(step, 'result').map((part) => textAt(part, 'text')).join('') })),
    schema: objectAt(body, 'response_format').schema,
    tools: listAt(body, 'tools').map((tool) => ({ name: textAt(tool, 'name'), description: textAt(tool, 'description'), schema: tool.parameters })),
    system: textAt(body, 'system_instruction'),
    said: listAt(body, 'input').filter((step) => step.type === 'user_input').map((step) => textIn(step.content)),
    limit: numberAt(objectAt(body, 'generation_config'), 'max_output_tokens'),
  }),
};

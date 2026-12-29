import type { AssistantMessage, ChatRequest, FinishReason, ProviderSession, ToolChoice } from '@tensorpass/aiconnect';
import { createSession } from '../connector.ts';
import type { Assembly, ConnectorOptions, Finished, RawCall, Wire } from '../connector.ts';
import { numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { inlineImage, partsOf, schemaInstruction, systemText, textOf } from '../messages.ts';
import { StreamFailure, statusOf } from '../streamFailure.ts';
import { TurnMemory } from '../turnMemory.ts';

// Gemini's Interactions API: https://aistudio.google.com/docs/streaming and https://aistudio.google.com/docs/api-errors

const STATUS: Record<string, number> = {
  invalid_request: 400, failed_precondition: 400, authentication: 401, payment_required: 402, permission_denied: 403,
  not_found: 404, model_not_found: 404, rate_limit_exceeded: 429, quota_exceeded: 429, too_many_requests: 429,
  api_error: 500, service_unavailable: 503, deadline_exceeded: 504, gateway_timeout: 504,
};

// The codes of an answer that a policy blocked.
const BLOCKED = new Set(['safety', 'recitation', 'language', 'prohibited_content', 'spii', 'blocklist', 'content_blocked']);

// A free account lists models it may not use: their limit is zero, so waiting does not help.
const NO_QUOTA = /\blimit: 0\b/i;

const FINISH: Record<string, FinishReason> = {
  completed: 'stop', requires_action: 'toolCalls', incomplete: 'length', budget_exceeded: 'length', requires_continuation: 'length',
};

/** A session that answers with a Gemini API key. */
export function geminiSession(options: ConnectorOptions): ProviderSession {
  return createSession(geminiWire(), options);
}

export function geminiWire(): Wire {
  const memory = new TurnMemory<Json[]>();
  return {
    providerId: 'google',
    providerName: 'Gemini',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    path: '/interactions',
    headers: (credential) => ({ 'x-goog-api-key': credential }),
    codeOf: (status, message) => (status === 429 && NO_QUOTA.test(message) ? 'model_not_found' : undefined),
    open(request, model, thinking) {
      const { options, tools } = request;
      const format = options?.responseFormat;
      const system = systemText(request, format?.schema ? '' : schemaInstruction(request));
      const config = {
        ...(thinking && { thinking_level: thinking }),
        ...(options?.maxTokens && { max_output_tokens: options.maxTokens }),
        ...(options?.temperature !== undefined && { temperature: options.temperature }),
        ...(options?.topP !== undefined && { top_p: options.topP }),
        ...(options?.stop?.length && { stop_sequences: options.stop }),
        ...(tools?.length && options?.toolChoice && { tool_choice: toolChoiceOf(options.toolChoice) }),
      };
      const body = {
        model,
        stream: true,
        // Google keeps no copy of the conversation, so its signed steps travel with the next request.
        store: false,
        ...(system && { system_instruction: system }),
        input: stepsOf(request, memory),
        ...(tools?.length && {
          tools: tools.map(({ name, description, inputSchema }) => ({ type: 'function', name, description, parameters: inputSchema })),
        }),
        ...(Object.keys(config).length && { generation_config: config }),
        ...(format && {
          response_format: { type: 'text', mime_type: 'application/json', ...(format.schema && { schema: format.schema }) },
        }),
      };
      return { body, assembly: new GeminiAssembly(model, (message, steps) => { memory.save([...request.messages, message], steps); }) };
    },
  };
}

function toolChoiceOf(choice: ToolChoice): unknown {
  if (typeof choice === 'object') {
    return { allowed_tools: { mode: 'any', tools: [choice.name] } };
  }
  return choice === 'required' ? 'any' : choice;
}

function stepsOf({ messages }: ChatRequest, memory: TurnMemory<Json[]>): Json[] {
  const turns = memory.findAll(messages);
  return messages.flatMap((message, at): Json[] => {
    switch (message.role) {
      case 'system':
        return [];
      case 'user':
        return [{ type: 'user_input', content: partsOf<Json>(message.content, (text) => ({ type: 'text', text }), imageBlock) }];
      case 'tool':
        return [{
          type: 'function_result', call_id: message.toolCallId, name: message.name,
          result: [{ type: 'text', text: textOf(message.content) }],
        }];
      case 'assistant':
        return turns[at] ?? [
          ...(message.content ? [{ type: 'model_output', content: [{ type: 'text', text: message.content }] }] : []),
          ...(message.toolCalls ?? []).map((call) => (
            { type: 'function_call', id: call.id, name: call.name, arguments: call.arguments })),
        ];
    }
  });
}

function imageBlock(url: string): Json {
  const inline = inlineImage(url);
  return inline ? { type: 'image', mime_type: inline.mediaType, data: inline.data } : { type: 'image', uri: url };
}

class GeminiAssembly implements Assembly {
  model: string;
  text = '';
  readonly #keep: (message: AssistantMessage, steps: Json[]) => void;
  readonly #steps: Json[] = [];
  readonly #arguments = new Map<number, string>();
  #blocked = false;
  #end: Json | null = null;

  constructor(model: string, keep: (message: AssistantMessage, steps: Json[]) => void) {
    this.model = model;
    this.#keep = keep;
  }

  add(event: Json): string {
    const index = numberAt(event, 'index') ?? 0;
    switch (event.event_type) {
      case 'interaction.created':
        this.model = textAt(event.interaction, 'model') || this.model;
        return '';
      case 'step.start':
        this.#steps[index] = { ...objectAt(event, 'step') };
        return '';
      case 'step.delta':
        return this.#delta(index, objectAt(event, 'delta'));
      case 'interaction.completed': {
        this.#end = objectAt(event, 'interaction');
        const status = textAt(this.#end, 'status');
        if (status === 'failed' || status === 'cancelled') {
          throw failureOf(objectAt(this.#end, 'error'));
        }
        return '';
      }
      case 'error': {
        const error = objectAt(event, 'error');
        if (!BLOCKED.has(textAt(error, 'code'))) {
          throw failureOf(error);
        }
        this.#blocked = true;
        return '';
      }
      default:
        return '';
    }
  }

  #delta(index: number, delta: Json): string {
    const step = this.#steps[index] ??= { type: 'model_output' };
    switch (delta.type) {
      case 'text': {
        const text = textAt(delta, 'text');
        step.content = [{ type: 'text', text: textAt((step.content as Json[] | undefined)?.[0], 'text') + text }];
        this.text += text;
        return text;
      }
      case 'thought_signature':
        step.signature = textAt(delta, 'signature');
        return '';
      case 'thought_summary':
        step.summary = [...(Array.isArray(step.summary) ? step.summary : []), delta.content];
        return '';
      case 'arguments_delta':
        this.#arguments.set(index, (this.#arguments.get(index) ?? '') + textAt(delta, 'arguments'));
        return '';
      default:
        return '';
    }
  }

  calls(): RawCall[] {
    return this.#steps.flatMap((step, index) => (step.type === 'function_call'
      ? [{ id: textAt(step, 'id'), name: textAt(step, 'name'), arguments: this.#arguments.get(index) || JSON.stringify(step.arguments ?? {}) }]
      : []));
  }

  finished(): Finished | null {
    if (this.#blocked) {
      return { finishReason: 'contentFilter' };
    }
    if (!this.#end) {
      return null;
    }
    const status = textAt(this.#end, 'status');
    const finishReason = FINISH[status];
    if (!finishReason) {
      throw new StreamFailure(`the interaction ended as "${status}"`, 502);
    }
    const usage = objectAt(this.#end, 'usage');
    return {
      finishReason,
      usage: {
        inputTokens: numberAt(usage, 'total_input_tokens') ?? 0,
        // Reasoning is billed as output.
        outputTokens: (numberAt(usage, 'total_output_tokens') ?? 0) + (numberAt(usage, 'total_thought_tokens') ?? 0),
        cachedInputTokens: numberAt(usage, 'total_cached_tokens') ?? 0,
      },
    };
  }

  remember(message: AssistantMessage): void {
    const steps = this.#steps.map((step, index) => {
      const streamed = this.#arguments.get(index);
      return streamed && message.toolCalls ? { ...step, arguments: JSON.parse(streamed) as unknown } : step;
    });
    if (steps.length && this.calls().length === (message.toolCalls?.length ?? 0)) {
      this.#keep(message, steps);
    }
  }
}

function failureOf(error: Json): StreamFailure {
  const code = textAt(error, 'code');
  return new StreamFailure(textAt(error, 'message') || 'the interaction failed', statusOf(code, STATUS), code || undefined);
}


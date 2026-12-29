import type { AssistantMessage, ChatRequest, FinishReason, ProviderSession, ToolChoice } from '@tensorpass/aiconnect';
import { createSession } from '../connector.ts';
import type { Assembly, ConnectorOptions, Finished, RawCall, Wire } from '../connector.ts';
import { listAt, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { partsOf, schemaInstruction, systemText, textOf } from '../messages.ts';
import { StreamFailure, statusOf } from '../streamFailure.ts';
import { TurnMemory } from '../turnMemory.ts';

// The Chat Completions format, which most other providers and local servers speak, each with its own additions.

export interface Dialect {
  providerId: string;
  providerName: string;
  baseUrl: string;
  /** Whether the provider follows a JSON Schema, or only promises some JSON. */
  schemas: boolean;
}

export const OPENROUTER: Dialect = {
  providerId: 'openrouter', providerName: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', schemas: true,
};
export const DEEPSEEK: Dialect = {
  providerId: 'deepseek', providerName: 'DeepSeek', baseUrl: 'https://api.deepseek.com', schemas: false,
};

const STATUS: Record<string, number> = { server_error: 500, rate_limit_exceeded: 429, insufficient_quota: 429 };

const FINISH: Record<string, FinishReason> = {
  stop: 'stop', tool_calls: 'toolCalls', function_call: 'toolCalls', length: 'length', content_filter: 'contentFilter',
};

// The reasoning a provider wants back: DeepSeek answers 400 without its `reasoning_content`, and OpenRouter carries the
// signed reasoning of the model behind it in `reasoning_details`.
interface Reasoning {
  reasoning_content?: string;
  reasoning_details?: Json[];
}

/** A session that answers with an account whose provider speaks Chat Completions. */
export function chatCompletionsSession(dialect: Dialect, options: ConnectorOptions): ProviderSession {
  return createSession(chatWire(dialect), options);
}

export const openRouterSession = (options: ConnectorOptions): ProviderSession => chatCompletionsSession(OPENROUTER, options);
export const deepSeekSession = (options: ConnectorOptions): ProviderSession => chatCompletionsSession(DEEPSEEK, options);

export function chatWire(dialect: Dialect): Wire {
  const memory = new TurnMemory<Reasoning>({ ids: false });
  return {
    ...dialect,
    path: '/chat/completions',
    headers: (credential) => ({ Authorization: `Bearer ${credential}` }),
    open(request, model, thinking) {
      const { options, tools } = request;
      const format = options?.responseFormat;
      const native = format?.schema && dialect.schemas;
      const system = systemText(request, native ? '' : schemaInstruction(request));
      const body = {
        model,
        stream: true,
        stream_options: { include_usage: true },
        messages: [...(system ? [{ role: 'system', content: system }] : []), ...messagesOf(request, memory)],
        ...(thinking && { reasoning_effort: thinking }),
        ...(options?.maxTokens && { max_tokens: options.maxTokens }),
        ...(options?.temperature !== undefined && { temperature: options.temperature }),
        ...(options?.topP !== undefined && { top_p: options.topP }),
        ...(options?.stop?.length && { stop: options.stop }),
        ...(tools?.length && {
          tools: tools.map(({ name, description, inputSchema }) => (
            { type: 'function', function: { name, description, parameters: inputSchema } })),
          tool_choice: toolChoiceOf(options?.toolChoice),
          ...(options?.parallelToolCalls === false && { parallel_tool_calls: false }),
        }),
        ...(format && {
          response_format: native
            ? { type: 'json_schema', json_schema: { name: format.name ?? 'answer', schema: format.schema, strict: format.strict ?? false } }
            : { type: 'json_object' },
        }),
      };
      return { body, assembly: new ChatAssembly(model, (message, reasoning) => { memory.save([...request.messages, message], reasoning); }) };
    },
  };
}

function toolChoiceOf(choice: ToolChoice = 'auto'): unknown {
  return typeof choice === 'object' ? { type: 'function', function: { name: choice.name } } : choice;
}

function messagesOf({ messages }: ChatRequest, memory: TurnMemory<Reasoning>): Json[] {
  const turns = memory.findAll(messages);
  return messages.flatMap((message, at): Json[] => {
    switch (message.role) {
      case 'system':
        return [];
      case 'user':
        return [{
          role: 'user',
          content: typeof message.content === 'string' ? message.content : partsOf<Json>(
            message.content, (text) => ({ type: 'text', text }), (url) => ({ type: 'image_url', image_url: { url } }),
          ),
        }];
      case 'tool':
        return [{ role: 'tool', tool_call_id: message.toolCallId, content: textOf(message.content) }];
      case 'assistant':
        return [{
          role: 'assistant',
          content: message.content,
          ...(message.toolCalls?.length && {
            tool_calls: message.toolCalls.map((call) => (
              { id: call.id, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.arguments) } })),
          }),
          ...turns[at],
        }];
    }
  });
}

class ChatAssembly implements Assembly {
  model: string;
  text = '';
  readonly #keep: (message: AssistantMessage, reasoning: Reasoning) => void;
  readonly #calls: RawCall[] = [];
  readonly #details: Json[] = [];
  #reasoning = '';
  #finish = '';
  #usage: Json | null = null;

  constructor(model: string, keep: (message: AssistantMessage, reasoning: Reasoning) => void) {
    this.model = model;
    this.#keep = keep;
  }

  add(event: Json): string {
    if (event.error) {
      const error = objectAt(event, 'error');
      const code = textAt(error, 'code');
      throw new StreamFailure(textAt(error, 'message'), numberAt(error, 'code') ?? statusOf(code, STATUS), code || undefined);
    }
    this.model = textAt(event, 'model') || this.model;
    this.#usage = event.usage ? objectAt(event, 'usage') : this.#usage;
    const choice = listAt(event, 'choices')[0];
    const delta = objectAt(choice, 'delta');
    this.#finish = textAt(choice, 'finish_reason') || this.#finish;
    this.#reasoning += textAt(delta, 'reasoning_content');
    for (const piece of listAt(delta, 'reasoning_details')) {
      this.#detail(piece);
    }
    for (const piece of listAt(delta, 'tool_calls')) {
      const call = this.#calls[this.#placeOf(piece)] ??= { id: '', name: '', arguments: '' };
      call.id ||= textAt(piece, 'id');
      call.name ||= textAt(piece.function, 'name');
      call.arguments += textAt(piece.function, 'arguments');
    }
    const text = textAt(delta, 'content');
    this.text += text;
    return text;
  }

  // Some servers leave the index out: a new id opens a call, and a piece without one continues the last.
  #placeOf(piece: Json): number {
    const id = textAt(piece, 'id');
    const known = this.#calls.findIndex((call) => call.id === id);
    return numberAt(piece, 'index') ?? (known >= 0 ? known : id ? this.#calls.length : Math.max(0, this.#calls.length - 1));
  }

  // A detail streams in pieces that share its index: its text grows, and its other fields arrive once.
  #detail(piece: Json): void {
    const same = this.#details.find((detail) => detail.index === piece.index && detail.type === piece.type);
    if (!same || piece.index === undefined) {
      this.#details.push({ ...piece });
      return;
    }
    for (const [key, value] of Object.entries(piece)) {
      const grows = key === 'text' || key === 'summary' || key === 'data';
      same[key] = grows ? textAt(same, key) + textAt(piece, key) : value ?? same[key];
    }
  }

  calls(): RawCall[] {
    return this.#calls.filter(Boolean);
  }

  finished(): Finished | null {
    if (!this.#finish) {
      return null;
    }
    const named = FINISH[this.#finish];
    // Some servers end an answer that calls tools with `stop`.
    const finishReason = named === 'stop' && this.calls().length ? 'toolCalls' : named;
    if (!finishReason) {
      throw new StreamFailure(`the provider stopped with "${this.#finish}"`, 502);
    }
    const usage = this.#usage;
    return {
      finishReason,
      ...(usage && {
        usage: {
          inputTokens: numberAt(usage, 'prompt_tokens') ?? 0,
          outputTokens: numberAt(usage, 'completion_tokens') ?? 0,
          cachedInputTokens: numberAt(usage.prompt_tokens_details, 'cached_tokens') ?? 0,
        },
      }),
    };
  }

  remember(message: AssistantMessage): void {
    if (this.#reasoning || this.#details.length) {
      this.#keep(message, {
        ...(this.#reasoning && { reasoning_content: this.#reasoning }),
        ...(this.#details.length && { reasoning_details: this.#details }),
      });
    }
  }
}

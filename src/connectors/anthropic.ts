import type { AssistantMessage, ChatRequest, FinishReason, ProviderSession, ToolChoice } from '@tensorpass/aiconnect';
import { createSession } from '../connector.ts';
import type { Assembly, ConnectorOptions, Finished, RawCall, Wire } from '../connector.ts';
import { isObject, numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { inlineImage, partsOf, schemaInstruction, systemText, textOf } from '../messages.ts';
import { StreamFailure, statusOf } from '../streamFailure.ts';
import { TurnMemory } from '../turnMemory.ts';

// Claude's Messages API: https://platform.claude.com/docs/en/api/messages

const VERSION = '2026-10-21';
// The API requires a limit. Reasoning counts toward it.
const MAX_TOKENS = 16_000;

const STATUS: Record<string, number> = {
  authentication_error: 401, billing_error: 402, permission_error: 403, not_found_error: 404, request_too_large: 413,
  rate_limit_error: 429, api_error: 500, timeout_error: 504, overloaded_error: 529,
};

const FINISH: Record<string, FinishReason> = {
  end_turn: 'stop', stop_sequence: 'stop', tool_use: 'toolCalls', max_tokens: 'length',
  model_context_window_exceeded: 'length', refusal: 'contentFilter',
};

interface Turn {
  blocks: Json[];
  // Everything the model read before it wrote the turn.
  prefix: string;
}

/** A session that answers with a Claude API key. */
export function anthropicSession(options: ConnectorOptions): ProviderSession {
  return createSession(anthropicWire(), options);
}

export function anthropicWire(): Wire {
  const memory = new TurnMemory<Turn>();
  return {
    providerId: 'anthropic',
    providerName: 'Claude',
    baseUrl: 'https://api.anthropic.com',
    path: '/v1/messages',
    headers: (credential) => ({ 'x-api-key': credential, 'anthropic-version': VERSION }),
    open(request, model, thinking) {
      const { options, tools } = request;
      const schema = options?.responseFormat?.schema;
      const system = systemText(request, schema ? '' : schemaInstruction(request), toolInstruction(options?.toolChoice));
      const read = {
        ...(system && { system }),
        ...(tools?.length && {
          tools: tools.map(({ name, description, inputSchema }) => ({ name, description, input_schema: inputSchema })),
        }),
      };
      const messages = messagesOf(request, memory, read);
      const prefix = JSON.stringify({ ...read, messages });
      const body = {
        model,
        max_tokens: options?.maxTokens ?? MAX_TOKENS,
        stream: true,
        ...read,
        messages,
        // Temperature and top_p are left out: this version of the API refuses them.
        ...(options?.stop?.length && { stop_sequences: options.stop }),
        ...(tools?.length && { tool_choice: toolChoiceOf(options?.toolChoice, options?.parallelToolCalls) }),
        ...((schema || thinking) && {
          output_config: { ...(schema && { format: { type: 'json_schema', schema } }), ...(thinking && { effort: thinking }) },
        }),
      };
      const assembly = new AnthropicAssembly(model, (message, blocks) => {
        memory.save([...request.messages, message], { blocks, prefix });
      });
      return { body, assembly };
    },
  };
}

function toolChoiceOf(choice: ToolChoice | undefined, parallel: boolean | undefined): Json {
  return choice === 'none'
    ? { type: 'none' }
    : { type: 'auto', ...(parallel === false && { disable_parallel_tool_use: true }) };
}

// Claude's current models refuse a forced tool with a 400, so the instruction asks for it.
function toolInstruction(choice: ToolChoice | undefined): string {
  if (typeof choice === 'object') {
    return `Call the tool ${choice.name} before you answer.`;
  }
  return choice === 'required' ? 'Call one of the tools before you answer.' : '';
}

function messagesOf(request: ChatRequest, memory: TurnMemory<Turn>, read: Json): Json[] {
  const messages: { role: 'user' | 'assistant'; content: Json[] }[] = [];
  const turns = memory.findAll(request.messages);
  for (const [at, message] of request.messages.entries()) {
    if (message.role === 'system') {
      continue;
    }
    if (message.role === 'assistant') {
      const content = turnOf(message, turns[at], JSON.stringify({ ...read, messages }));
      // The API refuses a turn with nothing in it.
      if (content.length) {
        messages.push({ role: 'assistant', content });
      }
      continue;
    }
    const content = message.role === 'tool'
      ? [{ type: 'tool_result', tool_use_id: message.toolCallId, content: textOf(message.content) }]
      : partsOf<Json>(message.content, (text) => ({ type: 'text', text }), imageBlock);
    const last = messages.at(-1);
    // The results of one answer's calls go back together, in one user message.
    if (last?.role === 'user') {
      last.content.push(...content);
    } else {
      messages.push({ role: 'user', content });
    }
  }
  return messages;
}

/**
 * The turn as Claude wrote it, reasoning included. A reasoning block is valid only after the exact text it was written
 * for: current models answer 400 when an earlier message, a tool or the instructions changed, so the reasoning stays out
 * of a conversation the site edited.
 */
function turnOf(message: AssistantMessage, turn: Turn | undefined, prefix: string): Json[] {
  if (turn) {
    return turn.prefix === prefix ? turn.blocks : turn.blocks.filter((block) => !textAt(block, 'type').includes('thinking'));
  }
  return [
    ...(message.content ? [{ type: 'text', text: message.content }] : []),
    ...(message.toolCalls ?? []).map((call) => ({ type: 'tool_use', id: call.id, name: call.name, input: call.arguments })),
  ];
}

function imageBlock(url: string): Json {
  const inline = inlineImage(url);
  const source = inline ? { type: 'base64', media_type: inline.mediaType, data: inline.data } : { type: 'url', url };
  return { type: 'image', source };
}

class AnthropicAssembly implements Assembly {
  model: string;
  text = '';
  readonly #blocks: Json[] = [];
  readonly #inputs = new Map<number, string>();
  readonly #keep: (message: AssistantMessage, blocks: Json[]) => void;
  #usage = { input: 0, output: 0, cached: 0 };
  #stop = '';
  #closed = false;

  constructor(model: string, keep: (message: AssistantMessage, blocks: Json[]) => void) {
    this.model = model;
    this.#keep = keep;
  }

  add(event: Json): string {
    const index = numberAt(event, 'index') ?? 0;
    switch (event.type) {
      case 'message_start': {
        const message = objectAt(event, 'message');
        const usage = objectAt(message, 'usage');
        this.model = textAt(message, 'model') || this.model;
        this.#usage.cached = numberAt(usage, 'cache_read_input_tokens') ?? 0;
        this.#usage.input = (numberAt(usage, 'input_tokens') ?? 0) + this.#usage.cached
          + (numberAt(usage, 'cache_creation_input_tokens') ?? 0);
        return '';
      }
      case 'content_block_start':
        this.#blocks[index] = { ...objectAt(event, 'content_block') };
        return this.#append(textAt(event.content_block, 'text'));
      case 'content_block_delta':
        return this.#delta(index, objectAt(event, 'delta'));
      case 'message_delta':
        this.#stop = textAt(event.delta, 'stop_reason') || this.#stop;
        this.#usage.output = numberAt(event.usage, 'output_tokens') ?? this.#usage.output;
        return '';
      case 'message_stop':
        this.#closed = true;
        return '';
      case 'error': {
        const error = objectAt(event, 'error');
        throw new StreamFailure(textAt(error, 'message'), statusOf(textAt(error, 'type'), STATUS));
      }
      default:
        return '';
    }
  }

  #delta(index: number, delta: Json): string {
    const block = this.#blocks[index] ??= { type: 'text', text: '' };
    switch (delta.type) {
      case 'text_delta':
        block.text = textAt(block, 'text') + textAt(delta, 'text');
        return this.#append(textAt(delta, 'text'));
      case 'input_json_delta':
        this.#inputs.set(index, (this.#inputs.get(index) ?? '') + textAt(delta, 'partial_json'));
        return '';
      case 'thinking_delta':
        block.thinking = textAt(block, 'thinking') + textAt(delta, 'thinking');
        return '';
      case 'signature_delta':
        block.signature = textAt(block, 'signature') + textAt(delta, 'signature');
        return '';
      default:
        return '';
    }
  }

  #append(text: string): string {
    this.text += text;
    return text;
  }

  calls(): RawCall[] {
    return this.#blocks.flatMap((block, index) => (block.type === 'tool_use'
      ? [{ id: textAt(block, 'id'), name: textAt(block, 'name'), arguments: this.#inputs.get(index) || JSON.stringify(block.input) }]
      : []));
  }

  finished(): Finished | null {
    if (!this.#closed) {
      return null;
    }
    if (this.#stop === 'schema_enforcement_failed') {
      throw new StreamFailure('the answer did not match its schema', 502);
    }
    const finishReason = FINISH[this.#stop];
    if (!finishReason) {
      throw new StreamFailure(`the answer stopped with "${this.#stop}"`, 502);
    }
    const { input, output, cached } = this.#usage;
    return {
      finishReason,
      usage: { inputTokens: input, outputTokens: output, cachedInputTokens: cached },
    };
  }

  remember(message: AssistantMessage): void {
    const kept = new Set((message.toolCalls ?? []).map((call) => call.id));
    const blocks = this.#blocks.flatMap((block, index) => {
      if (block.type !== 'tool_use') {
        return block.type === 'text' && !block.text ? [] : [block];
      }
      return kept.has(textAt(block, 'id')) ? [{ ...block, input: inputOf(this.#inputs.get(index), block.input) }] : [];
    });
    if (blocks.length) {
      this.#keep(message, blocks);
    }
  }
}

function inputOf(streamed: string | undefined, whole: unknown): unknown {
  return streamed ? JSON.parse(streamed) : isObject(whole) ? whole : {};
}


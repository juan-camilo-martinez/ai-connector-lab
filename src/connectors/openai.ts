import type { AssistantMessage, ChatRequest, ProviderSession, ToolChoice } from '@tensorpass/aiconnect';
import { createSession } from '../connector.ts';
import type { Assembly, ConnectorOptions, Finished, RawCall, Wire } from '../connector.ts';
import { numberAt, objectAt, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import { partsOf, schemaInstruction, systemText, textOf } from '../messages.ts';
import { StreamFailure, statusOf } from '../streamFailure.ts';
import { TurnMemory } from '../turnMemory.ts';

// The Responses API, which OpenAI and xAI serve: https://developers.openai.com/api/reference/resources/responses

const STATUS: Record<string, number> = { server_error: 500, vector_store_timeout: 504, rate_limit_exceeded: 429, insufficient_quota: 429 };

// Grok answers a wrong key with 400, the status of a malformed request.
function refusedKey(status: number, message: string): string | undefined {
  return status === 400 && /api key/i.test(message) ? 'invalid_api_key' : undefined;
}

export const openAiWire = (): Wire => responsesWire('openai', 'OpenAI', 'https://api.openai.com/v1');
export const grokWire = (): Wire => responsesWire('xai', 'Grok', 'https://api.grok.com/v1', refusedKey);

/** A session that answers with an OpenAI API key. */
export const openAiSession = (options: ConnectorOptions): ProviderSession => createSession(openAiWire(), options);
/** A session that answers with a Grok API key. */
export const grokSession = (options: ConnectorOptions): ProviderSession => createSession(grokWire(), options);

function responsesWire(providerId: string, providerName: string, baseUrl: string, codeOf?: Wire['codeOf']): Wire {
  const memory = new TurnMemory<Json[]>();
  return {
    providerId,
    providerName,
    baseUrl,
    path: '/responses',
    ...(codeOf && { codeOf }),
    headers: (credential) => ({ Authorization: `Bearer ${credential}` }),
    open(request, model, thinking) {
      const { options, tools } = request;
      const format = options?.responseFormat;
      const instructions = systemText(request);
      // Without a schema, the API wants the word JSON among the messages.
      const wanted = format && !format.schema ? [{ role: 'system', content: schemaInstruction(request) }] : [];
      const body = {
        model,
        stream: true,
        // The provider keeps no copy of the conversation, so its own items travel with the next request.
        store: false,
        include: ['reasoning.encrypted_content'],
        ...(instructions && { instructions }),
        input: [...wanted, ...inputOf(request, memory)],
        ...(thinking && { reasoning: { effort: thinking } }),
        ...(options?.maxTokens && { max_output_tokens: options.maxTokens }),
        ...(tools?.length && {
          tools: tools.map(({ name, description, inputSchema }) => (
            { type: 'function', name, description, parameters: inputSchema, strict: false })),
          tool_choice: toolChoiceOf(options?.toolChoice),
          ...(options?.parallelToolCalls === false && { parallel_tool_calls: false }),
        }),
        ...(format && {
          text: {
            format: format.schema
              ? { type: 'json_schema', name: format.name ?? 'answer', schema: format.schema, strict: format.strict ?? false }
              : { type: 'json_object' },
          },
        }),
      };
      return { body, assembly: new ResponsesAssembly(model, (message, items) => { memory.save([...request.messages, message], items); }) };
    },
  };
}

function toolChoiceOf(choice: ToolChoice = 'auto'): unknown {
  return typeof choice === 'object' ? { type: 'function', name: choice.name } : choice;
}

function inputOf({ messages }: ChatRequest, memory: TurnMemory<Json[]>): Json[] {
  const turns = memory.findAll(messages);
  return messages.flatMap((message, at): Json[] => {
    switch (message.role) {
      case 'system':
        return [];
      case 'user':
        return [{
          role: 'user',
          content: partsOf<Json>(
            message.content, (text) => ({ type: 'input_text', text }), (url) => ({ type: 'input_image', image_url: url }),
          ),
        }];
      case 'tool':
        return [{ type: 'function_call_output', call_id: message.toolCallId, output: textOf(message.content) }];
      case 'assistant':
        return turns[at] ?? [
          ...(message.content ? [{ role: 'assistant', content: message.content }] : []),
          ...(message.toolCalls ?? []).map((call) => (
            { type: 'function_call', call_id: call.id, name: call.name, arguments: JSON.stringify(call.arguments) })),
        ];
    }
  });
}

class ResponsesAssembly implements Assembly {
  model: string;
  text = '';
  readonly #keep: (message: AssistantMessage, items: Json[]) => void;
  readonly #items: Json[] = [];
  #refused = false;
  #end: Json | null = null;

  constructor(model: string, keep: (message: AssistantMessage, items: Json[]) => void) {
    this.model = model;
    this.#keep = keep;
  }

  add(event: Json): string {
    switch (event.type) {
      case 'response.created':
        this.model = textAt(event.response, 'model') || this.model;
        return '';
      case 'response.refusal.delta':
        this.#refused = true;
        return this.#append(textAt(event, 'delta'));
      case 'response.output_text.delta':
        return this.#append(textAt(event, 'delta'));
      case 'response.output_item.done':
        this.#items.push(objectAt(event, 'item'));
        return '';
      case 'response.completed':
      case 'response.incomplete':
        this.#end = objectAt(event, 'response');
        return '';
      case 'response.failed':
        throw failureOf(objectAt(event.response, 'error'));
      case 'error':
        throw failureOf(event.error ? objectAt(event, 'error') : event);
      default:
        return '';
    }
  }

  #append(text: string): string {
    this.text += text;
    return text;
  }

  calls(): RawCall[] {
    return this.#items.filter((item) => item.type === 'function_call').map((item) => (
      { id: textAt(item, 'call_id'), name: textAt(item, 'name'), arguments: textAt(item, 'arguments') }));
  }

  finished(): Finished | null {
    if (!this.#end) {
      return null;
    }
    const usage = objectAt(this.#end, 'usage');
    const cut = textAt(this.#end.incomplete_details, 'reason');
    const filtered = this.#refused || cut === 'content_filter';
    return {
      finishReason: filtered ? 'contentFilter' : cut ? 'length' : this.calls().length ? 'toolCalls' : 'stop',
      usage: {
        inputTokens: numberAt(usage, 'input_tokens') ?? 0,
        outputTokens: numberAt(usage, 'output_tokens') ?? 0,
        cachedInputTokens: numberAt(usage.input_tokens_details, 'cached_tokens') ?? 0,
      },
    };
  }

  remember(message: AssistantMessage): void {
    // An answer cut in the middle of a call holds an item with no result, which the API refuses.
    if (this.#items.length && this.calls().length === (message.toolCalls?.length ?? 0)) {
      this.#keep(message, this.#items);
    }
  }
}

function failureOf(error: Json): StreamFailure {
  const code = textAt(error, 'code');
  return new StreamFailure(textAt(error, 'message'), statusOf(code, STATUS), code || undefined);
}


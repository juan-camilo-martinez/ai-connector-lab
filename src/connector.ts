import { WalletRequestError, refusalCodeOf } from '@tensorpass/aiconnect';
import type {
  AssistantMessage, ChatRequest, ChatResponse, FinishReason, ProviderSession, ToolCall, Usage, WalletFailureCode,
} from '@tensorpass/aiconnect';
import { isObject, listAt, objectAt, textAt } from './json.ts';
import type { Json } from './json.ts';
import { events } from './sse.ts';
import { StreamFailure } from './streamFailure.ts';

/** A tool call as a provider ends it: its arguments are still the text the model wrote. */
export interface RawCall {
  id: string;
  name: string;
  arguments: string;
}

export interface Finished {
  finishReason: FinishReason;
  usage?: Usage;
}

/** Reads one streamed answer of one provider. */
export interface Assembly {
  model: string;
  text: string;
  calls(): RawCall[];
  /** Takes an event and returns the text it adds. Throws `StreamFailure` for an error the provider sends. */
  add(event: Json): string;
  /** The end of the answer, or null while the provider's closing event has not arrived. */
  finished(): Finished | null;
  /** Keeps what the provider wants back with the next request, once the answer is whole. */
  remember(message: AssistantMessage): void;
}

/** One account's side of its provider's format. It remembers what its models signed, so an account's sessions share it. */
export interface Wire {
  providerId: string;
  providerName: string;
  baseUrl: string;
  path: string;
  headers(credential: string): Record<string, string>;
  /** The body of a request, and what reads its answer. */
  open(request: ChatRequest, model: string, thinking?: Thinking): { body: Json; assembly: Assembly };
  /** The code of a refusal that its provider explains only in words. */
  codeOf?(status: number, message: string): string | undefined;
}

export type Fetch = (input: string, init: RequestInit) => Promise<Response>;

export interface AccountOptions {
  /** Read again for every request, so a renewed sign in is used at once. */
  credential: () => string | Promise<string>;
  baseUrl?: string;
  fetch?: Fetch;
  /** How long the provider may stay silent before the request ends. */
  silenceMs?: number;
}

/** How long a model thinks before it answers. Every provider has these levels, though not every model takes each one. */
export const THINKING = ['low', 'medium', 'high'] as const;
export type Thinking = (typeof THINKING)[number];

export interface ConnectorOptions extends AccountOptions {
  model: string;
  /** Left out, the model thinks as its provider decides. */
  thinking?: Thinking | undefined;
}

const UNREACHABLE = 502;
const SILENT = 504;
const SILENCE_MS = 5 * 60_000;
const DETAIL_LENGTH = 300;
// Several providers say this only in words, with the status of any bad request.
const TOO_LONG = /prompt is too long|maximum context length|exceeds the maximum number of tokens/i;

/** A session AI Connect can use as it uses its own: `runConversation({ session, … })`. */
export function createSession(wire: Wire, options: ConnectorOptions): ProviderSession {
  return {
    providerId: wire.providerId,
    model: options.model,
    chat: (request) => chat(wire, options, request),
  };
}

async function chat(wire: Wire, options: ConnectorOptions, request: ChatRequest): Promise<ChatResponse> {
  refuseUnreadable(wire, request);
  request.signal?.throwIfAborted();
  // A key pasted with a line break works, and has to be recognised in what the provider repeats.
  const credential = (await options.credential()).trim();
  const fail = (message: string, status: number, code: WalletFailureCode) => new WalletRequestError(
    detailOf(wire, message, credential), status, undefined, code,
  );
  const silence = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const heard = () => {
    clearTimeout(timer);
    timer = setTimeout(() => silence.abort(), options.silenceMs ?? SILENCE_MS);
  };
  const { body, assembly } = wire.open(request, options.model, options.thinking);
  let started = false;
  const start = () => {
    if (!started) {
      started = true;
      request.onStart?.({ providerName: wire.providerName, model: assembly.model });
    }
  };
  try {
    heard();
    const response = await (options.fetch ?? fetch)((options.baseUrl ?? wire.baseUrl) + wire.path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...wire.headers(credential) },
      body: JSON.stringify(body),
      signal: request.signal ? AbortSignal.any([request.signal, silence.signal]) : silence.signal,
    });
    if (!response.ok) {
      const { message, code } = refusalOf(await response.text());
      const { status } = response;
      throw fail(message || `HTTP ${status}`, status, refusalCodeOf(status, wire.codeOf?.(status, message) ?? code));
    }
    if (response.body) {
      for await (const event of events(response.body, heard)) {
        const text = assembly.add(event);
        if (text) {
          start();
          request.onText?.(text);
        }
      }
    }
    const end = assembly.finished();
    if (!end) {
      throw new StreamFailure('the answer ended without its closing event', UNREACHABLE);
    }
    start();
    return answerOf(assembly, end);
  } catch (failure) {
    request.signal?.throwIfAborted();
    if (failure instanceof WalletRequestError) {
      throw failure;
    }
    if (silence.signal.aborted) {
      throw fail('the provider went silent', SILENT, started ? 'answer_interrupted' : 'provider_down');
    }
    if (failure instanceof StreamFailure) {
      const code = started ? 'answer_interrupted' : refusalCodeOf(failure.status, failure.code);
      throw fail(failure.message, failure.status, code);
    }
    const message = failure instanceof Error ? failure.message : String(failure);
    throw fail(message, UNREACHABLE, started ? 'answer_interrupted' : 'provider_unreachable');
  } finally {
    clearTimeout(timer);
  }
}

function answerOf(assembly: Assembly, { finishReason, usage }: Finished): ChatResponse {
  // A call that a limit or a filter cut may be half written, so it never reaches the site's tools.
  const toolCalls = finishReason === 'toolCalls' ? assembly.calls().map(parsedCall) : [];
  const message: AssistantMessage = { role: 'assistant', content: assembly.text, ...(toolCalls.length && { toolCalls }) };
  assembly.remember(message);
  return { message, finishReason, model: assembly.model, ...(usage && { usage }) };
}

function parsedCall({ id, name, arguments: text }: RawCall): ToolCall {
  let value: unknown;
  try {
    value = JSON.parse(text || '{}');
  } catch {
    value = undefined;
  }
  if (!isObject(value)) {
    throw new StreamFailure(`the arguments of ${name} are not a JSON object`, UNREACHABLE);
  }
  return { id, name, arguments: value };
}

/** What a provider said, for the page. It may repeat the credential it refused, which never leaves here. */
export function detailOf({ providerName }: Wire, message: string, credential: string): string {
  return `${providerName}: ${credential ? message.replaceAll(credential, '[credential]') : message}`.slice(0, DETAIL_LENGTH);
}

export function refusalOf(body: string): { message: string; code?: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return { message: body };
  }
  // Gemini wraps the refusal of a stream in a list, and names its reason among the details.
  const refusal: unknown = Array.isArray(parsed) ? parsed[0] : parsed;
  const error = objectAt(refusal, 'error');
  const reason = listAt(error, 'details').map((detail) => textAt(detail, 'reason')).find(Boolean);
  // OpenRouter repeats the status as its code, and names the budget that stopped a request in `limit_source`.
  const message = textAt(error, 'message') || textAt(refusal, 'error') || body;
  const code = textAt(error.metadata, 'limit_source') || reason || (TOO_LONG.test(message) ? 'context_length_exceeded' : textAt(error, 'code'));
  return { message, ...(code && { code }) };
}

function refuseUnreadable(wire: Wire, request: ChatRequest): void {
  for (const { role, content } of request.messages) {
    const parts = typeof content === 'string' ? [] : content;
    if (parts.some((part) => part.type === 'file')) {
      throw new WalletRequestError(`${wire.providerName}: this connector does not send files`, 400, undefined, 'provider_refused');
    }
    if (role === 'tool' && parts.some((part) => part.type === 'image')) {
      throw new WalletRequestError(
        `${wire.providerName}: this connector does not send images in tool results`, 400, undefined, 'tool_images_unsupported',
      );
    }
  }
}

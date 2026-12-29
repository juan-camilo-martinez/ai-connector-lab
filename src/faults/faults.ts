import type { ChatRequest, ChatResponse, ProviderSession } from '@tensorpass/aiconnect';
import { WalletRequestError } from '@tensorpass/aiconnect';
import type { Subject } from '../conformance/suite.ts';
import type { ConnectorOptions, Fetch } from '../connector.ts';

/**
 * Connectors broken on purpose, each in a way real ones break. The suite has to catch every one of them, for every
 * provider: a suite that lets one pass is the suite's own bug.
 */
export interface Fault {
  name: string;
  /** The case that exists for this fault. Others may fail too. */
  caughtBy: string;
  /** Breaks what travels between the connector and its provider. */
  wire?: (send: Fetch) => Fetch;
  /** Breaks how the connector opens. */
  options?: (options: ConnectorOptions & { baseUrl: string }) => ConnectorOptions & { baseUrl: string };
  /** Breaks what the connector gives AI Connect. */
  session?: (session: ProviderSession, reopen: () => ProviderSession, options: ConnectorOptions) => ProviderSession;
}

export function broken(subject: Subject, fault: Fault): Subject {
  return {
    ...subject,
    open(options) {
      const send = fault.wire?.(fetch);
      const changed = { ...fault.options?.(options) ?? options, ...(send && { fetch: send }) };
      const open = () => subject.open(changed);
      return fault.session?.(open(), open, changed) ?? open();
    },
  };
}

type Chat = (request: ChatRequest) => Promise<ChatResponse>;

const chatting = (session: ProviderSession, chat: Chat): ProviderSession => (
  { providerId: session.providerId, model: session.model, chat });

/** Reads the whole answer of the provider as text, changes it and gives it back. */
const rewriting = (change: (text: string) => string) => (send: Fetch): Fetch => async (url, init) => {
  const response = await send(url, init);
  return response.ok ? new Response(change(await response.text()), response) : response;
};

export const FAULTS: Fault[] = [
  {
    name: 'decodes each network chunk on its own',
    caughtBy: 'streamed-answer',
    wire: (send) => async (url, init) => {
      const response = await send(url, init);
      const alone = new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, out) { out.enqueue(new TextEncoder().encode(new TextDecoder().decode(chunk))); },
      });
      return response.ok && response.body ? new Response(response.body.pipeThrough(alone), response) : response;
    },
  },
  {
    name: 'loses the last piece of the text',
    caughtBy: 'streamed-answer',
    session: (session) => chatting(session, (request) => {
      let held = '';
      return session.chat({ ...request, onText: (delta) => { request.onText?.(held); held = delta; } });
    }),
  },
  {
    name: 'reports no usage',
    caughtBy: 'streamed-answer',
    session: (session) => chatting(session, async (request) => {
      const { usage: _usage, ...rest } = await session.chat(request);
      return rest;
    }),
  },
  {
    name: 'waits for the whole answer before it shows any',
    caughtBy: 'streams-early',
    wire: rewriting((text) => text),
  },
  {
    name: 'answers only the first of two parallel calls',
    caughtBy: 'tool-calls',
    session: (session) => chatting(session, async (request) => {
      const response = await session.chat(request);
      const { toolCalls } = response.message;
      return toolCalls ? { ...response, message: { ...response.message, toolCalls: toolCalls.slice(0, 1) } } : response;
    }),
  },
  {
    name: 'swaps the results of two calls',
    caughtBy: 'tool-calls',
    session: (session) => chatting(session, (request) => {
      const results = request.messages.filter((message) => message.role === 'tool').reverse();
      let at = 0;
      return session.chat({
        ...request,
        messages: request.messages.map((message) => (message.role === 'tool'
          ? { ...message, content: results[at++]!.content } : message)),
      });
    }),
  },
  {
    name: "drops the site's instructions",
    caughtBy: 'whole-request',
    session: (session) => chatting(session, (request) => (
      session.chat({ ...request, messages: request.messages.filter(({ role }) => role !== 'system') }))),
  },
  {
    name: 'sends only the last message',
    caughtBy: 'whole-request',
    session: (session) => chatting(session, (request) => (
      session.chat({ ...request, messages: [...request.messages.filter(({ role }) => role === 'system'), request.messages.at(-1)!] }))),
  },
  {
    name: 'sends the tools without what they take',
    caughtBy: 'whole-request',
    session: (session) => chatting(session, ({ tools, ...request }) => (
      session.chat({ ...request, ...(tools && { tools: tools.map((tool) => ({ ...tool, inputSchema: { type: 'object' } })) }) }))),
  },
  {
    name: 'drops the limit of the answer',
    caughtBy: 'whole-request',
    session: (session) => chatting(session, (request) => {
      const { maxTokens: _limit, ...options } = request.options ?? {};
      return session.chat({ ...request, options });
    }),
  },
  {
    name: 'forgets the reasoning between requests',
    caughtBy: 'reasoning-returned',
    // A session per request, so the memory of the conversation starts empty each time.
    session: (session, reopen) => chatting(session, (request) => reopen().chat(request)),
  },
  {
    name: 'drops the schema',
    caughtBy: 'structured-answer',
    session: (session) => chatting(session, (request) => {
      const { responseFormat: _format, ...options } = request.options ?? {};
      return session.chat({ ...request, options });
    }),
  },
  {
    name: 'repeats a refused request',
    caughtBy: 'expired-sign-in',
    session: (session) => chatting(session, (request) => session.chat(request).catch(() => session.chat(request))),
  },
  {
    name: 'keeps the credential it first read',
    caughtBy: 'expired-sign-in',
    options: (options) => {
      const first = options.credential();
      return { ...options, credential: () => first };
    },
  },
  {
    name: 'puts the credential in the error',
    caughtBy: 'expired-sign-in',
    session: (session, _reopen, { credential }) => chatting(session, (request) => session.chat(request).catch(async (error: unknown) => {
      throw error instanceof WalletRequestError
        ? new WalletRequestError(`refused ${await credential()}`, error.status, undefined, error.code) : error;
    })),
  },
  {
    name: 'reads every refusal as an outage',
    caughtBy: 'no-credit',
    session: (session) => chatting(session, (request) => session.chat(request).catch((error: unknown) => {
      throw error instanceof WalletRequestError ? new WalletRequestError(error.message, 500, undefined, 'provider_down') : error;
    })),
  },
  {
    name: 'gives a cut answer as whole',
    caughtBy: 'cut-answer',
    session: (session) => chatting(session, async (request) => {
      let content = '';
      try {
        return await session.chat({ ...request, onText: (delta) => { content += delta; request.onText?.(delta); } });
      } catch (error) {
        if (content && !request.signal?.aborted) {
          return { message: { role: 'assistant', content }, finishReason: 'stop', model: session.model };
        }
        throw error;
      }
    }),
  },
  {
    name: 'ignores the stop button',
    caughtBy: 'visitor-stops',
    session: (session) => chatting(session, ({ signal: _signal, ...request }) => session.chat(request)),
  },
  {
    name: 'gives a cut call to the tools',
    caughtBy: 'cut-call',
    session: (session) => chatting(session, async (request) => {
      const response = await session.chat(request);
      return response.finishReason === 'length'
        ? { ...response, message: { ...response.message, toolCalls: [{ id: 'call_a', name: 'get_price', arguments: {} }] } }
        : response;
    }),
  },
  {
    name: 'reads a blocked answer as finished',
    caughtBy: 'blocked-answer',
    session: (session) => chatting(session, async (request) => {
      const response = await session.chat(request);
      return response.finishReason === 'contentFilter' ? { ...response, finishReason: 'stop' } : response;
    }),
  },
];

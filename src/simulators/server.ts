import { createServer } from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { isObject, textAt } from '../json.ts';
import type { Json } from '../json.ts';
import type { Format, Given, RequestFacts, SimulatedRequest } from './format.ts';
import type { Scene } from './scene.ts';

export interface Simulator {
  baseUrl: string;
  /** The requests that arrived, in order. */
  requests: SimulatedRequest[];
  /** What the simulator answered 400 to: the request broke the provider's rules. */
  problems: string[];
  /** Whether the client left before the answer ended. */
  left: Promise<void>;
  read(at: number): RequestFacts;
  close(): Promise<void>;
}

// Small, so lines and events are cut across network chunks.
const CHUNK_BYTES = 40;

/** The scene of each request in order, or the one a request deserves. */
export type Play = Scene[] | ((request: SimulatedRequest) => Scene);

/**
 * A provider on a local port that plays one scene per request, and refuses what the real one would refuse. `lists` are
 * the pages of the account's models, by path.
 */
export async function simulate(
  format: Format, play: Play, credential: string, lists: Record<string, unknown> = {},
): Promise<Simulator> {
  const requests: SimulatedRequest[] = [];
  const problems: string[] = [];
  const given: Given = new Map();
  let leave = (): void => undefined;
  const left = new Promise<void>((resolve) => { leave = resolve; });
  const server = createServer((incoming, response) => {
    void answer(incoming, response);
  });

  async function answer(incoming: IncomingMessage, response: ServerResponse): Promise<void> {
    const request = await read(incoming);
    const reply = (status: number, body: unknown) => {
      response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
    };
    const sent = format.credential(request.headers) ?? '';
    if (incoming.method === 'GET') {
      const list = sent === credential ? lists[request.path] : undefined;
      const { status, body } = format.refusal(sent === credential ? 'model' : 'credential', sent);
      reply(list ? 200 : status, list ?? body);
      return;
    }
    const scene = (Array.isArray(play) ? play[requests.length] : play(request)) ?? { text: ['An answer nobody asked for.'] };
    requests.push(request);
    if (scene.refusal || sent !== credential) {
      const { status, body } = format.refusal(scene.refusal ?? 'credential', sent);
      reply(status, body);
      return;
    }
    const problem = request.path !== format.path ? `No route ${request.path}`
      : request.body.stream === true ? format.problem(request, given) : 'stream: this server only streams';
    if (problem) {
      problems.push(problem);
      reply(400, { error: { message: problem } });
      return;
    }
    response.on('close', () => {
      if (!response.writableFinished) {
        leave();
      }
    });
    response.writeHead(200, { 'Content-Type': 'text/event-stream' });
    const bytes = Buffer.from(format.stream(scene, textAt(request.body, 'model'), given).join(''));
    for (const chunk of chunksOf(bytes)) {
      response.write(chunk);
      // Lets each chunk leave on its own.
      await new Promise(setImmediate);
    }
    if (!scene.hold) {
      response.end();
    }
  }

  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve); });
  return {
    baseUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    requests,
    problems,
    left,
    read: (at) => format.read(requests[at]?.body ?? {}),
    close: () => new Promise((resolve) => {
      server.close(() => { resolve(); });
      server.closeAllConnections();
    }),
  };
}

/** Cuts every few bytes, and always inside a character of more than one byte. */
function* chunksOf(bytes: Buffer): Generator<Buffer> {
  let from = 0;
  for (let at = 1; at <= bytes.length; at += 1) {
    const insideCharacter = at < bytes.length && (bytes[at]! & 0xc0) === 0x80;
    if (insideCharacter || at - from === CHUNK_BYTES || at === bytes.length) {
      yield bytes.subarray(from, at);
      from = at;
    }
  }
}

async function read(incoming: IncomingMessage): Promise<SimulatedRequest> {
  const chunks: Buffer[] = [];
  for await (const chunk of incoming) {
    chunks.push(chunk as Buffer);
  }
  let body: Json = {};
  try {
    const parsed: unknown = JSON.parse(Buffer.concat(chunks).toString());
    body = isObject(parsed) ? parsed : {};
  } catch {
    // An unreadable body stays empty, and the format's rules refuse it.
  }
  const headers = Object.fromEntries(Object.entries(incoming.headers).map(([name, value]) => [name, String(value)]));
  return { path: incoming.url ?? '', headers, body };
}

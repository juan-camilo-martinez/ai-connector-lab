import { isObject } from './json.ts';
import type { Json } from './json.ts';
import { StreamFailure } from './streamFailure.ts';

/**
 * The JSON events of a server-sent stream. A character split between two network chunks is read whole. A
 * complete event that is not JSON fails the answer, since text may be missing; half an event at the end is what a cut
 * connection leaves, and the connector notices that its provider's closing event never came.
 */
export async function* events(body: ReadableStream<Uint8Array>, heard: () => void): AsyncGenerator<Json> {
  const decoder = new TextDecoder();
  const reader = body.getReader();
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      heard();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      // A lone CR at the end may be half of a CRLF, so it waits for the next chunk.
      const held = !done && buffer.endsWith('\r') ? '\r' : '';
      const ready = buffer.slice(0, buffer.length - held.length).replace(/\r\n?/g, '\n');
      const blocks = ready.split('\n\n');
      const rest = blocks.pop() ?? '';
      buffer = rest + held;
      for (const block of blocks) {
        const event = parse(block, true);
        if (event) {
          yield event;
        }
      }
      const last = done ? parse(rest, false) : null;
      if (last) {
        yield last;
      }
      if (done) {
        return;
      }
    }
  } finally {
    // Reached early when the reader stops at an error or an abort: the connection is let go.
    await reader.cancel().catch(() => undefined);
  }
}

function parse(block: string, complete: boolean): Json | null {
  const lines = block.split('\n').filter((line) => line.startsWith('data:'));
  const data = lines.map((line) => line.slice(5).trimStart()).join('\n');
  if (!data) {
    return null;
  }
  if (data === '[DONE]') {
    return { done: true };
  }
  try {
    const event: unknown = JSON.parse(data);
    return isObject(event) ? event : null;
  } catch {
    if (complete) {
      throw new StreamFailure('the stream holds an event that is not JSON', 502);
    }
    return null;
  }
}

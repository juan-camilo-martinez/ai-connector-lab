import { createHash } from 'node:crypto';
import type { ChatMessage } from '@tensorpass/aiconnect';

/**
 * What belongs to an answer but has no field in AI Connect's messages: the signed reasoning its provider wants back, or
 * the model that wrote it. It is kept under the whole conversation up to that answer, so an equal answer in another
 * chat, or later in the same one, never gets it. A page that reloads starts with an empty memory, and the connector then
 * rebuilds the turn from its text and its calls.
 */
export class TurnMemory<Kept> {
  readonly #turns = new Map<string, Kept>();
  readonly #limit: number;

  constructor(limit = 2000) {
    this.#limit = limit;
  }

  save(conversation: ChatMessage[], kept: Kept): void {
    this.#put(turnKeys(conversation).at(-1) ?? '', kept);
    const oldest = this.#turns.keys().next();
    if (this.#turns.size > this.#limit && !oldest.done) {
      this.#turns.delete(oldest.value);
    }
  }

  /** What was kept of each message of a conversation, in its place. */
  findAll(conversation: ChatMessage[]): (Kept | undefined)[] {
    return turnKeys(conversation).map((key) => {
      const kept = this.#turns.get(key);
      if (kept !== undefined) {
        // A turn still in use is the last to be forgotten.
        this.#put(key, kept);
      }
      return kept;
    });
  }

  #put(key: string, kept: Kept): void {
    this.#turns.delete(key);
    this.#turns.set(key, kept);
  }
}

/** A key for each message that stands for it and all before it. The instructions are left out: a site may renew them. */
function turnKeys(conversation: ChatMessage[]): string[] {
  let key = '';
  return conversation.map((message) => {
    if (message.role !== 'system') {
      const calls = message.role === 'assistant' ? message.toolCalls ?? [] : [];
      const id = message.role === 'tool' ? message.toolCallId : '';
      const said = JSON.stringify([message.role, message.content, id, calls.map((call) => [call.id, call.name, call.arguments])]);
      key = createHash('sha256').update(key).update(said).digest('base64');
    }
    return key;
  });
}

import type { ChatRequest, ContentPart } from '@tensorpass/aiconnect';

export function systemText({ messages }: ChatRequest, ...extra: string[]): string {
  const own = messages.flatMap((message) => (message.role === 'system' ? [message.content] : []));
  return [...own, ...extra].filter(Boolean).join('\n\n');
}

/** The text of a content, for the messages that carry only text. */
export function textOf(content: string | ContentPart[]): string {
  return typeof content === 'string'
    ? content
    : content.flatMap((part) => (part.type === 'text' ? [part.text] : [])).join('\n');
}

/** A content as text and image parts, each written in the provider's own shape. */
export function partsOf<T>(content: string | ContentPart[], text: (text: string) => T, image: (url: string) => T): T[] {
  if (typeof content === 'string') {
    return [text(content)];
  }
  return content.flatMap((part) => {
    if (part.type === 'text') {
      return [text(part.text)];
    }
    return part.type === 'image' ? [image(part.url)] : [];
  });
}

export function inlineImage(url: string): { mediaType: string; data: string } | null {
  const match = /^data:([^;,]+);base64,(.*)$/s.exec(url);
  return match ? { mediaType: match[1]!, data: match[2]! } : null;
}

export function schemaInstruction({ options }: ChatRequest): string {
  const format = options?.responseFormat;
  if (!format) {
    return '';
  }
  return format.schema
    ? `Answer only with a JSON value that matches this JSON Schema:\n${JSON.stringify(format.schema)}`
    : 'Answer only with a JSON object.';
}

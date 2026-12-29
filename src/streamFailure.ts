/** An error a provider sends inside a stream that opened with status 200. */
export class StreamFailure extends Error {
  readonly status: number;
  readonly code: string | undefined;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

/**
 * The status of an error that came without one. `known` holds the failures of the provider itself: any other code refuses
 * this request, as a policy does, and must not read as an outage that another model could answer.
 */
export function statusOf(code: string, known: Record<string, number>): number {
  return code ? known[code] ?? 400 : 500;
}

import type { ProviderSession } from '@tensorpass/aiconnect';
import type { ConnectorOptions } from '../connector.ts';
import type { Format } from '../simulators/format.ts';
import { simulate } from '../simulators/server.ts';
import { CASES, MODEL, VALID } from './cases.ts';
import type { ConformanceCase } from './cases.ts';

export interface Subject {
  name: string;
  /** The wire its provider speaks. */
  format: Format;
  /** Opens the connector under test against the given address. */
  open(options: ConnectorOptions & { baseUrl: string }): ProviderSession;
}

export interface CaseResult {
  id: string;
  title: string;
  passed: boolean;
  reason?: string;
}

// A connector that never settles fails its case; it does not hold the suite.
const CASE_MS = 4000;

export async function checkCase(subject: Subject, test: ConformanceCase): Promise<CaseResult> {
  const { id, title } = test;
  const provider = await simulate(subject.format, test.scenes, VALID);
  let credential = test.credential ?? VALID;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const session = subject.open({ baseUrl: provider.baseUrl, model: MODEL, credential: () => credential });
    const late = new Promise<never>((_, reject) => {
      timer = setTimeout(() => { reject(new Error('the session never settled')); }, CASE_MS);
    });
    await Promise.race([test.run({ session, provider, renew: (value) => { credential = value; } }), late]);
    return { id, title, passed: true };
  } catch (failure) {
    const reason = failure instanceof Error ? failure.message.split('\n')[0] : String(failure);
    return { id, title, passed: false, ...(reason && { reason }) };
  } finally {
    clearTimeout(timer);
    await provider.close();
  }
}

export async function check(subject: Subject, cases = CASES): Promise<CaseResult[]> {
  return Promise.all(cases.map((test) => checkCase(subject, test)));
}

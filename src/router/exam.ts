import type { Effort, Judge } from './judge.ts';
import { UNSURE, roleFor } from './judge.ts';
import { ROLES } from './roles.ts';
import type { Role } from './roles.ts';

export interface Question {
  id: string;
  lang: string;
  text: string;
  effort: Effort;
  stakes: boolean;
}

export interface Grade {
  asked: number;
  right: number;
  /** Sent to a weaker model than the message needs: the mistake that costs quality. */
  tooWeak: string[];
  /** Messages with something at stake that a weaker model than the strongest got: the mistake that must not happen. */
  risked: string[];
  /** Sent to a stronger model than needed: the mistake that costs money. */
  tooStrong: string[];
  /** How many messages each role answered. */
  shares: Record<Role, number>;
}

export async function grade(questions: Question[], judge: Judge): Promise<Grade> {
  const result: Grade = {
    asked: questions.length, right: 0, tooWeak: [], risked: [], tooStrong: [], shares: { fast: 0, standard: 0, strong: 0 },
  };
  for (const { id, text, effort, stakes } of questions) {
    const needed = ROLES.indexOf(roleFor({ effort, confidence: 1, stakes: stakes ? 1 : 0 }).role);
    const { role } = roleFor(await Promise.resolve(judge({ message: text, before: '' })).catch(() => UNSURE));
    const given = ROLES.indexOf(role);
    result.shares[role] += 1;
    if (given === needed) {
      result.right += 1;
    } else {
      (given < needed ? result.tooWeak : result.tooStrong).push(id);
    }
    if (stakes && given < needed) {
      result.risked.push(id);
    }
  }
  return result;
}

import { WalletRequestError, failureCodeOf } from '@tensorpass/aiconnect';
import type { ChatRequest, ChatResponse, ProviderSession, WalletFailureCode } from '@tensorpass/aiconnect';
import type { Account } from '../accounts/account.ts';
import type { Catalogue } from '../accounts/catalogue.ts';
import type { ModelProfile } from '../accounts/profile.ts';
import type { Thinking } from '../connector.ts';
import { textOf } from '../messages.ts';
import { TurnMemory } from '../turnMemory.ts';
import { UNSURE, modelJudge, roleFor } from './judge.ts';
import type { Assessment, Judge } from './judge.ts';
import { ROLES, ladderOf, thinkingOf } from './roles.ts';
import type { Basis, Ladder, Needs, Preferences, Role } from './roles.ts';

export interface AccountModel extends ModelProfile {
  account: Account;
}

/** Why a model answers, for the site to show or to log. It holds nothing of what the visitor wrote. */
export interface Decision {
  model: string;
  providerId: string;
  role: Role;
  reason: string;
  basis: Basis;
  /** How long the model was told to think, where the same one has several roles. */
  thinking?: Thinking;
  /** The models that failed before this one, with why. */
  skipped: { model: string; code: WalletFailureCode }[];
}

export interface RouterOptions {
  accounts: Account[];
  /** Public facts of the models, for the providers that list only names. */
  catalogue?: Catalogue;
  /** Judges each message. By default the account's own fast model does. */
  judge?: Judge;
  preferences?: Preferences;
  onDecision?: (decision: Decision) => void;
  /** How long the list of an account's models holds. */
  refreshMs?: number;
}

const HOUR = 3_600_000;
// An account whose list failed is asked again soon.
const RETRY = 60_000;
const CHARACTERS_PER_TOKEN = 3;
const NO_NEEDS: Needs = { tools: false, schema: false, images: false, tokens: 0 };

// What another model may still answer, and what stops every model of the account. A request its provider refuses, such as
// one against its policy, is never tried on another model.
const MODEL_FAILURES: WalletFailureCode[] = [
  'model_unavailable', 'conversation_too_long', 'provider_down', 'provider_unreachable', 'account_limit',
];
const ACCOUNT_FAILURES: WalletFailureCode[] = ['account_signed_out', 'account_key_invalid', 'account_no_credit'];

/**
 * A session that answers each message with the model of the person's own accounts that suits it. AI Connect uses it as
 * any other session. It reads which models the accounts have, so it works the same for one account or several, whoever
 * makes them, and it follows the accounts when their models change.
 */
export class Router implements ProviderSession {
  readonly providerId = 'router';
  readonly model = 'auto';
  readonly #options: RouterOptions;
  // The model that asked for tools reads their results: only it can use its signed reasoning.
  readonly #turns = new TurnMemory<{ model: AccountModel; role: Role }>();
  #models: AccountModel[] = [];
  // The models a provider lists and then says it does not have, until when they are left alone.
  #retired: { id: string; account: Account; until: number }[] = [];
  // The models that refused to be told how long to think, though the catalogue says they take it.
  readonly #untold = new WeakMap<Account, Set<string>>();
  #readAt = -Infinity;
  #reading: Promise<void> | null = null;

  constructor(options: RouterOptions) {
    this.#options = options;
  }

  /** The models the accounts have now. An account that cannot be read is left out, unless none can. */
  async detect(): Promise<AccountModel[]> {
    this.#reading ??= this.#read().finally(() => { this.#reading = null; });
    await this.#reading;
    return this.#models;
  }

  /** The model of each role, for a request with the given needs. */
  async ladder(needs: Needs = NO_NEEDS, signal?: AbortSignal): Promise<Ladder<AccountModel> | null> {
    return ladderOf(await orStop(this.#current(), signal), needs, this.#options.preferences);
  }

  async chat(request: ChatRequest): Promise<ChatResponse> {
    const needs = needsOf(request);
    let ladder = await this.ladder(needs, request.signal);
    if (!ladder) {
      throw new WalletRequestError('No model of the connected accounts can answer this request', 404, undefined, 'model_unavailable');
    }
    const { role, reason, first } = await this.#choose(request, ladder);
    const skipped: Decision['skipped'] = [];
    const tried = new Set<AccountModel>();
    let left = this.#models;
    let failure: unknown;
    for (let model: AccountModel | undefined = first; model; model = nextOf(ladder, role, tried)) {
      const { id, account, contextTokens } = model;
      const { basis }: Ladder<AccountModel> = ladder;
      tried.add(model);
      let shown = false;
      const level = thinkingOf(ladder, model, role);
      try {
        const response = await this.#open(model, level).chat({
          ...request,
          onStart: (start) => {
            const thinking = this.#takes(model, level);
            this.#options.onDecision?.({
              model: id, providerId: account.providerId, role, reason, basis, ...(thinking && { thinking }), skipped: [...skipped],
            });
            request.onStart?.(start);
          },
          onText: (delta) => {
            shown = true;
            request.onText?.(delta);
          },
        });
        this.#turns.save([...request.messages, response.message], { model, role });
        return response;
      } catch (error) {
        const code = failureCodeOf(error);
        // Once the visitor read part of an answer, another one never follows it.
        if (shown || !code || ![...MODEL_FAILURES, ...ACCOUNT_FAILURES].includes(code)) {
          throw error;
        }
        failure ??= error;
        skipped.push({ model: id, code });
        // What fails for good leaves, and the roles are given again among the models that stay.
        if (ACCOUNT_FAILURES.includes(code)) {
          left = left.filter((other) => other.account !== account);
        } else if (code === 'conversation_too_long') {
          left = left.filter((other) => !tried.has(other) && (other.contextTokens ?? Infinity) > (contextTokens ?? 0));
        } else if (code === 'model_unavailable') {
          left = left.filter((other) => other.id !== id || other.account !== account);
          this.#retire(id, account);
        }
        ladder = ladderOf(left, needs, this.#options.preferences);
        if (!ladder) {
          break;
        }
      }
    }
    throw failure;
  }

  /** A session that thinks at a level, or as its provider decides where the model turns out not to take it. */
  #open(model: AccountModel, level: Thinking | undefined): ProviderSession {
    const { id, account } = model;
    return {
      providerId: account.providerId,
      model: id,
      chat: async (request) => {
        const thinking = this.#takes(model, level);
        try {
          return await account.open(id, thinking).chat(request);
        } catch (error) {
          if (!thinking || !refusesLevel(error)) {
            throw error;
          }
          this.#untold.set(account, (this.#untold.get(account) ?? new Set()).add(id));
          return account.open(id).chat(request);
        }
      },
    };
  }

  #takes({ id, account }: AccountModel, level: Thinking | undefined): Thinking | undefined {
    return this.#untold.get(account)?.has(id) ? undefined : level;
  }

  #retire(id: string, account: Account): void {
    this.#retired.push({ id, account, until: Date.now() + this.#refreshMs });
    // The account's models changed, so its list is read again for the next message.
    this.#readAt = -Infinity;
  }

  get #refreshMs(): number {
    return this.#options.refreshMs ?? HOUR;
  }

  async #choose(request: ChatRequest, ladder: Ladder<AccountModel>): Promise<{ role: Role; reason: string; first: AccountModel }> {
    const { messages, signal } = request;
    const last = messages.at(-1);
    const at = messages.findLastIndex((message) => message.role === 'assistant');
    const asked = messages[at];
    if (last?.role === 'tool' && asked) {
      const turn = this.#turns.findAll(messages)[at];
      const model = turn && [...Object.values(ladder.roles), ...ladder.ranked]
        .find(({ id, account }) => id === turn.model.id && account === turn.model.account);
      return model
        ? { role: turn.role, reason: 'it asked for these results', first: model }
        : { role: 'strong', reason: 'the model that asked for these results is not known', first: ladder.roles.strong };
    }
    const { strong } = ladder.roles;
    const level = thinkingOf(ladder, strong, 'strong');
    if (ROLES.every((role) => ladder.roles[role] === strong && thinkingOf(ladder, strong, role) === level)) {
      return { role: 'strong', reason: 'one model suits everything here', first: ladder.roles.strong };
    }
    const judge = this.#options.judge ?? await this.#ownJudge();
    let assessment: Assessment;
    try {
      assessment = await judge({ message: last ? textOf(last.content) : '', before: asked ? textOf(asked.content) : '' }, signal);
    } catch {
      signal?.throwIfAborted();
      assessment = UNSURE;
    }
    const { role, reason } = roleFor(assessment);
    return { role, reason, first: ladder.roles[role] };
  }

  async #ownJudge(): Promise<Judge> {
    const ladder = await this.ladder({ ...NO_NEEDS, schema: true });
    return ladder ? modelJudge(this.#open(ladder.judge, thinkingOf(ladder, ladder.judge, 'fast'))) : () => UNSURE;
  }

  async #current(): Promise<AccountModel[]> {
    if (Date.now() - this.#readAt < this.#refreshMs) {
      return this.#models;
    }
    try {
      return await this.detect();
    } catch (error) {
      // An older list still names models that very likely answer.
      if (this.#models.length) {
        return this.#models;
      }
      throw error;
    }
  }

  async #read(): Promise<void> {
    const { accounts, catalogue } = this.#options;
    const lists = await Promise.allSettled(accounts.map((account) => account.models(catalogue)));
    const now = Date.now();
    this.#retired = this.#retired.filter(({ until }) => until > now);
    const read = lists.flatMap((list, at) => {
      const account = accounts[at]!;
      if (list.status === 'fulfilled') {
        return list.value.filter(({ id }) => !this.#retired.some((gone) => gone.id === id && gone.account === account))
          .map((model) => ({ ...model, account }));
      }
      // A list that failed to arrive says nothing of the models. An account that is closed has none.
      const closed = ACCOUNT_FAILURES.some((code) => code === failureCodeOf(list.reason));
      return closed ? [] : this.#models.filter((model) => model.account === account);
    });
    const refused = lists.find((list) => list.status === 'rejected');
    if (!read.length && refused) {
      throw refused.reason;
    }
    this.#models = read;
    this.#readAt = refused ? now - Math.max(0, this.#refreshMs - RETRY) : now;
  }
}

/**
 * The model to try after the ones that failed: a stronger role first, then the rest from the strongest down. What needs
 * the strong model waits for the visitor to ask again before it goes to a much weaker one.
 */
function nextOf(ladder: Ladder<AccountModel>, role: Role, tried: Set<AccountModel>): AccountModel | undefined {
  const from = role === 'strong' ? ROLES.indexOf(role) : ROLES.indexOf(role) + 1;
  const stronger = ROLES.slice(from).map((name) => ladder.roles[name]);
  const rest = ladder.ranked.filter((model) => role !== 'strong' || ladder.capable.has(model));
  return [...stronger, ...rest].find((model) => !tried.has(model));
}

/** The result of some work, or the visitor's stop if it comes first. */
async function orStop<T>(work: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) {
    return work;
  }
  let stop = (): void => undefined;
  const stopped = new Promise<never>((_, reject) => {
    stop = () => { reject(signal.reason); };
    signal.addEventListener('abort', stop);
  });
  try {
    signal.throwIfAborted();
    return await Promise.race([work, stopped]);
  } finally {
    signal.removeEventListener('abort', stop);
  }
}

/** Whether a provider refused a request for the level of thinking it asked for. */
function refusesLevel(error: unknown): boolean {
  return failureCodeOf(error) === 'provider_refused' && error instanceof Error && /effort|thinking|reasoning/i.test(error.message);
}

function needsOf({ messages, tools, options }: ChatRequest): Needs {
  const parts = messages.flatMap(({ content }) => (typeof content === 'string' ? [] : content));
  const characters = messages.reduce((sum, { content }) => sum + textOf(content).length, 0) + JSON.stringify(tools ?? []).length;
  return {
    tools: Boolean(tools?.length),
    schema: Boolean(options?.responseFormat?.schema),
    images: parts.some((part) => part.type === 'image'),
    tokens: Math.ceil(characters / CHARACTERS_PER_TOKEN) + (options?.maxTokens ?? 0),
  };
}

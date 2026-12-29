import type { ModelProfile } from '../accounts/profile.ts';
import { blended } from '../accounts/profile.ts';
import type { Thinking } from '../connector.ts';

export const ROLES = ['fast', 'standard', 'strong'] as const;
/** What a model is for, next to the others of the same accounts. No role is tied to a name. */
export type Role = (typeof ROLES)[number];

/** What a request needs of the model that answers it. */
export interface Needs {
  tools: boolean;
  schema: boolean;
  images: boolean;
  tokens: number;
}

export interface Preferences {
  /** The model a person chose for a role. It wins over every rule, while the account offers it and it fits the request. */
  models?: Partial<Record<Role, string>>;
  /** The most an answer may cost, in dollars per million written tokens. */
  maxOutputPrice?: number;
  /** Whether to use free variants, whose limits are low and whose providers may keep what they read. */
  allowFree?: boolean;
}

/** What the roles were given by: measured intelligence, price as its stand-in, or nothing at all. */
export type Basis = 'intelligence' | 'price' | 'unknown';

export interface Ladder<Model extends ModelProfile> {
  roles: Record<Role, Model>;
  basis: Basis;
  /** The model that judges the messages: the fast one, unless nobody measured it. */
  judge: Model;
  /** Every model that can answer, the strongest first. */
  ranked: Model[];
  /** The ones that can stand in for the strong model. */
  capable: Set<Model>;
}

// How much of the strongest model's intelligence each role asks for. The cheapest model that reaches it gets the role.
// The strong role leaves a little room: a point of the index is noise, and it can cost ten times more.
const SHARE: Record<Role, number> = { fast: 0.5, standard: 0.8, strong: 0.97 };

/** Gives each role to a model of the accounts, or null when none of them can answer the request. */
export function ladderOf<Model extends ModelProfile>(models: Model[], needs: Needs, preferences: Preferences = {}): Ladder<Model> | null {
  const fitting = models.filter((model) => fits(model, needs));
  const usable = fitting.filter((model) => allowed(model, preferences));
  // A model nobody describes is the last resort: it may draw, or cost anything.
  const known = usable.filter((model) => model.chat);
  const chat = known.length ? known : usable;
  const chosen = ROLES.map((role) => fitting.find(({ id }) => id === preferences.models?.[role]));
  const { basis, ranked, byRole, capable } = rank(chat.length ? chat : chosen.filter((model) => model !== undefined));
  if (!ranked.length) {
    return null;
  }
  const roles = Object.fromEntries(ROLES.map((role) => [role, byRole(role)])) as Record<Role, Model>;
  const judge = chosen[0] ?? roles.fast;
  // No measured model is only for the easy messages, so one that nobody measured may take them for less.
  if (roles.fast === roles.standard || roles.fast === roles.strong) {
    roles.fast = standIn(ranked, roles.fast) ?? roles.fast;
  }
  ROLES.forEach((role, at) => { roles[role] = chosen[at] ?? roles[role]; });
  return { roles, basis, judge, ranked, capable: new Set(capable) };
}

const LEVEL: Record<Role, Thinking> = { fast: 'low', standard: 'medium', strong: 'high' };

/**
 * How long a model thinks in a role. A model alone in its role thinks as its provider decides. One that has several thinks
 * less for the easy messages and more for the hard ones, where it can be told to.
 */
export function thinkingOf<Model extends ModelProfile>({ roles }: Ladder<Model>, model: Model, role: Role): Thinking | undefined {
  const shared = ROLES.filter((name) => roles[name] === model).length > 1;
  return shared ? model.thinking?.find((level) => level === LEVEL[role]) : undefined;
}

// A price far below its maker's others is the only sign of a model too small, and an old one may be worse than it costs.
const LEAST_PRICE = 0.2;
const YEAR = 365 * 24 * 3600;

/** The cheapest unmeasured model of the same maker that is close enough in price and in age to stand in for a measured one. */
function standIn<Model extends ModelProfile>(models: Model[], measured: Model): Model | undefined {
  const { maker, released, intelligence } = measured;
  if (!intelligence || !maker || released === null) {
    return undefined;
  }
  return models.filter((model) => model.intelligence === null && model.maker === maker && model.released !== null
    && model.released >= released - YEAR && costOf(model) < costOf(measured) && costOf(model) >= LEAST_PRICE * costOf(measured))
    .sort((a, b) => costOf(a) - costOf(b) || b.released! - a.released!)[0];
}

interface Ranking<Model> {
  basis: Basis;
  ranked: Model[];
  byRole(role: Role): Model;
  capable: Model[];
}

function rank<Model extends ModelProfile>(models: Model[]): Ranking<Model> {
  const priced = models.filter(({ price }) => price).sort((a, b) => costOf(b) - costOf(a) || a.id.length - b.id.length);
  const rest = (first: Model[]) => [...first, ...models.filter((model) => !first.includes(model))];
  const measured = priced.filter(({ intelligence }) => intelligence)
    .sort((a, b) => worthOf(b) - worthOf(a) || costOf(a) - costOf(b));
  if (measured.length) {
    const reaching = (role: Role) => measured.filter((model) => worthOf(model) >= SHARE[role] * worthOf(measured[0]!));
    return { basis: 'intelligence', ranked: rest(measured), byRole: (role) => cheapest(reaching(role)), capable: reaching('standard') };
  }
  if (priced.length) {
    // Without a measure, only the order of the prices says something: the dearest, the one in the middle and the cheapest.
    const middle = Math.floor((priced.length - 1) / 2);
    const place: Record<Role, number> = { strong: 0, standard: middle, fast: priced.length - 1 };
    return { basis: 'price', ranked: rest(priced), byRole: (role) => priced[place[role]]!, capable: priced.slice(0, middle + 1) };
  }
  return { basis: 'unknown', ranked: models, byRole: () => models[0]!, capable: models };
}

const costOf = ({ price }: ModelProfile): number => (price ? blended(price) : Infinity);
const worthOf = ({ intelligence }: ModelProfile): number => intelligence ?? 0;

// Between two at the same price, the first of the ranking is the more intelligent one.
function cheapest<Model extends ModelProfile>(ranked: Model[]): Model {
  return ranked.reduce((best, model) => (costOf(model) < costOf(best) ? model : best));
}

function fits(model: ModelProfile, needs: Needs): boolean {
  return model.chat !== false
    && !(needs.tools && model.tools === false)
    && !(needs.schema && model.schemas === false)
    && !(needs.images && model.images === false)
    && (model.contextTokens === null || needs.tokens <= model.contextTokens);
}

function allowed({ id, price }: ModelProfile, { maxOutputPrice, allowFree = false }: Preferences): boolean {
  return (allowFree || !id.endsWith(':free')) && (maxOutputPrice === undefined || (price !== null && price.output <= maxOutputPrice));
}

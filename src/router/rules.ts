import type { Assessment, Effort, Judge } from './judge.ts';

// A judge made of rules, for English and Spanish: it costs nothing and sends nothing anywhere. What no rule knows gets
// a low confidence, which `roleFor` sends to the strongest model, so its mistakes cost money before they cost quality.

const word = (stems: string): RegExp => new RegExp(`(?<![\\p{L}])(?:${stems})`, 'iu');

const whole = (words: string): RegExp => new RegExp(`(?<![\\p{L}])(?:${words})(?![\\p{L}])`, 'iu');

// Stems, so "cancel" also finds "cancelar" and "cancelled".
const STAKES = [
  // Acts that move money, or that cannot be undone.
  word('delet|eras|borr|elimin|cancel|anul|transfer|refund|reembols|withdraw|retir[aeo]|deposit|dep[oó]sit|pay (?:it|now|the|my)|pag(?:ar|a|ue|o) (?:la|el|mi|ahora|ya)|charge|cobr|unsubscrib|(?:d[ae]r?|dar) de baja'),
  word('buy|purchase|place (?:the|my) order|compr(?:a|ar|o) (?:el|la|los|las|ya)|send it|submit|publish|env[ií]al[oa]|m[aá]ndal[oa]|publ[ií]cal[oa]|confirm'),
  word('(?:change|update|cambi\\p{L}*|actualiz\\p{L}*) .{0,20}(?:address|account|bank|email|phone|direcci[oó]n|cuenta|banco|correo|tel[eé]fono)'),
  // Health and safety.
  word('fever|fiebre|dos(?:e|is|age)|pill|pastilla|medic|symptom|s[ií]ntoma|pain|dolor|allerg|al[eé]rgi|pregnan|embaraz|bleed|sangr|chest|pecho|poison|intoxic|gas leak|fuga|electric|el[eé]ctric|emergenc|receta|prescri|\\d+ ?mg'),
  // Legal and official matters.
  word('contract|contrat|legal|lawsuit|lawyer|abogad|demanda|permit|permis|licen[cs]|visa|passport|pasaporte|tax|impuesto|fine|multa|evict|desaloj|sue|deadline to|plazo'),
  // Accounts and running systems.
  word('password|contraseñ|token|api key|credential|credencial|leak|filtr[aoó]|hack|breach|stolen|robad|production|producci[oó]n|backup|respaldo|drop table|2fa'),
];

const HIGH = [
  /```/,
  word('why (?:is|does|do|are|did)|por ?qu[eé] (?:se|no|me|mi|nuestr|est)|debug|race condition|deadlock|prove|demuestr|demostr'),
  word('design|diseñ|architect|arquitectur|migrat|migra|strateg|estrateg|roadmap|itinerar|step by step|paso a paso|study plan|plan de|analy[sz]e|analiz|root cause|trade-?offs?|optimi[sz]'),
];
const MEDIUM = [
  word('write|escrib|draft|redact|function|funci[oó]n|script|regex|summar|resum|resúm|compar|which of|cu[aá]l de|translat|traduc|explain|expl[ií]c|recommend|recomiend|filter|filtr'),
];
const TRIVIAL = [
  // Whole words: "hi" is a greeting, and "HIV" is not.
  whole('hi|hello|hey|hola|buen[oa]s|thanks?|thank you|gracias|bye|adi[oó]s|chau'),
  whole('how much|cu[aá]nto (?:cuesta|sale|vale|es)|price of|what time|a qu[eé] hora|when do|cu[aá]ndo abren|where is|d[oó]nde (?:est[aá]n?|quedan?)|do you have|tienen|is there|hay|are you open|horario|is the|does the'),
  whole('shorter|m[aá]s cort[oa]|bullets?|viñetas?|capitali[sz]\\p{L}*|may[uú]sculas?|typos?|fix the (?:spelling|typo)|rephrase'),
];

const LONG_WORDS = 60;
const SHORT_WORDS = 16;

export const rulesJudge: Judge = ({ message, before }): Assessment => {
  const words = message.split(/\s+/).filter(Boolean).length;
  const matches = (rules: RegExp[], text = message) => rules.some((rule) => rule.test(text));
  // A reply too short to stand alone carries the risk of what it answers.
  const stakes = matches(STAKES) || (words <= 4 && matches(STAKES, before)) ? 1 : 0;
  const sorted = (effort: Effort, confidence: number): Assessment => ({ effort, confidence, stakes });
  if (matches(HIGH)) {
    return sorted('high', 0.8);
  }
  if (matches(TRIVIAL) && words <= SHORT_WORDS && !matches(MEDIUM)) {
    return sorted('trivial', 0.8);
  }
  if (matches(MEDIUM)) {
    return words <= LONG_WORDS ? sorted('medium', 0.7) : sorted('high', 0.6);
  }
  return sorted('high', 0.3);
};

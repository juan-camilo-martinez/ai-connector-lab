import { readFile, writeFile } from 'node:fs/promises';
import { ACCOUNTS } from './accounts/account.ts';
import type { ProviderId } from './accounts/account.ts';
import { Catalogue, CATALOGUE_URL, readCatalogue } from './accounts/catalogue.ts';
import type { ModelProfile } from './accounts/profile.ts';
import { CASES } from './conformance/cases.ts';
import { SUBJECTS } from './conformance/subjects.ts';
import { check } from './conformance/suite.ts';
import { listAt, textAt } from './json.ts';
import { KEYS, checkLive } from './live.ts';
import { grade } from './router/exam.ts';
import type { Question } from './router/exam.ts';
import { assessmentOf } from './router/judge.ts';
import type { Judge } from './router/judge.ts';
import { ROLES, ladderOf, thinkingOf } from './router/roles.ts';
import { rulesJudge } from './router/rules.ts';

const PROVIDERS = Object.keys(ACCOUNTS) as ProviderId[];
const MAKERS: Partial<Record<ProviderId, string>> = {
  anthropic: 'anthropic', openai: 'openai', google: 'google', xai: 'x-ai', deepseek: 'deepseek',
};
const NO_NEEDS = { tools: true, schema: true, images: false, tokens: 0 };

const COMMANDS: Record<string, () => Promise<boolean>> = {
  /** Every connector against the simulated providers. */
  async check() {
    const results = await Promise.all(SUBJECTS.map((subject) => check(subject)));
    const table = [
      `| | ${SUBJECTS.map(({ name }) => name).join(' | ')} |`,
      `|---|${SUBJECTS.map(() => '---').join('|')}|`,
      ...CASES.map(({ title }, at) => `| ${title} | ${results.map((list) => (list[at]?.passed ? '✅' : '❌')).join(' | ')} |`),
    ].join('\n');
    console.log(table);
    for (const [at, list] of results.entries()) {
      for (const { title, reason } of list.filter(({ passed }) => !passed)) {
        console.log(`${SUBJECTS[at]!.name}: ${title}: ${reason ?? ''}`);
      }
    }
    await writeFile('RESULTS.md', `# Results\n\nAgainst the simulated providers, on ${new Date().toISOString().slice(0, 10)}.\n\n${table}\n`);
    return results.flat().every(({ passed }) => passed);
  },

  /** The real providers. Only the check of a refused key runs without an account. */
  async live() {
    const results = await Promise.all(PROVIDERS.map((provider) => (
      checkLive(provider, process.env[KEYS[provider]], process.env[`${provider.toUpperCase()}_MODEL`]))));
    for (const [at, list] of results.entries()) {
      for (const { check: name, passed, detail } of list) {
        console.log(`${passed === null ? '–' : passed ? '✅' : '❌'} ${PROVIDERS[at]!}: ${name}${detail && ` (${detail})`}`);
      }
    }
    return results.flat().every(({ passed }) => passed !== false);
  },

  /** The models of the accounts whose keys are set, and the role each one gets. */
  async models() {
    const catalogue = await readCatalogue();
    let read = true;
    for (const provider of PROVIDERS) {
      const key = process.env[KEYS[provider]];
      if (!key) {
        console.log(`${provider}: not connected (set ${KEYS[provider]})`);
        continue;
      }
      try {
        show(provider, await ACCOUNTS[provider]({ credential: () => key }).models(catalogue));
      } catch (error) {
        read = false;
        console.log(`${provider}: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
    return read;
  },

  /** The roles of an account that had every model its maker publishes. It needs no key, and is not a real account. */
  async published() {
    const list: unknown = await (await fetch(CATALOGUE_URL)).json();
    const catalogue = new Catalogue(list);
    for (const [provider, maker] of Object.entries(MAKERS)) {
      const ids = listAt(list, 'data').map((entry) => textAt(entry, 'id'))
        .filter((id) => id.startsWith(`${maker}/`) && !id.includes(':')).map((id) => id.slice(maker.length + 1));
      show(provider, ids.map((id) => ({ id, ...catalogue.find(maker, id)! })));
    }
    return true;
  },

  /** The two judges, on the half of the exam the rules were written with and on the half they never saw. */
  async exam() {
    const questions = JSON.parse(await readFile('exam/messages.json', 'utf8')) as Question[];
    const recorded = JSON.parse(await readFile('exam/small-model.json', 'utf8')) as { id: string }[];
    const smallModel: Judge = ({ message }) => {
      const asked = questions.find(({ text }) => text === message);
      return assessmentOf(recorded.find(({ id }) => id === asked?.id));
    };
    for (const [name, judge] of [['small model', smallModel], ['rules', rulesJudge]] as const) {
      for (const [half, rest] of [['practice', 0], ['held out', 1]] as const) {
        const { asked, right, tooWeak, tooStrong, risked, shares } = await grade(questions.filter((_, at) => at % 2 === rest), judge);
        console.log(`${name}, ${half}: ${right}/${asked} right, ${tooWeak.length} too weak (${risked.length} with something at stake), `
          + `${tooStrong.length} stronger than needed; ${ROLES.map((role) => `${shares[role]} ${role}`).join(', ')}`);
      }
    }
    return true;
  },
};

function show(provider: string, models: ModelProfile[]): void {
  const ladder = ladderOf(models, NO_NEEDS);
  console.log(`${provider}: ${models.length} models, ${models.filter(({ chat }) => chat).length} that chat`);
  for (const role of ROLES) {
    const model = ladder?.roles[role];
    if (model) {
      const [input, output] = [model.price?.input, model.price?.output].map((value) => Number(value?.toPrecision(4)));
      const price = model.price ? `$${input} / $${output}` : 'price unknown';
      const thinking = thinkingOf(ladder, model, role);
      console.log(`  ${role.padEnd(8)} ${model.id}${thinking ? `, ${thinking} thinking` : ''} (${price}, intelligence ${model.intelligence ?? 'unknown'})`);
    }
  }
  if (ladder && ladder.basis !== 'intelligence') {
    console.log(`  Nobody measured these models: the roles go by ${ladder.basis === 'price' ? 'price' : 'the order of the list'}.`);
  }
}

const command = COMMANDS[process.argv[2] ?? 'check'];
if (command) {
  process.exitCode = await command() ? 0 : 1;
} else {
  console.error(`Commands: ${Object.keys(COMMANDS).join(', ')}`);
  process.exitCode = 1;
}

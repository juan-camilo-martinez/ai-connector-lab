import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { failureCodeOf, runConversation } from '@tensorpass/aiconnect';
import type { ChatMessage, ToolSource } from '@tensorpass/aiconnect';
import { ACCOUNTS } from '../src/accounts/account.ts';
import type { ProviderId } from '../src/accounts/account.ts';
import { Catalogue } from '../src/accounts/catalogue.ts';
import { textAt } from '../src/json.ts';
import type { Json } from '../src/json.ts';
import type { Assessment, Judge } from '../src/router/judge.ts';
import { Router } from '../src/router/router.ts';
import type { Decision, RouterOptions } from '../src/router/router.ts';
import { anthropicFormat } from '../src/simulators/anthropic.ts';
import { openRouterFormat } from '../src/simulators/chatCompletions.ts';
import type { SimulatedRequest } from '../src/simulators/format.ts';
import { geminiFormat } from '../src/simulators/gemini.ts';
import { openAiFormat } from '../src/simulators/responses.ts';
import type { Scene } from '../src/simulators/scene.ts';
import { simulate } from '../src/simulators/server.ts';
import type { Simulator } from '../src/simulators/server.ts';
import { catalogueEntry } from './support/catalogue.ts';

const KEY = 'an-account-key';
const catalogue = new Catalogue({ data: [
  catalogueEntry('openai/gpt-star', { price: [8, 40], intelligence: 60 }),
  catalogueEntry('openai/gpt-sun', { price: [2, 10], intelligence: 52 }),
  catalogueEntry('openai/gpt-earth', { price: [1, 5], intelligence: 40 }),
  catalogueEntry('openai/gpt-moon', { price: [0.1, 0.5], intelligence: 20 }),
  // Dearer than any other, and measured by nobody.
  catalogueEntry('openai/gpt-special', { price: [40, 200] }),
  catalogueEntry('openai/gpt-draws', { price: [0, 0], writes: ['image'] }),
  catalogueEntry('google/gemini-neon', { price: [3, 15], intelligence: 57 }),
  catalogueEntry('google/gemini-argon', { price: [0.3, 1], intelligence: 35, reads: ['text'] }),
] });
const OPENAI = { '/models': { data: ['gpt-moon', 'gpt-special', 'gpt-earth', 'gpt-star', 'gpt-draws', 'gpt-sun', 'embeds'].map((id) => ({ id })) } };
const GOOGLE = { '/models?pageSize=1000': { models: ['gemini-argon', 'gemini-neon'].map((id) => ({ name: `models/${id}`, supportedGenerationMethods: ['generateContent'] })) } };
const FORMATS = { openai: openAiFormat, google: geminiFormat, anthropic: anthropicFormat, openrouter: openRouterFormat };
const ASK: ChatMessage[] = [{ role: 'user', content: 'A question' }];

const judged = (effort: Assessment['effort'], confidence = 0.9, stakes = 0): Judge => () => ({ effort, confidence, stakes });
/** Answers with the name of the model that was asked. */
const named = ({ body }: SimulatedRequest): Scene => ({ text: [textAt(body, 'model')] });

interface Connected {
  provider: keyof typeof FORMATS & ProviderId;
  lists: Json;
  play?: (request: SimulatedRequest) => Scene;
  key?: string;
}

async function connected(
  accounts: Connected[], options: Partial<RouterOptions>, run: (router: Router, servers: Simulator[], decisions: Decision[]) => Promise<void>,
): Promise<void> {
  const servers = await Promise.all(accounts.map(({ provider, lists, play = named }) => simulate(FORMATS[provider], play, KEY, lists)));
  const decisions: Decision[] = [];
  try {
    const router = new Router({
      accounts: accounts.map(({ provider, key = KEY }, at) => ACCOUNTS[provider]({ credential: () => key, baseUrl: servers[at]!.baseUrl })),
      catalogue, judge: judged('high'), onDecision: (decision) => decisions.push(decision), ...options,
    });
    await run(router, servers, decisions);
    assert.deepEqual(servers.flatMap(({ problems }) => problems), []);
  } finally {
    await Promise.all(servers.map((server) => server.close()));
  }
}

const roles = async (router: Router) => {
  const ladder = await router.ladder();
  return ladder && { fast: ladder.roles.fast.id, standard: ladder.roles.standard.id, strong: ladder.roles.strong.id, basis: ladder.basis };
};
const answerOf = async (router: Router, messages = ASK) => (await router.chat({ messages })).message.content;

describe('the router gives the roles', () => {
  it("to each account's own models, whoever makes them", () => connected(
    [{ provider: 'openai', lists: OPENAI }], {},
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'gpt-earth', standard: 'gpt-sun', strong: 'gpt-star', basis: 'intelligence' });
    },
  ).then(() => connected([{ provider: 'google', lists: GOOGLE }], {}, async (router) => {
    assert.deepEqual(await roles(router), { fast: 'gemini-argon', standard: 'gemini-neon', strong: 'gemini-neon', basis: 'intelligence' });
  })));

  it('across several accounts at once', () => connected(
    [{ provider: 'openai', lists: OPENAI }, { provider: 'google', lists: GOOGLE }], {},
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'gemini-argon', standard: 'gpt-sun', strong: 'gpt-star', basis: 'intelligence' });
    },
  ));

  it('by price where nobody measured the models, and says so', () => connected(
    [{ provider: 'openrouter', lists: { '/models/user': { data: [catalogueEntry('a/small', { price: [1, 1] }), catalogueEntry('a/big', { price: [600, 600] }), catalogueEntry('a/middle', { price: [5, 5] })] } } }], {},
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'a/small', standard: 'a/middle', strong: 'a/big', basis: 'price' });
    },
  ));

  it('all to the only model of an account, without judging anything', () => {
    let asked = 0;
    return connected([{ provider: 'openai', lists: { '/models': { data: [{ id: 'a-model-nobody-knows' }] } } }], { judge: () => { asked += 1; return judged('high')({ message: '', before: '' }); } }, async (router) => {
      assert.equal(await answerOf(router), 'a-model-nobody-knows');
      assert.equal((await roles(router))?.basis, 'unknown');
      assert.equal(asked, 0);
    });
  });

  it('to the models a person chose, while the account has them', () => connected(
    [{ provider: 'openai', lists: OPENAI }], { preferences: { models: { fast: 'gpt-moon', strong: 'gpt-that-left' }, maxOutputPrice: 100 } },
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'gpt-moon', standard: 'gpt-sun', strong: 'gpt-star', basis: 'intelligence' });
    },
  ));

  it('to a model a person chose, also one nobody describes or over their price limit', () => connected(
    [{ provider: 'openai', lists: OPENAI }], { preferences: { models: { fast: 'embeds', strong: 'gpt-star' }, maxOutputPrice: 10 } },
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'embeds', standard: 'gpt-sun', strong: 'gpt-star', basis: 'intelligence' });
    },
  ));

  const YEAR = 365 * 24 * 3600;
  const MEASURED = catalogueEntry('a/measured', { price: [2, 10], intelligence: 50 });
  const listing = (...entries: Json[]): Connected[] => [{ provider: 'openrouter', lists: { '/models/user': { data: entries } } }];

  it('the fast one to a cheaper model nobody measured, where no measured one is only for easy messages', () => connected(
    listing(MEASURED, catalogueEntry('a/light', { price: [1, 5] }), catalogueEntry('a/lighter', { price: [0.5, 2.5] })), {},
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'a/lighter', standard: 'a/measured', strong: 'a/measured', basis: 'intelligence' });
      assert.equal((await router.ladder())?.judge.id, 'a/measured', 'a model nobody measured judges the messages');
    },
  ));

  it('the fast one to an unmeasured model also where only the normal and the easy messages share a model', () => connected(
    listing(MEASURED, catalogueEntry('a/strong', { price: [4, 20], intelligence: 60 }), catalogueEntry('a/light', { price: [1, 5] })), {},
    async (router) => {
      assert.deepEqual(await roles(router), { fast: 'a/light', standard: 'a/measured', strong: 'a/strong', basis: 'intelligence' });
    },
  ));

  it('never the fast one to an unmeasured model that is tiny, old, dearer, or made by somebody else', () => connected(
    listing(
      MEASURED, catalogueEntry('a/tiny', { price: [0.3, 1.5] }), catalogueEntry('b/other', { price: [1, 5] }), catalogueEntry('a/dear', { price: [3, 15] }),
      catalogueEntry('a/old', { price: [1, 5], released: 1_790_000_000 - YEAR - 1 }), catalogueEntry('a/listens', { price: [1, 5], writes: ['audio'] }),
    ), {},
    async (router) => { assert.equal((await roles(router))?.fast, 'a/measured'); },
  ));

  it('never the fast one to an unmeasured model where a measured one has it already', () => connected(
    listing(MEASURED, catalogueEntry('a/small', { price: [1, 5], intelligence: 30 }), catalogueEntry('a/light', { price: [0.5, 2.5] })), {},
    async (router) => { assert.equal((await roles(router))?.fast, 'a/small'); },
  ));

  it('never the strong one to a model far dearer for almost nothing more', () => connected(
    [{ provider: 'openrouter', lists: { '/models/user': { data: [
      catalogueEntry('a/dear', { price: [100, 600], intelligence: 60.1 }), catalogueEntry('a/fair', { price: [5, 25], intelligence: 60 }),
    ] } } }], {},
    async (router) => { assert.equal((await roles(router))?.strong, 'a/fair'); },
  ));

  it('never to a model that a price limit or the request itself rules out', () => connected(
    [{ provider: 'google', lists: GOOGLE }], { judge: judged('trivial') },
    async (router) => {
      const image: ChatMessage[] = [{ role: 'user', content: [{ type: 'text', text: 'What is it?' }, { type: 'image', url: 'data:image/png;base64,AA==' }] }];
      assert.equal(await answerOf(router), 'gemini-argon');
      assert.equal(await answerOf(router, image), 'gemini-neon');
    },
  ).then(() => connected([{ provider: 'openai', lists: OPENAI }], { preferences: { maxOutputPrice: 10 } }, async (router) => {
    assert.equal((await roles(router))?.strong, 'gpt-sun');
  })));
});

describe('the router sends', () => {
  const cases: [string, Assessment, string][] = [
    ['an easy message to the fast model', { effort: 'trivial', confidence: 0.9, stakes: 0 }, 'gpt-earth'],
    ['a normal one to the standard model', { effort: 'medium', confidence: 0.9, stakes: 0 }, 'gpt-sun'],
    ['a hard one to the strong model', { effort: 'high', confidence: 0.9, stakes: 0 }, 'gpt-star'],
    ['an easy one with something at stake to the strong model', { effort: 'trivial', confidence: 0.9, stakes: 0.5 }, 'gpt-star'],
    ['one the judge is not sure of to the strong model', { effort: 'trivial', confidence: 0.59, stakes: 0 }, 'gpt-star'],
  ];
  for (const [name, assessment, model] of cases) {
    it(name, () => connected([{ provider: 'openai', lists: OPENAI }], { judge: () => assessment }, async (router, _servers, decisions) => {
      assert.equal(await answerOf(router), model);
      assert.equal(decisions[0]?.model, model);
      assert.ok(!JSON.stringify(decisions).includes('A question'), "the decision holds the visitor's words");
    }));
  }

  it('to its judge the words of a message that also has a picture', () => {
    let judgedText = '';
    const judge: Judge = ({ message }) => { judgedText = message; return { effort: 'trivial', confidence: 1, stakes: 0 }; };
    return connected([{ provider: 'openai', lists: OPENAI }], { judge }, async (router) => {
      await answerOf(router, [{ role: 'user', content: [{ type: 'text', text: 'What is it?' }, { type: 'image', url: 'data:image/png;base64,AA==' }] }]);
      assert.equal(judgedText, 'What is it?');
    });
  });

  it('to the strong model when the judge fails', () => connected(
    [{ provider: 'openai', lists: OPENAI }], { judge: () => { throw new Error('broken'); } },
    async (router) => { assert.equal(await answerOf(router), 'gpt-star'); },
  ));

  it("each message to the account's own fast model to be judged, by default", () => connected(
    [{
      provider: 'openai', lists: OPENAI,
      play: (request) => (request.body.text ? { text: ['{"effort":"medium","confidence":0.8,"stakes":0.1}'] } : named(request)),
    }],
    { judge: undefined },
    async (router, [server]) => {
      assert.equal(await answerOf(router, [{ role: 'assistant', content: 'Shall I cancel it?' }, { role: 'user', content: 'yes' }]), 'gpt-sun');
      assert.equal(server!.read(0).model, 'gpt-earth');
      assert.ok(JSON.stringify(server!.requests[0]?.body.input).includes('Shall I cancel it?'), 'a bare yes was judged alone');
    },
  ));
});

describe('a model with several roles', () => {
  const only = (levels: string[]): Connected['lists'] => ({ '/models/user': { data: [catalogueEntry('a/only', { price: [1, 1], intelligence: 40, levels })] } });
  const levelsOf = (server: Simulator | undefined) => server!.requests.map(({ body }) => body.reasoning_effort);

  it('thinks less for an easy message and more for a hard one', async () => {
    for (const [effort, level] of [['trivial', 'low'], ['medium', 'medium'], ['high', 'high']] as const) {
      await connected([{ provider: 'openrouter', lists: only(['max', 'high', 'medium', 'low']) }], { judge: judged(effort) }, async (router, [server], decisions) => {
        await answerOf(router);
        assert.deepEqual(levelsOf(server), [level]);
        assert.equal(decisions[0]?.thinking, level);
      });
    }
  });

  it('thinks as its provider decides at a level it does not have', () => connected(
    [{ provider: 'openrouter', lists: only(['high', 'low']) }], { judge: judged('medium') },
    async (router, [server], decisions) => {
      await answerOf(router);
      assert.deepEqual(levelsOf(server), [undefined]);
      assert.ok(!('thinking' in decisions[0]!));
    },
  ));

  it('judges with little thinking', () => connected(
    [{
      provider: 'openrouter', lists: only(['high', 'low']),
      play: ({ body }) => ({ text: [body.response_format ? '{"effort":"high","confidence":0.9,"stakes":0}' : 'ok'] }),
    }], { judge: undefined },
    async (router, [server]) => {
      await answerOf(router);
      assert.deepEqual(levelsOf(server), ['low', 'high']);
    },
  ));

  it('answers without a level when its provider refuses it, and is not asked for one again', async () => {
    const levels: unknown[] = [];
    const decisions: Decision[] = [];
    const account = ACCOUNTS.openrouter({
      credential: () => KEY, baseUrl: 'http://unused.test',
      fetch: async (url, init) => {
        if (url.endsWith('/models/user')) {
          return Response.json(only(['high', 'low'])['/models/user']);
        }
        const { reasoning_effort: level } = JSON.parse(String(init.body)) as Json;
        levels.push(level);
        return level
          ? Response.json({ error: { message: 'reasoning_effort is not supported by this model' } }, { status: 400 })
          : new Response('data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n');
      },
    });
    const router = new Router({ accounts: [account], judge: judged('high'), onDecision: (decision) => decisions.push(decision) });
    assert.equal(await answerOf(router), 'ok');
    assert.equal(await answerOf(router), 'ok');
    assert.deepEqual(levels, ['high', undefined, undefined]);
    assert.ok(decisions.every((decision) => !decision.thinking), 'the decision tells a level the model did not use');
  });

  it('is asked once when its provider refuses the request for another reason', async () => {
    let asked = 0;
    const account = ACCOUNTS.openrouter({
      credential: () => KEY, baseUrl: 'http://unused.test',
      fetch: async (url) => {
        if (url.endsWith('/models/user')) {
          return Response.json(only(['high', 'low'])['/models/user']);
        }
        asked += 1;
        return Response.json({ error: { message: 'This request is against our policy' } }, { status: 400 });
      },
    });
    await assert.rejects(answerOf(new Router({ accounts: [account], judge: judged('high') })), (error) => failureCodeOf(error) === 'provider_refused');
    assert.equal(asked, 1);
  });

  it('thinks as its provider decides where each role has its own model', () => connected(
    [{ provider: 'openai', lists: OPENAI }], {}, async (router, [server]) => {
      await answerOf(router);
      assert.equal(server!.requests[0]?.body.reasoning, undefined);
    },
  ));
});

describe('when a model fails, the router', () => {
  const failing = (broken: string, scene: Scene) => (request: SimulatedRequest) => (textAt(request.body, 'model') === broken ? scene : named(request));

  it('moves to a stronger one, and says what it skipped', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: failing('gpt-earth', { refusal: 'down' }) }], { judge: judged('trivial') },
    async (router, _servers, decisions) => {
      assert.equal(await answerOf(router), 'gpt-sun');
      assert.deepEqual(decisions[0]?.skipped, [{ model: 'gpt-earth', code: 'provider_down' }]);
    },
  ));

  it('stops asking for a model the provider retired', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: failing('gpt-star', { refusal: 'model' }) }], {},
    async (router, [server]) => {
      assert.equal(await answerOf(router), 'gpt-sun');
      const { '/models': list } = OPENAI;
      list.data = list.data.filter(({ id }) => id !== 'gpt-star');
      assert.equal(await answerOf(router), 'gpt-sun');
      assert.deepEqual(server!.requests.map(({ body }) => body.model), ['gpt-star', 'gpt-sun', 'gpt-sun']);
      list.data.push({ id: 'gpt-star' });
    },
  ));

  it('asks a model that is listed but refused only once', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: failing('gpt-star', { refusal: 'model' }) }], {},
    async (router, [server]) => {
      for (let message = 0; message < 3; message += 1) {
        assert.equal(await answerOf(router), 'gpt-sun');
      }
      assert.equal(server!.requests.filter(({ body }) => body.model === 'gpt-star').length, 1);
    },
  ));

  it('never gives what needs the strong model to a much weaker one', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: ({ body }) => (['gpt-star', 'gpt-sun'].includes(textAt(body, 'model')) ? { refusal: 'down' } : { text: ['weak'] }) }],
    { judge: judged('trivial', 0.9, 1) },
    async (router, [server]) => {
      await assert.rejects(answerOf(router), (error) => failureCodeOf(error) === 'provider_down');
      assert.deepEqual(server!.requests.map(({ body }) => body.model), ['gpt-star', 'gpt-sun']);
    },
  ));

  it("never takes a request its provider's policy refused to another model", async () => {
    const asked: string[] = [];
    const account = ACCOUNTS.openai({
      credential: () => KEY, baseUrl: 'http://unused.test',
      fetch: async (url, init) => {
        if (url.endsWith('/models')) {
          return Response.json(OPENAI['/models']);
        }
        asked.push(textAt(JSON.parse(String(init.body)), 'model'));
        return new Response('data: {"type":"response.failed","response":{"error":{"code":"bio_policy","message":"Refused."}}}\n\n');
      },
    });
    const router = new Router({ accounts: [account], catalogue, judge: judged('high') });
    await assert.rejects(answerOf(router), (error) => failureCodeOf(error) === 'provider_refused');
    assert.deepEqual(asked, ['gpt-star']);
  });

  it('takes a conversation that is too long to a model with more room', async () => {
    const asked: string[] = [];
    const list = { data: [
      catalogueEntry('a/short', { price: [5, 5], intelligence: 60, context: 64_000 }), catalogueEntry('a/same', { price: [4, 4], intelligence: 55, context: 64_000 }),
      catalogueEntry('a/long', { price: [1, 1], intelligence: 20, context: 1_000_000 }),
    ] };
    const account = ACCOUNTS.openrouter({
      credential: () => KEY, baseUrl: 'http://unused.test',
      fetch: async (url, init) => {
        if (url.endsWith('/models/user')) {
          return Response.json(list);
        }
        const model = textAt(JSON.parse(String(init.body)), 'model');
        asked.push(model);
        return model === 'a/long'
          ? new Response(`data: {"choices":[{"delta":{"content":"${model}"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`)
          : Response.json({ error: { code: 400, message: "This endpoint's maximum context length is 64000 tokens." } }, { status: 400 });
      },
    });
    const router = new Router({ accounts: [account], judge: judged('high') });
    assert.equal(await answerOf(router, [{ role: 'user', content: '長'.repeat(100_000) }]), 'a/long');
    assert.deepEqual(asked, ['a/short', 'a/long']);
  });

  it('keeps the models of an account whose list fails to arrive', async () => {
    let down = false;
    const listed = (name: string, intelligence: number, breaks: boolean) => ACCOUNTS.openrouter({
      credential: () => KEY, baseUrl: 'http://unused.test',
      fetch: async () => (down && breaks ? new Response('', { status: 500 }) : Response.json({ data: [catalogueEntry(name, { price: [1, 1], intelligence })] })),
    });
    const router = new Router({ accounts: [listed('a/big', 60, true), listed('b/weak', 20, false)], refreshMs: 0 });
    assert.equal((await roles(router))?.strong, 'a/big');
    down = true;
    assert.equal((await roles(router))?.strong, 'a/big');
  });

  it('stops while it reads the lists, when the visitor stops', async () => {
    const account = ACCOUNTS.openai({ credential: () => KEY, baseUrl: 'http://unused.test', fetch: () => new Promise(() => undefined) });
    const stop = new AbortController();
    const answer = new Router({ accounts: [account] }).chat({ messages: ASK, signal: stop.signal });
    stop.abort();
    await assert.rejects(answer, { name: 'AbortError' });
  });

  it('never answers again after the visitor read part of an answer', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: () => ({ text: ['Half an '], failure: true }) }], {},
    async (router, [server]) => {
      await assert.rejects(answerOf(router), (error) => failureCodeOf(error) === 'answer_interrupted');
      assert.equal(server!.requests.length, 1);
    },
  ));

  it('leaves an account without credit at once, for another one', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: () => ({ refusal: 'credit' }) }, { provider: 'google', lists: GOOGLE }], {},
    async (router, [openai]) => {
      assert.equal(await answerOf(router), 'gemini-neon');
      assert.equal(openai!.requests.length, 1);
    },
  ));

  it('tells why the first one failed when none answers', () => connected(
    [{ provider: 'openai', lists: OPENAI, play: () => ({ refusal: 'credit' }) }], {},
    async (router) => { await assert.rejects(answerOf(router), (error) => failureCodeOf(error) === 'account_no_credit'); },
  ));

  it('works with the accounts it can read', () => connected(
    [{ provider: 'openai', lists: OPENAI, key: 'expired' }, { provider: 'google', lists: GOOGLE }], {},
    async (router) => { assert.equal(await answerOf(router), 'gemini-neon'); },
  ).then(() => connected([{ provider: 'openai', lists: OPENAI, key: 'expired' }], {}, async (router) => {
    await assert.rejects(answerOf(router), (error) => failureCodeOf(error) === 'account_key_invalid');
  })));
});

describe('inside AI Connect', () => {
  const tools: ToolSource = {
    listTools: async () => [{ name: 'get_price', description: 'A price.', annotations: { readOnlyHint: true }, inputSchema: { type: 'object', properties: {} } }],
    callTool: async () => '3 €',
  };

  it('the model that asked for a tool reads its result, whatever the next message needs', () => {
    let judgements = 0;
    const judge: Judge = () => { judgements += 1; return { effort: judgements === 1 ? 'medium' : 'high', confidence: 1, stakes: 0 }; };
    const play = ({ body }: SimulatedRequest): Scene => (JSON.stringify(body.input).includes('function_call_output')
      ? { text: [`3 €, says ${textAt(body, 'model')}`] }
      : { reasoning: true, calls: [{ id: 'call_1', name: 'get_price', arguments: {} }] });
    return connected([{ provider: 'openai', lists: OPENAI, play }], { judge }, async (router, [server]) => {
      const added = await runConversation({ session: router, messages: ASK, tools });
      assert.equal(added.at(-1)?.content, '3 €, says gpt-sun');
      assert.equal(judgements, 1);
      assert.equal(server!.requests.length, 2);
    });
  });
});

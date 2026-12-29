# AI connector lab

Two things for apps where people bring their own AI account:

1. A conformance suite: 17 checks for a connector to an AI provider.
2. A router that reads which models the connected accounts have and picks one for each message. It knows no model names in advance.

Both speak the `ProviderSession` contract of [AI Connect](https://github.com/tensorpass/aiconnect), so a session from here works in its `runConversation`. This is an independent project, not affiliated with TensorPass.

```bash
npm install
npm test           # everything, on your machine, with no key
npm run check      # the table of RESULTS.md
npm run live       # the real providers
npm run models     # the models of your accounts and the role each one gets
npm run published  # the same roles if an account had every published model, with no key
```

Node 22.18 or later. Nothing to build.

## The conformance suite

Connectors are included for Claude, OpenAI, Gemini, Grok, DeepSeek and OpenRouter. Each one runs against a simulated provider on a local port that speaks the provider's format and answers 400 to what the real one would refuse: a tool call without its result, a field that does not exist, signed reasoning that did not come back. [RESULTS.md](RESULTS.md) has the table.

To check a connector of your own:

```ts
import { check, openAiFormat } from './src/index.ts';

const results = await check({
  name: 'Mine',
  format: openAiFormat,
  open: ({ baseUrl, model, credential }) => mySession(baseUrl, model, credential),
});
```

A suite can be wrong too, so three things check this one:

- The official libraries of OpenAI, Anthropic and Google read the simulated streams (`test/simulators.test.ts`).
- 20 connectors broken on purpose, such as one that decodes each network chunk alone or one that repeats a refused request, have to fail for every provider (`src/faults`).
- `npm run live` sends a key that is not valid to the six real providers. It is free and needs no account.

That last check found something on 29 December 2026. Gemini's reference documents a 401 with the code `authentication` for a key that is not valid. The API answered 400, inside a list, with the reason `API_KEY_INVALID` among the details. Grok also answers 400, and explains it only in words. A connector that goes by the status tells the visitor "the request was refused" instead of "check your key". The simulators now give the answers the real providers gave.

A free Gemini account showed something else that day: it lists models it may not use. They answer 429 with a limit of zero, which reads as "wait" though waiting does not help. The connector reports such a model as unavailable, and the router leaves it out.

## The router

```ts
import { runConversation } from '@tensorpass/aiconnect';
import { ACCOUNTS, Router, readCatalogue } from './src/index.ts';

const router = new Router({
  accounts: [ACCOUNTS.openai({ credential: () => key })], // one or several, of any provider
  catalogue: await readCatalogue(),
  onDecision: ({ model, role, reason }) => console.log(model, role, reason),
});
await runConversation({ session: router, messages, tools });
```

**It detects.** It asks each account for its models. OpenAI lists only names, and mixes the models that chat with the ones that draw or embed, so OpenRouter's public catalogue completes prices, limits and capabilities. That request says nothing about the account. What nobody states stays unknown: an unknown price is never treated as free.

**It gives roles.** Roles go by the Artificial Analysis intelligence index, next to the most intelligent model of the account. The strong model is the cheapest that reaches 97 % of it, the standard one 80 %, and the fast one 50 %. If nobody measured the models of an account, the order of their prices stands in, and the decision says so. You can choose the model of any role, or set a price limit.

Two rules cover the accounts where one model would get several roles:

- Many models have no measure. Where no measured model is only for the easy messages, the fast role goes to a cheaper unmeasured one of the same maker, at most a year older and no less than a fifth of the price. It never judges the messages, and gets none with something at stake while a measured model can answer.
- A model that keeps several roles thinks less for the easy messages and more for the hard ones, at the levels its provider accepts. If the provider refuses the level, the model answers without it.

With every model published on 29 December 2026, `npm run published` gives these roles:

| | Fast | Standard | Strong |
|---|---|---|---|
| Claude | claude-haiku-5.5 | claude-sonnet-5.6 | claude-opus-5.6 |
| OpenAI | gpt-6.1-terra | gpt-6.2-sol | gpt-6.3-astra |
| Gemini | gemini-3.5-flash-lite (not measured) | gemini-helium | gemini-4-neon |
| Grok | grok-4.3 (not measured) | grok-4.7, medium thinking | grok-4.7, high thinking |
| DeepSeek | deepseek-v4.1-flash-1214, low thinking | the same, as DeepSeek decides | the same, high thinking |

**It decides.** A judge rates the effort of each message and what is at stake. The judge never names a model. Code does: anything with something at stake, and anything the judge is unsure of, goes to the strong model. So does a message whose judge fails or takes more than 10 seconds. A bare "yes" is judged with the answer it replies to.

**It recovers.** If a model is down or gone before the visitor reads anything, another one answers: a stronger one first. A request that needs the strong model does not go to one below 80 % of it because of an outage; the failure is reported. A conversation that is too long goes to a model with more room. A request that a provider refuses, for its policy for example, is never tried elsewhere. After the first word nobody answers twice. The model that asked for a tool is the one that reads its result.

### How good is the judge?

The exam has 72 messages, 35 in English and 37 in Spanish. The rules were written looking at half of them.

| Judge | Practice half | Held-out half | Something at stake, sent to a weaker model |
|---|---|---|---|
| A small model of the account (default) | 35 / 36 | 32 / 36 | 2 of 29 |
| Rules, with no model | 33 / 36 | 23 / 36 | 1 of 29 |

The rules do much worse on messages they had not seen. Of their 13 mistakes there, 11 chose a stronger model than needed, which costs money, and 2 a weaker one.

Read these figures with care. An AI model wrote the messages and their labels, without seeing the rules, and no person has reviewed the labels yet. The small model is a Claude Haiku model that judged all the messages in one sitting. In the router it judges one at a time, and with low thinking where one model has several roles, so its score there may differ.

## What it does not do yet

- Only the Gemini connector has carried answers of real models: on 29 December 2026, two models of a free account streamed an answer, called a tool and read its result, and followed a schema. The other five have reached the real providers only with a key that is not valid. With a key and a model set, `npm run live` also checks an answer, a tool call and a schema.
- Nobody has compared the answers of the unmeasured models, or of the levels of thinking, with the ones they replace. The rules above are a judgement, not a result.
- Except for the refused key, the simulated refusals follow each provider's documentation, not a recording.
- A subscription, such as a ChatGPT or Claude plan, gives no list of models to an outside app. The router needs an API key, or a wallet that shares the list.
- The memory of signed reasoning lives in the session. After a reload, or when a site trims or edits the older messages, the conversation is rebuilt without it, which DeepSeek may refuse when the conversation used tools.
- `temperature` and `topP` reach Gemini, DeepSeek and OpenRouter, and are left out for Claude, OpenAI and Grok. `stop` is left out for OpenAI and Grok.
- Where one model has several roles, judging each message adds a short request before the answer.
- Files, and images inside tool results, are refused with a clear error.
- Keys belong in a server or in a wallet, never in a web page.

## License

Apache 2.0. Written by Juan Camilo Martínez with Claude Opus 5.6.

import { anthropicSession } from '../connectors/anthropic.ts';
import { deepSeekSession, openRouterSession } from '../connectors/chatCompletions.ts';
import { geminiSession } from '../connectors/gemini.ts';
import { grokSession, openAiSession } from '../connectors/openai.ts';
import { anthropicFormat } from '../simulators/anthropic.ts';
import { deepSeekFormat, openRouterFormat } from '../simulators/chatCompletions.ts';
import { geminiFormat } from '../simulators/gemini.ts';
import { grokFormat, openAiFormat } from '../simulators/responses.ts';
import type { Subject } from './suite.ts';

export const SUBJECTS: Subject[] = [
  { name: 'Claude', format: anthropicFormat, open: anthropicSession },
  { name: 'OpenAI', format: openAiFormat, open: openAiSession },
  { name: 'Gemini', format: geminiFormat, open: geminiSession },
  { name: 'Grok', format: grokFormat, open: grokSession },
  { name: 'DeepSeek', format: deepSeekFormat, open: deepSeekSession },
  { name: 'OpenRouter', format: openRouterFormat, open: openRouterSession },
];

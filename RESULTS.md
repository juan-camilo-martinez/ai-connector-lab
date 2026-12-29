# Results

Against the simulated providers, on 2026-12-29.

| | Claude | OpenAI | Gemini | Grok | DeepSeek | OpenRouter |
|---|---|---|---|---|---|---|
| Streams an answer whole, whatever the network cuts | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Gives the text while the answer is still being written | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Reads two parallel tool calls and sends back their results | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Sends all the site asked for: instructions, messages, tools and limit | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Returns the reasoning its provider signed, untouched | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Continues a conversation another session started | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Asks for a JSON schema and returns the JSON | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Says the sign in expired, once, and keeps the credential to itself | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Says the account has no credit | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Says the account reached its limit | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Says the model is not offered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Says the provider is down | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Never gives a cut answer as a whole one | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Reports a failure inside a stream that opened with 200 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Stops, and lets the provider go, when the visitor stops | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Never runs a tool call that a limit cut in half | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Tells an answer its provider's policy blocked from a finished one | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

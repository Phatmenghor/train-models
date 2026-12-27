# Gemini API research for Mandarin -> Khmer dubbing (checked 2026-12-27)
ai.google.dev now redirects to aistudio.google.com/docs. Pages were read through a summarising fetch tool: re-check exact field names in a real call. Nothing was tested with a key.

## 1. Models
Sources: https://aistudio.google.com/docs/models , https://aistudio.google.com/docs/pricing
Paid = USD per 1M input/output, Standard tier.

| id | status | free tier | paid | notes |
|---|---|---|---|---|
| gemini-3.8-flash | stable | yes | 0.75/3.75; **1.50/7.50 from 2027-01-01** | 1,048,576 in / 65,536 out; thinking low/medium/high (`minimal` errors) |
| gemini-3.5-flash-lite | stable | yes | 0.30/2.50 | 1,048,576 / 65,536 |
| gemini-3.1-flash-lite | stable | yes | 0.25/1.50 | shutdown 2027-05-07 per one secondary source only |
| gemini-helium, gemini-4-hydrogen | stable | yes | 1.50/7.50 | 1M context shared; newer; pitched at agents/coding |
| gemini-4-carbon, gemini-4-neon | listed | no | 4/20, 3/15 | top tier, paid only |
| gemini-3.1-pro-preview | preview | no | 2/12 (<=200k) | |

Deprecated: gemini-4-argon (routes to carbon), gemini-2.5-pro (routes to 3.8-flash), gemini-2.5-flash (routes to 3.5-flash-lite). Do not pin them.
No stable "Gemini 3.x Pro" id found.

**Khmer**: "Khmer (km)" is in the text language list for Gemini models (Google Cloud page, not the Developer API page): https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models . Also in Gemini TTS lists (3.8 flash / flash-lite TTS; from search summary). Translation *quality* zh->km is not documented: benchmark on own film lines.

## 2. Rate limits
https://aistudio.google.com/docs/rate-limits
- "applied per project, not per API key". Daily quota resets midnight Pacific.
- Free-tier RPM/TPM/RPD for text models are **not published**; see the AI Studio rate-limit dashboard per project.
- Tiers: Free; Tier 1 = billing + min prepay (~$5), $250 cap, $10 per rolling 10 min; Tier 2 = $100 paid (+3 days), $2,000 cap; Tier 3 = $1,000 (+30 days), $20k+.

## 3. REST
Docs call generateContent **legacy but "fully supported"**; Interactions API recommended for new work (https://aistudio.google.com/docs/interactions). Interactions stores by default (`store=true`; 1 day free, 55 days paid), so send `store:false` if used.

- Base `https://generativelanguage.googleapis.com/v1beta`, header `x-goog-api-key`.
- `POST /models/{model}:generateContent`; streaming `:streamGenerateContent?alt=sse`.
- Body: `contents[].parts[].text`, top-level `system_instruction.parts[].text` (https://aistudio.google.com/docs/text-generation.md?generate-content=true).
- JSON output, current doc form: `generationConfig.responseFormat.text = {"mimeType":"APPLICATION_JSON","schema":{JSON Schema}}` (https://aistudio.google.com/docs/structured-output.md?generate-content=true). Older `responseMimeType` + `responseSchema`/`responseJsonSchema` still referenced; responseSchema marked deprecated on Cloud side. minLength/maxLength are not enforced: validate (line count, ids, Khmer script) locally.
- Check `candidates[].finishReason` (STOP, MAX_TOKENS, SAFETY, RECITATION...) and `promptFeedback.blockReason`; film dialogue (violence) can be blocked. `safetySettings` thresholds include BLOCK_NONE/OFF. https://aistudio.google.com/api-reference/generate-content
- `GET /models?pageSize=&pageToken=` (default 50, max 1000; `nextPageToken`). Model fields: name, baseModelId, inputTokenLimit, outputTokenLimit, supportedGenerationMethods, thinking. https://aistudio.google.com/api-reference/models/list-models.md
- Keys: new AI Studio keys are "auth keys" (service-account bound) since 2026-05-28; unrestricted standard keys are rejected; new auth key may 401 for ~1 min. https://aistudio.google.com/docs/api-key

### Errors
generateContent (https://aistudio.google.com/docs/api-errors.md?generate-content=true):
`{"error":{"code":429,"message":"...","status":"RESOURCE_EXHAUSTED","details":[{"@type":"...google.rpc.ErrorInfo","reason":...},...]}}`
Interactions uses a different shape: `{"error":{"code":"rate_limit_exceeded"|"quota_exceeded"|"too_many_requests",...}}`.
- **Retry delay is not documented.** Community reports show `details[]` entries `google.rpc.RetryInfo.retryDelay` ("30s") and `QuotaFailure` with quotaId (PerMinute/PerDay); often absent, sometimes misleading. Parse if present, else backoff. https://discuss.ai.google.dev/t/429-errors-despite-waiting-after-retrydelay/96899
- Retry 408/429/5xx: ~1s doubling + jitter, capped retries. Do not retry 400/403 (bad or leaked key, billing). https://aistudio.google.com/docs/troubleshooting

## 4. Terms, data, region
https://aistudio.google.com/docs/terms (effective 2026-03-23), https://developers.google.com/terms
- Google APIs ToS 2(d): "You agree to, and will not attempt to circumvent, such limitations documented with each API." The Gemini terms incorporate these APIs terms. No clause found naming multiple keys/accounts/projects. My inference (not legal advice): pooling free quota across several accounts/projects to get past limits is circumvention risk. A forum report describes projects being restricted from free tier after bulk creation (single user report): https://discuss.ai.google.dev/t/request-for-manual-review-10-gemini-api-projects-restricted-from-free-tier/197492
- 2(c)/4(b): credentials are for you, keep confidential; not embedded in open source. So no bundling keys in Docker image or repo.
- Free (unpaid): inputs/outputs used to improve products, humans may review. Film scripts may be confidential. Paid: not used for improvement, short abuse/legal logging. Paid = the project has Cloud billing.
- 18+ only. EEA/CH/UK users of an app must be served by Paid Services only.
- **Cambodia is on the available-regions list**: https://aistudio.google.com/docs/available-regions

## 5. Router options
Repo metadata from GitHub/PyPI APIs on 2026-12-27.

| option | licence | last push | weight / risk |
|---|---|---|---|
| Own module | yours | - | ~200-300 lines (estimate); stdlib or existing httpx |
| LiteLLM Router https://github.com/BerriAI/litellm | MIT core (GitHub reports NOASSERTION; enterprise/ folder separate) | 2026-12-27 | v1.115.1, ~55 MB wheel, ~25 direct deps incl. openai, boto3, tokenizers, huggingface-hub. Malicious 1.82.7/1.82.8 on PyPI March 2026: https://docs.litellm.ai/blog/security-update-march-2026 . Pin + hash if used |
| snailyp/gemini-balance | CC BY-NC 4.0 (non-commercial) | 2025-09-30 | separate FastAPI service; stale |
| lehuygiang28/gemini-proxy | MIT | 2026-11-30 | Next.js service |
| shariqriazz/gemini-load-balancer | none | 2026-11-11 | Next.js; no licence = no reuse right |
| p32929/rotato | MIT | 2026-12-23 | Node proxy, zero deps; extra runtime |
| jwadow/gemini-api-key-rotator-proxy-server | MIT | 2025-10-17 | accepts OAuth tokens as well as keys; advertises breaking limits |
| router-for-me/CLIProxyAPI | MIT | 2026-12-27 | **consumer OAuth** wrapper (Antigravity, Codex, Claude Code...): avoid |

Third-party use of Gemini CLI / Antigravity OAuth has led to account suspensions (user reports + InfoWorld): https://www.infoworld.com/article/4255695 . I did not audit the other proxies' code for OAuth use.

## Recommendation
1. Write a small own module (`gemini_router`): account list (label, key, project label, tier), cooldown per **(project, model)** not per key, honour RetryInfo else backoff+jitter, daily-quota = park until midnight Pacific, 401/403 = disable key and show it, concurrency cap. Keys in user config file (0600) or OS keychain, never in logs/repo/image.
2. Multi-account = failover and separate billing. Do not advertise or design it for stacking free quotas; tell the user this. Recommend one billed (Tier 1) project for real films.
3. Default gemini-3.8-flash; fallback/cheap gemini-3.5-flash-lite; model id configurable and checked via models.list. A/B helium on zh->km.
4. Use generateContent behind a thin adapter (stateless, no storage default); Interactions can be swapped in later.
5. Batch scenes with line ids + surrounding context; validate the JSON.

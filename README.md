# EdgeOpen.AI

A zero-build static engineering dashboard curated by Sachin Amingad. Both HTML pages are self-contained (no external CSS, fonts, dependencies, or API keys). The homepage reads daily-news.json and falls back to the sourced December 2026 snapshot if opened offline or if the feed fails validation.

## Preview locally

Open index.html and quantized-llm-guide.html directly, or serve the directory so the dynamic JSON is loaded:

```sh
python3 -m http.server 8000
```

Go to http://localhost:8000. No build or installation is required.

## Deploy with GitHub Pages

1. Create a new GitHub repository, e.g. edgeopen-ai, with a default branch named main. Free GitHub Pages hosting generally requires a public repository on GitHub Free. Inspect the files before publishing: the name and LinkedIn link will be public.
2. Upload the two HTML files, daily-news.json, and .github/workflows/daily-update.yml, preserving that exact nested directory. GitHub's web UI can create the nested path directly. Keep this README too if useful.
3. In repository Settings → Pages → Build and deployment → Source, select GitHub Actions. If needed, allow GitHub Actions under Settings → Actions → General; the daily refresh briefly uses repository contents:write to commit JSON. Branch protection rules must permit that bot's commit or be adapted.
4. In Actions, find “EdgeOpen.AI daily news and Pages” and run it manually. Verify the refresh/deployment jobs succeed. The default GitHub Pages URL is shown in Settings → Pages. The website name is not a registered custom domain.
5. The scheduled workflow runs at 01:00 UTC / 06:30 IST daily. GitHub may delay schedules and disables scheduled workflows in an inactive public repository after 60 days. Re-enable them from Actions if needed.

Deploy docs: https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages

## News updates and optional summaries

The job fetches a bounded set of RSS feeds (NVIDIA, Hugging Face, and arXiv categories), filters relevant items, removes duplicate URLs, and preserves the prior snapshot if all sources fail or no fresh content matches. A website may change its feed path or block requests; inspect the workflow logs and update FEEDS if that happens. This is an automated reading list, not a human-verified news wire. The December 2026 platform-watch dates mean review dates, not new product release dates.

No key is necessary: free mode keeps source headlines, source/date/tags/links and a brief factual source attribution. For optional LLM summaries, add an Actions repository secret OPENAI_API_KEY; optionally add a repository variable OPENAI_MODEL to choose an accessible model. The key stays on the Actions runner, never in any published file. This is an optional separately billed API and capped at five new summaries each daily run. Leave the key unset to avoid API charges. Review automated summaries before relying on them.

The workflow commits a changed JSON file to main and explicitly deploys the Pages artifact in the same run because a GITHUB_TOKEN push does not trigger a new workflow. It deploys only public website assets, not the README or workflow.

## Engineering methodology

GB = decimal 10^9 bytes. The Gemma table compares idealized full-model payload using 5.1B total including embeddings, not 2.3B effective parameters; the LiteRT reference revision is 2.58 GB on disk and newer revisions may differ. No benchmark results are claimed from analytical estimates. The studio uses user-adjustable attention layers, KV heads, head dimension, cache dtype, context and batch. The +10% weights + 0.5 GB workspace allowance is illustrative. Real peak memory and supported quantization formats vary by runtime/backend.

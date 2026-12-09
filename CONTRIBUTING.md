# Contributing

## Branches

- `main` is always demo-ready. Don't push to it directly.
- Create a branch per task: `feature/<short-name>`, `fix/<short-name>` or `docs/<short-name>`.

```bash
git checkout main && git pull
git checkout -b feature/login-page
# ...work...
git push -u origin feature/login-page
```

Then open a pull request into `main`.

## Commits

Small, focused commits with clear messages, e.g. `Add login API endpoint`.

## Pull requests

- Fill in the PR template.
- One teammate reviews before merging.
- Pull `main` often to avoid big merge conflicts near the deadline.

## Secrets

Never commit API keys or passwords. Put them in a local `.env` file (already git-ignored) and add the variable *names* to `.env.example`.

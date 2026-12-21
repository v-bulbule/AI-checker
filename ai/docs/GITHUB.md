# Push to GitHub and release

1. Create an empty **private** repo on github.com (no README/gitignore).
2. Locally: `git init -b main && git add . && git status` - confirm no `.env`, `data/` contents or login files are listed. `git commit -m "Initial commit"`.
3. `git remote add origin git@github.com:<org>/proctth-ai-service.git && git push -u origin main`.
4. Settings -> Branches: protect `main` (require pull request and the `CI` checks).
5. Work in branches and pull requests; CI (`.github/workflows/ci.yml`) runs lint, tests, schema-drift check and a Docker build.
6. After an API change run `python scripts/export_openapi.py docs/openapi.json` and commit it (CI fails otherwise).
7. Release: update `CHANGELOG.md` and the version in `pyproject.toml` and `ai_api/settings.py`, then `git tag v1.0.0 && git push origin v1.0.0`. The `Publish image` workflow pushes `ghcr.io/<org>/proctth-ai-service:1.0.0` and `latest`.
8. Servers pull with `docker login ghcr.io` (token with `read:packages`).
9. Secrets belong in the server `.env` or GitHub Actions secrets, never in the repo. If any real login/key was ever committed, rotate it.

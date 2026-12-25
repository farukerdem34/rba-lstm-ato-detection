## Summary
<!-- Briefly explain what changed and why. -->

## Linked Issue
Closes #

## Type of Change
- [ ] Bug fix
- [ ] Feature / Work package
- [ ] Performance / Refactor / Tech debt
- [ ] Security / Enterprise hygiene
- [ ] Documentation / Examples
- [ ] Tests / CI / Tooling

## Verification
<!-- Paste the key test/verification output (e.g., `uv run pytest -q`, live ELK checks, CLI smoke checks). -->

```text
uv run pytest -q
```

## Guardrail Checklist
- [ ] All tests pass (`uv run pytest -q`)
- [ ] Core/SIEM import hygiene is clean (no leaked `polars`, `streamlit`, `kagglehub`, or `matplotlib` imports)
- [ ] `torch.load(..., weights_only=True)` preserved
- [ ] ML zero-leakage and chronological split rules preserved (if applicable)
- [ ] Strict ECS 8.11 mapping compliance preserved (if applicable)
- [ ] `README.md` kept concise; detailed guides live under `docs/`
- [ ] Changes are organized into small, focused atomic commits

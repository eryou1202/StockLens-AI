# Token-Saving Collaboration Protocol

1. Store project background and contracts in repository documents, not repeated
   prompts.
2. New tasks describe only the current task, allowed changes, frozen contracts,
   acceptance, and prohibited actions.
3. Codex reads `AGENTS.md` and the indexed research documents before work.
4. Completion reports describe only changed files, verification, blockers, and the
   next command.
5. Save long logs and large tables as files. Share paths and short summaries.
6. Give uploaded files and ZIP archives unique, descriptive names.
7. Batch outcome and stability work at five-trading-day or month-end boundaries.
8. Do not start new development from one daily observation.
9. Do not retry a rejected experiment without new independent evidence and a new
   version.
10. Do not implement separate readers, hashes, manifests, date normalization, or
    symbol normalization for each module. Reuse public contracts.
11. CLI parameters come from the current parser, never memory.
12. Update operations documentation and parser-contract tests whenever a CLI or
    artifact contract changes.

## Compact Codex Task Template

```text
读取：
AGENTS.md
docs/research_contract.md
docs/current_research_state.md

实施任务：<TASK>

本次唯一允许改变：<CHANGE>
必须保持不变：<FROZEN CONTRACT>
验收：<ACCEPTANCE>
禁止联网、Git和正式业务写入。
```

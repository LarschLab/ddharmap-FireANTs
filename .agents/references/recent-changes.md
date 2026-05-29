# Recent Changes Index

Purpose: route agents to the correct workflow-specific change log.

Use this file after meaningful completed work that affects behavior, public workflow semantics, outputs, validation expectations, ownership boundaries, or future debugging.

## Logs

- Core registration: `.agents/references/recent-changes-core-registration.md`
- Fused ops: `.agents/references/recent-changes-fused-ops.md`
- Entrypoints: `.agents/references/recent-changes-entrypoints.md`

Do not log purely mechanical formatting, typo-only edits, or regenerated artifacts unless they change future agent behavior.

## Compact Query Route

Before opening a workflow-specific append-only log, query it with:

```bash
python3 /Users/ddharmap/gitRepo/agenticWorkflow/scripts/query_recent_changes.py --repo <repo-name> --query <term> --limit 5
```

Open the full log only when the compact result points to an entry that needs detailed reading.

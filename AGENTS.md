# Repository instructions

For codebase exploration in this repository, follow this priority order:

1. **Hosted Graphify (preferred):** Use the existing Graphify connection when available. Select the `aegis-workspace` workspace and query only `Alixoxox/Aegis-Autonomous-Network-Defense`. Reuse the connection and perform routine read-only queries without requesting repeated authorization.
2. **Local Graphify (fallback):** If hosted Graphify is unavailable, inaccessible, or requires authorization, use the locally installed Graphify instance and its existing repository graph, if available. Do not reinstall, reconfigure, or regenerate the graph unless necessary.
3. **Local files (final fallback):** If neither hosted nor local Graphify is available, explore the repository directly using local file-search and reading tools.

Graphify indexes repository snapshots, so always account for newer or uncommitted local changes when retrieving code context. Prefer targeted Graphify queries over broad file reads to minimize token consumption.

Switch between fallback methods automatically without asking for confirmation. Do not let Graphify connectivity issues block routine codebase exploration. Report any relevant limitations briefly and continue with the next available method.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

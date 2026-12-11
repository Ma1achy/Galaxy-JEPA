# Execution environments

The implemented adapter is the manual repository entry point. It requires only source access to recover state and shell access to run the controller. The controller prints eligible tasks and accepts explicit ownership actions. The invoking harness supplies reviewed permissions and actual capabilities. No provider tokens or model selections are stored here.

| Environment | Repository entry | Integration evidence |
| --- | --- | --- |
| Codex | `AGENTS.md` and linked canonical skills | Native parallel delegation and fresh-context review verified. Canonical definitions are passed as repository references. [Codex subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents) |
| Antigravity CLI | `AGENTS.md` or `GEMINI.md` | Verified documentation and recovered previous session. Native automatic role import is pending a live test. [Antigravity rules](https://antigravity.google/docs/rules/) |
| Gemini CLI | `GEMINI.md` points to the entry | Manual link documented. Live native skill discovery has not been tested. [Gemini CLI context](https://geminicli.com/docs/cli/gemini-md/) |
| Claude Code | `CLAUDE.md` points to the entry | Manual link documented. Live native skill discovery has not been tested. [Claude Code](https://code.claude.com/docs/en/how-claude-code-works) |
| Local or API model | Provide `AGENTS.md` and the selected role and skill files as inputs | Manual operation can be exercised without provider-specific configuration. |

Keep canonical skills in `.agent/skills`. Native discovery integrations may link or generate thin references after validating the exact installed harness. Use a fresh context for blind tasks and pass only the permitted evidence. Record unavailable image, network, GPU or isolation capabilities. Share the checkpoint via Git and preserve credentials outside this interface.

The current Codex research session exposes native spawn, message, status and completion tools. It ran multiple separate specialist contexts while the primary agent executed the renderer. The working tree and primary checkout have no project-scoped `.codex/agents/` or `.codex/config.toml`. The installed CLI reports version 0.176.0, and its user settings specify five concurrent subagent threads. The live spawn test used the active research harness. Codex supports optional standalone TOML definitions under `.codex/agents/` and a concurrency setting in project configuration. The current workflow can invoke the canonical roles directly, so it requires no duplicate role files or configuration. Share only permitted evidence with fresh contexts. A fresh context shares the workspace and carries the parent permission boundary. [Custom agent and permission settings](https://learn.chatgpt.com/docs/agent-configuration/subagents#custom-agents)

# Execution environments

The implemented adapter is the manual repository entry point. It requires only source access to recover state and shell access to run the controller. The controller prints eligible tasks and accepts explicit ownership actions. The invoking harness supplies reviewed permissions and actual capabilities. No provider tokens or model selections are stored here.

| Environment | Repository entry | Integration evidence |
| --- | --- | --- |
| Codex | `AGENTS.md` and linked canonical skills | Manual repository invocation is used in the takeover. [Codex guidance](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra) |
| Antigravity CLI | `AGENTS.md` or `GEMINI.md` | Verified documentation and recovered previous session. Native automatic role import is pending a live test. [Antigravity rules](https://antigravity.google/docs/rules/) |
| Gemini CLI | `GEMINI.md` points to the entry | Manual link documented. Live native skill discovery has not been tested. [Gemini CLI context](https://geminicli.com/docs/cli/gemini-md/) |
| Claude Code | `CLAUDE.md` points to the entry | Manual link documented. Live native skill discovery has not been tested. [Claude Code](https://code.claude.com/docs/en/how-claude-code-works) |
| Local or API model | Provide `AGENTS.md` and the selected role and skill files as inputs | Manual operation can be exercised without provider-specific configuration. |

Keep canonical skills in `.agent/skills`. Native discovery integrations may link or generate thin references after validating the exact installed harness. Use a fresh context for blind tasks and pass only the permitted evidence. Record unavailable image, network, GPU or isolation capabilities. Share the checkpoint via Git and preserve credentials outside this interface.

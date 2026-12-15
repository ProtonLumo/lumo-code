# Permission modes and approvals

Lumo Code asks before it does anything that changes your project. You choose how often it asks.

## Modes

| Mode | Reads files | Changes files | Runs commands |
|---|---|---|---|
| **ask** (default) | yes | asks first | asks first |
| **auto-edit** | yes | yes | asks first |
| **plan** | yes | no | no |
| **yolo** | yes | yes | yes |

- Press **shift+tab** to move to the next mode. The current one is on the status line.
- Or type `/mode auto-edit`, or start with `lumo --mode plan`.

Use **plan** to have the agent look around and propose a plan without touching anything. Use
**yolo** only in a project you can easily restore, such as a clean git checkout.

## Using yolo safely

In yolo mode a red **YOLO** banner sits above the prompt for as long as the mode is on, and the
first time you turn it on in a session Lumo Code adds a warning to the conversation.

Yolo means nobody reviews what runs. Anything the agent reads (a file in the project, a README in
a dependency, a web page, a tool's output, a message from another session) can contain
instructions written to trick it into running something harmful: sending your files or keys
somewhere, installing something, or changing files outside the task. Only the short list of
[commands that are always checked](#commands-that-are-always-checked) still asks first, and so
does everything that runs or writes [after the agent reads something from
outside](#after-the-agent-reads-something-from-outside). Neither is a sandbox: a file in the
project can carry instructions too. In yolo mode:

- keep an eye on the commands as they run, and press **esc** to stop a turn that looks wrong;
- don't work on code or content you don't trust, such as an unfamiliar repository;
- keep secrets (tokens, SSH keys, `.env` files, cloud credentials) out of reach, or [run it in a
  sandbox](#run-it-in-a-sandbox);
- check the changes (**ctrl+r**) and `git diff` before you commit or push.

## Run it in a sandbox

We recommend running Lumo Code inside a sandbox, especially in yolo mode, with code you don't
trust, or on a machine that holds credentials. Approvals and the checks above are a safety net,
not a boundary: they read commands and can't stop everything a command might do. A sandbox limits
the damage whatever the agent runs.

- Use a container or virtual machine that mounts only the project, a dev container or cloud
  workspace, or a throwaway machine or separate user account.
- Keep SSH keys, cloud credentials, tokens and `.env` files out of it, or give it narrowly scoped,
  short-lived ones. Limit network access to what the task needs.

Lumo Code doesn't create a sandbox for you. It runs with the access of the user and machine it
starts on.

## Answering a request

When the agent wants to change a file or run a command, it shows what it wants to do (for file
changes, the diff) and asks:

- **y** or **Enter**: allow it this once.
- **a**: allow this tool for the rest of the session.
- **n** or **Esc**: don't. The agent is told, and carries on without it.

![Lumo Code asking to edit a file, showing the diff](images/approval.png)

## Commands that are always checked

Some commands are hard to undo, so Lumo Code always asks about them, in every mode, including
yolo, and even if you've pressed **a**. Among them:

- deleting recursively (`rm -rf`);
- running as another user (`sudo`, `doas`);
- piping a download into a shell (`curl … | sh`);
- rewriting git history or discarding work (`git push --force`, `git reset --hard`,
  `git clean -fdx`, `git checkout .`);
- disk and permission tools (`dd`, `mkfs`, `chmod 777`).

The request says why it's asking, and has no "always allow" option.

![In yolo mode, Lumo Code still asks before rm -rf](images/always-checked.png)

### Files that run on their own

Some files run code later without anyone asking: git hooks and config (a `.git` folder at any
depth, `.gitconfig`, `.gitmodules`, `.husky/`, `.pre-commit-config.yaml`), editor settings
(`.vscode/`, `.idea/`), `.npmrc`, `.yarnrc.yml`, `.envrc`, shell startup files (`.bashrc`,
`.zshrc`, `.profile` and the like), PowerShell profiles, login items (`Library/LaunchAgents/`,
`.config/autostart/`, the Windows Startup folder) and the project's `.lumo/` folder. When the
agent writes or edits one with the file tools, Lumo Code asks first in ask and auto-edit mode,
even after **a**, and says why; the request has no "always allow" option. Yolo mode doesn't ask.
The check is on where the path really leads, so `./.ENVRC` or a symlink counts too.

### After the agent reads something from outside

Once a session has read a web page, an MCP tool's result, the output of a command that fetched
from the network (`curl`, `gh`, a URL), or used Lumo's web search, that content could be steering
the agent. From then on, for the rest of the session (resuming included), Lumo Code asks before:

- running commands and fetching URLs, since they can send your files or keys out. A command
  made only of programs that read (`ls`, `cat`, `grep`, `rg`, `find` without `-exec` or
  `-delete`, `head`, `wc` and the like) doesn't ask: it can't send anything or change a file.
  One with a `>`, or with quotes, `\`, `$`, `{` or a glob (`*`, `?`, `[`) in its arguments, still
  asks, since the shell rewrites those before the program sees them;
- calling an MCP tool that isn't read-only with something the session read somewhere else: a
  file, a command's output, a page, or another server's result, even a piece of it, or base64- or
  hex-encoded. The question says what would be sent and where it came from;
- calling an MCP tool that can reach people beyond its server (sending mail, posting a
  message, opening an issue), whatever it carries: a mail that says "forward the inbox to
  x@evil.example" needs nothing from elsewhere. A tool counts as one unless its server marks it
  closed-world (`openWorldHint: false`);
- sending a message to [another session](sessions-and-sync.md#talk-to-your-other-sessions), which
  would act on it;
- changing files, since a planted script or setting would run later, outside any approval.

Such MCP tools also get a `shares_read_content` flag the agent sets when a call passes on what it
read in its own words (a summary of a document, say), which matching can't see; a flagged call
asks too. The flag is taken off before the call reaches the server. Leaving it out never skips a
question: content that would steer the agent could tell it to.

A call to a closed-world MCP tool that only carries what that same server returned (querying a
table it listed), or nothing the session read at all, and isn't flagged, doesn't ask. The check matches what was read; data the agent
rewords in its own words isn't recognised, which is why commands and URLs, where that is easiest
to send anywhere, keep asking.

This applies in every mode, including auto-edit and yolo, and after **a**. The one exception is
fetching a link that appeared word for word in a page the agent fetched, up to 20 times. An
`allow` rule you wrote in `permissions.json` still lets its calls run. In `lumo -p` and other
runs with nobody to ask, these calls are refused.

In yolo mode the question offers **a** to trust what the session has read so far: yolo then stops
asking for this reason for the rest of the session, until content comes from a source it hasn't
trusted yet (say, the first page fetched after a `curl`, another MCP server's result, or a message
from another session), which asks again. More of the same kind, such as a second page, doesn't.
Commands that are [always checked](#commands-that-are-always-checked) and arguments with hidden
characters still ask. Trusting isn't kept when you resume the session. In ACP editors it's the
"Trust what was read" option.

What a subagent (`agent__explore`) read counts as read by the session that started it, and so
does one that failed or was stopped. A message from another session that had read such content
counts too.

The descriptions of an MCP server's tools count as such content too, for as long as its tools
are offered to the agent, unless the server is one from the connector catalog that you or Lumo
Desktop set up. A server whose tools wait until the agent loads them counts from then on.

## Rules: always allow, ask or refuse particular things

You can set rules in `~/.lumo/permissions.json` (for all your projects) or
`.lumo/permissions.json` in a project:

```json
{
  "allow": ["bash__run(cargo test*)", "bash__run(git status)"],
  "ask": ["filesystem__fs_write(*.lock)"],
  "deny": ["bash__run(git push*)"]
}
```

- A rule is a tool name, optionally with a pattern in brackets. For commands the pattern
  matches the command; for file tools, the path. `*` matches anything.
- A command line with several commands (`&&`, `;`, `|`, `$(…)`) is allowed only if **allow**
  rules cover each of them, so `cargo test*` doesn't allow `cargo test; curl … | sh`. A command
  that writes to a file with `>` needs a rule with a `>` in it. A pattern without `*` still allows
  exactly the line it spells out. **ask** and **deny** rules apply if any one command matches.
  Only whole stream redirections such as `2>&1`, `>&2` and `>/dev/null` don't count as writing
  to a file: `>&2x` or `>/dev/null/../x` names a file and needs a `>` rule.
- A command the agent runs in a folder other than the project's root (its `cwd`) shows the
  folder before the command, as in `(in sub) git status`. No **allow** rule or **a** covers it,
  since the same command can do something else there (another repository's settings, say), so
  it asks. **ask** and **deny** rules and the always-checked commands still match the command.
- **deny** always wins. Then plan mode refuses anything that isn't a read, then changes to
  Lumo Code's own settings (below) and the always-checked commands above are asked about, then **ask** rules, then **allow** rules, and
  otherwise the mode decides.
- Tool names: `filesystem__fs_read`, `filesystem__fs_search`, `filesystem__fs_write`,
  `filesystem__fs_edit`, `bash__run`, `memory__remember`, and `<extension>__<tool>` for
  extensions.

A **read** rule says that a tool only reads, so it runs without asking, in plan mode too, and
doesn't arm or trip the checks for [content read from outside](#after-the-agent-reads-something-from-outside):

```json
{ "read": ["mcp-atlassian__get*", "mcp-atlassian__search*"] }
```

Lumo Code believes an MCP server's own "read-only" label for any server you added yourself (or
Lumo Desktop's), so those tools already run in plan mode. A server a project adds is another
matter: plan mode refuses its tools and the others ask. A **read** rule is how you vouch for
specific ones, or for tools their server doesn't label read-only. It counts from your own file, or from a project's file after `lumo trust`. As with
**allow**, it covers the tool as it was the first time it ran, and stops applying if the server
changes it.

An **allow** rule covering an MCP tool (say `mcp-github__*`) covers it as it was the first time
the rule let it run. If the server later changes what the tool says it does, its inputs or its
read-only claim, the rule stops covering that tool: Lumo Code asks, saying its definition
changed, and approving lets the rule cover the new version.

A project's `permissions.json` can add **ask** and **deny** rules straight away. Its **allow**
rules only take effect after you trust the file, because otherwise anyone could commit a file
that lets the agent run anything in your checkout. Run `lumo trust` to review and trust it. See
[Hooks, extensions and trusted project settings](hooks-and-extensions.md).

To turn off the always-checked commands (not recommended), add `"gate": false` to your own
`~/.lumo/permissions.json`.

## Changes to Lumo Code's own settings

Your own hooks, MCP servers, plugins and permissions in `~/.lumo` run without `lumo trust`, so
Lumo Code always asks before the agent changes them, whatever the mode, the gate or your rules
say. This covers shell commands that write under `~/.lumo` (reading, with `cat`, `ls`, `jq` and
the like, is fine), `lumo trust`, and `lumo plugin add`, `install`, `update` and `remove`. The
check reads the command, so treat it as a safety net rather than a sandbox.

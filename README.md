# Quickhands marketplace

Hands-free Mac control for Claude Code: run `/quickhands`, say “Claude, …”, and it drives your Mac.

```
/plugin marketplace add tobycodes/quickhands
/plugin install quickhands@quickhands
```

Then restart Claude Code and run `/quickhands`. You need macOS and [uv](https://docs.astral.sh/uv/) (`brew install uv`).

The plugin's full documentation is in [quickhands/README.md](quickhands/README.md).

## Layout

```
.claude-plugin/marketplace.json   this marketplace (one plugin)
quickhands/                       the plugin
tests/                            pytest suite (command in quickhands/README.md › Developing)
```

To try a local checkout without installing: `claude --plugin-dir ./quickhands`.

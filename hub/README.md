# Run a hub

A hub holds one shared model. People sign in with GitHub, so one account is one teacher. It gets chord numbers and one-sentence rules, never recordings.

1. **GitHub app.** At github.com/settings/developers choose OAuth Apps, then New OAuth app. Turn on **Enable Device Flow**. Copy the Client ID. No secret is needed.
2. **Settings.**

| Setting | Meaning |
|---|---|
| `SHEMA_HUB_CLIENT_ID` | The Client ID |
| `SHEMA_HUB_OWNER` | The owner's numeric GitHub id: the `id` at `https://api.github.com/users/<name>` |
| `SHEMA_HUB_PEOPLE` | Numeric ids or user names with commas, or `everyone` |
| `SHEMA_SHARED_DIR` | A folder that survives restarts |
| `SHEMA_HUB_BLOCKED` | Optional. Person ids whose lessons are left out |
| `SHEMA_HUB_FREEZE` | Optional. `1` puts everyone back on the starting model |

3. **Host.** `hub/Dockerfile` runs anywhere with HTTPS and a disk. `render.yaml` sets it up on Render. Run one copy only, because lessons are held in memory over files.
4. **Try it.** `/health` answers `{"ok": true}`. Then set `SHEMA_HUB_URL=https://your-hub` where the plugin runs, and open the trainer. Without it the plugin uses its own hub.

Start with invited people. Before you write `everyone`, publish who runs the hub, what it keeps and how to have it removed.

## What it keeps

In `hub/` inside the folder: lessons and rules under a keyed hash of the GitHub id, hashes of sign-in tokens, the model, and the key itself. No name, email or address. Back up the whole folder: without `key`, nobody is matched to their lessons again. "Take back everything" deletes a person's lessons, and the model is fitted again without them. Copies in your backups are yours to delete.

## Looking after it

`python -m shema.shared.hub --people` lists how much each person taught and how often the model agrees with them. Someone teaching nonsense stands out. Put their id in `SHEMA_HUB_BLOCKED` and restart.

# Shema

A Claude plugin that listens to music like a musician, drafts a musician's paperwork, and learns both from the people who use it.

- **Ear.** Key, tempo, form, chords, notes, drums, tuning and chart following from a recording.
- **Manager.** Drafts for booking, applications, promotion, scoring notes, scheduling and money. It drafts; you send.
- **It learns while you work.** Tell it a chord is wrong, or what you would change in a draft, and it learns that. There is nothing to start.

## Install

You need [uv](https://docs.astral.sh/uv/). ffmpeg is needed only for links and some file types.

```
/plugin marketplace add shlomovyoav-dotcom/shema
/plugin install shema@shema
```

Shema listens to audio files on your computer. Links (YouTube and the like) are off until you set `SHEMA_ALLOW_DOWNLOAD=1` where Claude runs.

**Deeper hearing (optional, a few GB).** Stem separation, polyphonic notes, lyrics and neural genre/mood tags need extra packages. Run `install-deep.sh` from the plugin's folder, `~/.claude/plugins/cache/shema/shema/<version>/`, and again after the plugin updates. Without it Shema says which tools are missing and the rest works.

The first time, Shema shows its [terms](shema/shared/terms.en.md) ([Hebrew](shema/shared/terms.he.md)) and asks if you agree. It is free, and in return it learns from your corrections. Then just ask it for something.

## What is shared when you teach

| Sent, once you agreed to the terms and signed in | Never sent |
|---|---|
| For each chord you confirmed or corrected: 24 numbers from 0 to 99 and the chord's name, in shuffled order | The recording, its title, the chart, the order of the chords |
| A manager rule, one sentence, if it is useful to everyone | The job, the draft, your notes, rules about you |

Until you sign in, nothing you teach leaves your computer. The sign-in button is on the page Shema opens when you ask to fix chords by hand. "Take back everything I taught" removes your lessons and the model is fitted again without them.

## How the shared model learns

It starts from weights fitted on synthetic chords. Every lesson is added, and one person counts for at most 80 chords. The result is used only when at least five people have taught it and it does better than the starting model on people it was not fitted on. Shared manager rules are read and approved by the owner first.

**The shared model is open to invited people only for now.** Without an invitation, Shema learns from you on your own computer.

**Accuracy on real recordings has not been measured yet.** Treat its chords as a first guess.

## Run a hub

People sign in with GitHub and teach one model together. See [hub/README.md](hub/README.md).

# Shema

A Claude plugin that listens to music like a musician, drafts a musician's paperwork, and learns both from the people who use it.

- **Ear.** Key, tempo, form, chords, notes, drums, tuning and chart following from a recording.
- **Manager.** Drafts for booking, applications, promotion, scoring notes, scheduling and money. It drafts; you send.
- **One shared model.** Each day you can teach it: open your own recording, type your chart, move the dots where it heard wrong. Give the manager a job and tell it what you would change.

## Install

You need [uv](https://docs.astral.sh/uv/). ffmpeg is needed only for links and some file types.

```
/plugin marketplace add shlomovyoav-dotcom/shema
/plugin install shema@shema
```

Then say "daily lesson".

## What is shared when you teach

| Sent, after you tick the box | Never sent |
|---|---|
| For each chord you checked: 24 numbers from 0 to 99 and the chord's name, in shuffled order | The recording, its title, the chart, the order of the chords |
| A manager rule, one sentence, if you mark it for everyone | The job, the draft, your notes, rules marked only for you |

Without `SHEMA_HUB_URL` nothing leaves your computer. "Take back everything I taught" removes your lessons and the model is fitted again without them.

## How the shared model learns

It starts from weights fitted on synthetic chords. Every lesson is added, and one person counts for at most 80 chords. The result is used only when at least five people have taught it and it does better than the starting model on people it was not fitted on. Shared manager rules are read and approved by the owner first.

**There is no public shared model running yet.** Until one is, each installation learns from its own lessons only, on its own computer.

**Accuracy on real recordings has not been measured yet.** Treat its chords as a first guess.

## Run a hub

`SHEMA_HUB_OWNER=<your person id> python -m shema.shared.web --hub` serves the shared model. Put it behind HTTPS with a rate limit and sign-in: a token alone does not stop one person from pretending to be many.

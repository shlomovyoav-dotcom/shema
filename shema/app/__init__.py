"""shema.app — the listening studio.

A local-first web app over the Shema engine: drop audio (or paste a URL),
watch it listen stage by stage, and get the interactive shema.listen/1 report
with the audio itself attached — served over HTTP, so the chart plays, seeks
and follows the actual recording. Everything analyzed lands in a persistent
library that the studio remembers between sessions.

Run:  python -m shema.app   (then open http://127.0.0.1:8340)
"""

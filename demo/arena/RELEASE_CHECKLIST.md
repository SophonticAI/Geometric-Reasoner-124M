# Arena release checklist

- [x] Retain the original MIT license for the viewer source.
- [x] Record the Sophontic logo and the synthesized public-release sound effects in `THIRD_PARTY_NOTICES.md`.
- [ ] Run `python3 demo/evaluation/verify.py` from the repository root.
- [ ] Export fresh packets to `demo/exported-packets`.
- [ ] Run the Arena's headless packet validator.
- [ ] Test representative local, API, and cross-group comparisons offline.
- [ ] Build with Godot 4.7.2 stable (`ed1daf0bf`).
- [ ] Test the compiled application on its target operating system.
- [ ] Record `git rev-parse HEAD` in the GitHub Release notes.
- [ ] Upload compiled applications as Release assets, not source-tree files.

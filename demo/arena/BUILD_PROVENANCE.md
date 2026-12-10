# Build provenance

## Source environment

- Arena version: 2.1.0
- Godot: 4.7.2 stable, official build `ed1daf0bf`
- Packet integration: four local conditions and ten API models
- Playback mode: offline recorded-result playback

## Release commit

The definitive source commit does not exist until this folder has been committed to the destination GitHub repository. Immediately before producing a release build, run:

```sh
git rev-parse HEAD
```

Record the returned commit ID here or in the corresponding GitHub Release notes. A compiled application must not be described as reproducible without that commit ID.

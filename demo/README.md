# Perturbation Paradigm demo and reproduction

This directory brings the visual demo, its recorded comparisons, and the model packages together with the research series. The [shared MiniBench dataset](data/curriculum/test-curriculum.jsonl) is the dataset reported in [Paper 10, Appendix B](../manuscripts/10.%20CONTEXT_EXPANSION_AND_CEILING.md). Its SHA-256 is `ac390874bf76eda7c0c8c6d16e87d2954ac51eabce885818e59e46412bdec7b4`.

- [Recorded data](data/README.md): all four local conditions and the ten-model API comparison.
- [Model weights and inference](models/README.md): three trained checkpoints and the pinned upstream vanilla model.
- [Arena source and instructions](arena/README.md) for opening the four packets in Godot.
- [Verification results](provenance/data-validation.json) and [source file provenance](provenance/imports.json).

The Arena plays recorded answers. It needs no model weights or API keys. The inference packages let researchers run the small models separately.

From the repository root, Python 3.11 or later can verify all the recorded data without extra packages:

```sh
python3 demo/evaluation/verify.py
```

The Mac application is distributed through [GitHub Releases](https://github.com/SophonticAI/Geometric-Reasoner-124M/releases). Select the four packet folders’ parent directory when it opens.

## Licensing and attribution

The frozen evaluation records carry the playback and verification permissions in [Part III](../LICENSE). Scientific documentation and independently generated Sophontic data use CC BY 4.0. The evaluation tools, inference packages and released checkpoints use the software terms in Part II. The Arena viewer retains its [MIT license](arena/LICENSE). Prior grants and upstream notices are recorded in [Attribution](../ATTRIBUTION.md).

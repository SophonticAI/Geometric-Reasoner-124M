# Integration provenance

`imports.json` records the source and packaged hashes of the imported evaluation and PyTorch files. `data-validation.json` records the complete comparison-data check. The model manifest binds the original checkpoint bytes to the displayed conditions. Runtime smoke reports record fresh output comparisons against the archive.

The repository stores one shared curriculum for the four producer packets. [The exporter](../evaluation/export_packets.py) writes standalone folders using the release names. The import record retains the producer paths and hashes alongside the packaged paths and hashes, including the release notes, neutral packet identifiers, and updated checksum lists. Original producer identifiers can be traced through the source paths and hashes in the import record. No manuscript text was changed as part of this integration.

The source working repositories remain private. The publication repo contains the selected release material, with independent verification of the original history described in the root [provenance note](../../provenance/README.md).

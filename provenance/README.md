# Original dates and publication integrity

The manuscripts were developed in the private GitHub repository **JDMPHD/latent-reasoning-papers**. GitHub records its creation at **2026-04-03 01:40:40 UTC**. This edition draws on the archive and has its own commit and release dates.

GitHub recorded the activity dates below when it received pushes or created branches. Each activity entry identifies the resulting commit. The commit points to the file tree and its exact bytes. These records establish that a specific draft was on GitHub **by** the stated time. The files may have been written earlier.

The original archive is private. An independent reviewer with access can check the dated activity directly on GitHub and inspect the corresponding manuscript blobs. Public readers can see the cited records and identifiers in [original-history.json](original-history.json). Checking the original GitHub record requires access to the archive.

The table distinguishes the earliest traced draft from the archived revision used for this edition. All dates in the table are UTC. Papers 12, 13, and 14 were labelled 11A, 11B, and 11C in the working repository.

| Paper | First traced commit | First draft on GitHub by (UTC) | Archived source commit | Source on GitHub by (UTC) |
| --- | --- | --- | --- | --- |
| 1 | `7d5d36911196` | 2026-04-03T01:40:44Z | `769b94b3de92` | 2026-04-03T01:40:44Z |
| 2 | `7d5d36911196` | 2026-04-03T01:40:44Z | `769b94b3de92` | 2026-04-03T01:40:44Z |
| 3 | `7d5d36911196` | 2026-04-03T01:40:44Z | `769b94b3de92` | 2026-04-21T21:26:01Z |
| 4 | `7d5d36911196` | 2026-04-03T01:40:44Z | `9e4d7d8ecf5e` | 2026-06-11T01:29:16Z |
| 5 | `7d5d36911196` | 2026-04-03T01:40:44Z | `9e4d7d8ecf5e` | 2026-06-11T01:29:16Z |
| 6 | `769b94b3de92` | 2026-04-21T21:26:01Z | `9e4d7d8ecf5e` | 2026-06-11T01:29:16Z |
| 7 | `04079285979b` | 2026-05-07T23:43:39Z | `04079285979b` | 2026-05-07T23:43:39Z |
| 8 | `769b94b3de92` | 2026-04-21T21:26:01Z | `27786e7b3f2c` | 2026-06-11T01:29:16Z |
| 9 | `5abdbd614427` | 2026-05-07T23:43:39Z | `04079285979b` | 2026-05-07T23:43:39Z |
| 10 | `04079285979b` | 2026-05-07T23:43:39Z | `04079285979b` | 2026-05-07T23:43:39Z |
| 11 | `04079285979b` | 2026-05-07T23:43:39Z | `9110fb46a041` | 2026-05-19T07:18:33Z |
| 12 | `04079285979b` | 2026-05-07T23:43:39Z | `c0f2745de2ce` | 2026-05-15T09:03:09Z |
| 13 | `04079285979b` | 2026-05-07T23:43:39Z | `b62a6b8b28ce` | 2026-05-15T09:03:09Z |
| 14 | `9110fb46a041` | 2026-05-19T07:18:33Z | `0719c522be05` | 2026-06-11T01:29:16Z |

Paper 5's April 3 file is an early manuscript with proposed experiments. The April 22 Makassar-time revision adds later results. Paper 9's May 5 commit is an ancestor of the commit GitHub recorded receiving on May 8 Makassar time. The history of that push includes the early draft.

Paper 10 incorporates a later local revision. Its input has a separate blob ID and SHA-256 digest in the ledger. The hosted date applies to the earlier archived text. Paper 11's comparative experiment plan was on GitHub by April 22 Makassar time. The table dates the subsequent comparative benchmark report separately.

## Checking the spring evidence

Use the activity ID in the ledger to locate the GitHub record. Check its server timestamp and its `after` commit. For an exact blob match, inspect the file at the recorded or earlier path in that commit. For Paper 9's early draft, verify that the cited draft commit is an ancestor of `after`, then inspect its file at the recorded path. Git author and committer dates are separate fields set by the commit creator. [Private repository activity](https://github.com/JDMPHD/latent-reasoning-papers/activity)

## Verifying this edition

The [original manifest](SHA256SUMS.edition_v1) and its [DigiCert timestamp](SHA256SUMS.edition_v1.tsr) describe the historical edition under its original filenames. The manuscripts and raw recorded data retain those bytes. Packet directories and reader documentation have since been revised. Use the [current manifest](SHA256SUMS) and [current timestamp](SHA256SUMS.tsr) to verify this checkout. The manifest covers every distributed file except itself and its own detached timestamp. The spring dates come from the GitHub activity above.

The manifest also covers the demo data, runtime source, and [model weight hash list](../demo/models/WEIGHTS-SHA256SUMS). The large checkpoint files are separate release downloads; the [download script](../demo/models/download.py) verifies them against the [model manifest](../demo/models/manifest.json).

From the repository root, verify the DigiCert timestamp over the manuscript/data edition and verify the full repository checksums:

```sh
curl -fsS https://cacerts.digicert.com/DigiCertTrustedRootG4.crt.pem -o /tmp/digicert-timestamp-root.pem
curl -fsS https://knowledge.digicert.com/content/dam/kb/attachments/time-stamp/DigiCertTrustedG4TimeStampingRSA4096SHA2562025CA1.pem -o /tmp/digicert-timestamp-issuer.pem
openssl ts -verify -data provenance/SHA256SUMS.edition_v1 -in provenance/SHA256SUMS.edition_v1.tsr \
  -CAfile /tmp/digicert-timestamp-root.pem -untrusted /tmp/digicert-timestamp-issuer.pem
openssl ts -verify -data provenance/SHA256SUMS -in provenance/SHA256SUMS.tsr \
  -CAfile /tmp/digicert-timestamp-root.pem -untrusted /tmp/digicert-timestamp-issuer.pem
shasum -a 256 -c provenance/SHA256SUMS
```

The immutable GitHub release binds the publication tag, commit, and uploaded release assets. After publication, run `gh release verify v1.0.0` from a clone and `gh release verify-asset v1.0.0 <asset-path>` for downloaded assets. [GitHub release verification](https://docs.github.com/en/code-security/how-tos/secure-your-supply-chain/secure-your-dependencies/verify-release-integrity)

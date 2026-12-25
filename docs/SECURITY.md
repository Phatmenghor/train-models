# Security

Single-user, local tool. It is not designed to be exposed to a network.

## In place
- API published on 127.0.0.1 only; refuses other `Host` values and any browser `Origin`.
- Optional shared token (`SHADOW_API_TOKEN`), compared in constant time.
- Containers run as a non-root user with all capabilities dropped and `no-new-privileges`.
- User-supplied paths are confined to the data folder; outputs never overwrite.
- Archives are extracted with traversal, link and size checks.
- FFmpeg is called with argument lists and a local-only protocol whitelist.
- Models: pinned revisions, checksum verification, no `trust_remote_code`.
- Secrets come from the environment and are redacted from job logs.
- Test containers have no network.

## Accepted limits
- Anyone with an account on the machine can reach the port unless a token is set.
- M2M100/NLLB base checkpoints are PyTorch pickle files (`pytorch_model.bin`); they come from
  pinned revisions of the publishers' repositories. Import packages only from sources you trust.
- Reviewer names on approvals are not authenticated.
- `requirements/constraints.txt` pins versions (torch and llama.cpp excluded) without hashes. A
  pip-audit of 92 packages on 2026-12-25 led to requiring setuptools >= 84.1; one Pillow advisory had
  no fixed version (Pillow is only in the training and test images, through TensorBoard).

## Voices and media
Use only authorised films, datasets and consenting speakers. There is no voice cloning.

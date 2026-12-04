# Llama public-copy identity evidence

The official `meta-llama/Llama-3.1-8B-Instruct` repository is gated (`gated=manual`). Direct GETs for the five required files returned HTTP 403 from both configured mirrors, but the pinned tree endpoint returned HTTP 200 and exposed the official file identities. The tree metadata is authoritative here: regular files use the Git blob SHA-1 and LFS files use the LFS SHA-256.

Pinned official revision: `f4a84bcc480f3281dedf0f8d0d7da6be3a57742f`.

| File | Official size | Official identity | Verified public source |
| --- | ---: | --- | --- |
| `config.json` | 855 | Git blob `0bb6fd75b3ad2fe988565929f329945262c2814e` | `NousResearch/Meta-Llama-3.1-8B-Instruct@e6d5338aa07a836803bfb874d19498b9ab918a04` |
| `generation_config.json` | 184 | Git blob `cc7276afd599de091142c6ed3005faf8a74aa257` | `NousResearch/Meta-Llama-3.1-8B-Instruct@e6d5338aa07a836803bfb874d19498b9ab918a04` |
| `tokenizer.json` | 9,085,657 | Git blob `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8` | `NousResearch/Meta-Llama-3.1-8B-Instruct@e6d5338aa07a836803bfb874d19498b9ab918a04` |
| `tokenizer_config.json` | 55,351 | Git blob `db88166e2bc4c799fd5d1ae643b75e84d03ee70e` | `aifeifei798/Meta-Llama-3.1-8B-Instruct@0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` |
| `special_tokens_map.json` | 296 | Git blob `02ee80b6196926a5ad790a004d9efd6ab1ba6542` | `NousResearch/Meta-Llama-3.1-8B-Instruct@e6d5338aa07a836803bfb874d19498b9ab918a04` |

The selected public bytes were downloaded with HTTP 200 and their computed identities match the official identities exactly. The worker stages each selected public URL and verifies its SHA-256 before publishing the model directory. The full official metadata, direct-file HTTP attempts, candidate byte hashes, URLs, and match results are in `files_manifest.json` and `config_comparison.md`.

Candidate results:

- `NousResearch/Meta-Llama-3.1-8B-Instruct@e6d5338aa07a836803bfb874d19498b9ab918a04` matches `config.json`, `generation_config.json`, `tokenizer.json`, and `special_tokens_map.json`; its `tokenizer_config.json` is a mismatch (50,870 bytes, blob `421cda369d1e01e742b01d82e3a39c7cc82a8586`).
- `unsloth/Llama-3.1-8B-Instruct@2f8563d9823175c14532d4cb880596456dd6d9a9` mismatches all five requested files.
- `aifeifei798/Meta-Llama-3.1-8B-Instruct@0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` matches all five requested files; it is used only for `tokenizer_config.json` because the collector selects the first matching candidate for each file.

The verified official `config.json` reports `vocab_size=128256` and `eos_token_id=[128001, 128008, 128009]`. D15 is therefore satisfied and the Frontier config was corrected accordingly. The remaining field differences are recorded in `config_comparison.md`; they are `head_dim` (Frontier-only), `transformers_version`, and `use_cache`.

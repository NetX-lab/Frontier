# vLLM 0.28.0 T01 upstream file evidence

Official identities come from the pinned repository tree endpoint. Regular files use the Git blob SHA-1; LFS files use the LFS SHA-256. Public source files are staged only after their downloaded bytes match the official identity.

## Official metadata

| Model | File | Metadata HTTP | Size (bytes) | Blob ID | LFS SHA-256 | Metadata URL |
| --- | --- | ---: | ---: | --- | --- | --- |
| `llama3.1-8b` | `config.json` | 200 | 855 | `0bb6fd75b3ad2fe988565929f329945262c2814e` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/f4a84bcc480f3281dedf0f8d0d7da6be3a57742f?recursive=true |
| `llama3.1-8b` | `generation_config.json` | 200 | 184 | `cc7276afd599de091142c6ed3005faf8a74aa257` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/f4a84bcc480f3281dedf0f8d0d7da6be3a57742f?recursive=true |
| `llama3.1-8b` | `tokenizer.json` | 200 | 9085657 | `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/f4a84bcc480f3281dedf0f8d0d7da6be3a57742f?recursive=true |
| `llama3.1-8b` | `tokenizer_config.json` | 200 | 55351 | `db88166e2bc4c799fd5d1ae643b75e84d03ee70e` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/f4a84bcc480f3281dedf0f8d0d7da6be3a57742f?recursive=true |
| `llama3.1-8b` | `special_tokens_map.json` | 200 | 296 | `02ee80b6196926a5ad790a004d9efd6ab1ba6542` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/f4a84bcc480f3281dedf0f8d0d7da6be3a57742f?recursive=true |
| `qwen3-a3b-30b-moe` | `config.json` | 200 | 963 | `06163156f7465806e84062cf35818afa638b6221` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879?recursive=true |
| `qwen3-a3b-30b-moe` | `generation_config.json` | 200 | 239 | `a6d85d282d6ae2661cc6146ef840d1706371b91c` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879?recursive=true |
| `qwen3-a3b-30b-moe` | `tokenizer.json` | 200 | 11422654 | `—` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879?recursive=true |
| `qwen3-a3b-30b-moe` | `tokenizer_config.json` | 200 | 9377 | `51c1be0d9192e7f6e6596de71d0f07d58fbc32ac` | `—` | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/api/models/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879?recursive=true |

## File source and candidate checks

### `llama3.1-8b`

#### `config.json`

Official identity: `{"blob_id": "0bb6fd75b3ad2fe988565929f329945262c2814e", "lfs_sha256": null, "repository": "meta-llama/Llama-3.1-8B-Instruct", "revision": "f4a84bcc480f3281dedf0f8d0d7da6be3a57742f", "size_bytes": 855}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 855 | `0bb6fd75b3ad2fe988565929f329945262c2814e` | `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/config.json |
| `unsloth/Llama-3.1-8B-Instruct` | `2f8563d9823175c14532d4cb880596456dd6d9a9` | 200 | 896 | `d6de0368686348c266f987990a410e60f4738724` | `ad98082c6bc4ea7078915219241814762be259de16d6ca5f170ba02820b3928b` | no | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/unsloth/Llama-3.1-8B-Instruct/resolve/2f8563d9823175c14532d4cb880596456dd6d9a9/config.json |
| `aifeifei798/Meta-Llama-3.1-8B-Instruct` | `0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` | 200 | 855 | `0bb6fd75b3ad2fe988565929f329945262c2814e` | `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/aifeifei798/Meta-Llama-3.1-8B-Instruct/resolve/0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f/config.json |
| selected `public_copy` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 855 | `0bb6fd75b3ad2fe988565929f329945262c2814e` | `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/config.json |

#### `generation_config.json`

Official identity: `{"blob_id": "cc7276afd599de091142c6ed3005faf8a74aa257", "lfs_sha256": null, "repository": "meta-llama/Llama-3.1-8B-Instruct", "revision": "f4a84bcc480f3281dedf0f8d0d7da6be3a57742f", "size_bytes": 184}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 184 | `cc7276afd599de091142c6ed3005faf8a74aa257` | `189fb0c0d7fd8a527db217c0a60a0e013f0394cd8800f9697a666a9e75e5f7fd` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/generation_config.json |
| `unsloth/Llama-3.1-8B-Instruct` | `2f8563d9823175c14532d4cb880596456dd6d9a9` | 200 | 239 | `d3af262e14cd9f678b04201e6a04ca36ba4ebb48` | `6d4f979915331212d7672c68b22a4ddad9e21ed8126cf2bd1ea6b2b88f595c1c` | no | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/unsloth/Llama-3.1-8B-Instruct/resolve/2f8563d9823175c14532d4cb880596456dd6d9a9/generation_config.json |
| `aifeifei798/Meta-Llama-3.1-8B-Instruct` | `0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` | 200 | 184 | `cc7276afd599de091142c6ed3005faf8a74aa257` | `189fb0c0d7fd8a527db217c0a60a0e013f0394cd8800f9697a666a9e75e5f7fd` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/aifeifei798/Meta-Llama-3.1-8B-Instruct/resolve/0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f/generation_config.json |
| selected `public_copy` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 184 | `cc7276afd599de091142c6ed3005faf8a74aa257` | `189fb0c0d7fd8a527db217c0a60a0e013f0394cd8800f9697a666a9e75e5f7fd` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/generation_config.json |

#### `tokenizer.json`

Official identity: `{"blob_id": "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8", "lfs_sha256": null, "repository": "meta-llama/Llama-3.1-8B-Instruct", "revision": "f4a84bcc480f3281dedf0f8d0d7da6be3a57742f", "size_bytes": 9085657}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 9085657 | `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8` | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/tokenizer.json |
| `unsloth/Llama-3.1-8B-Instruct` | `2f8563d9823175c14532d4cb880596456dd6d9a9` | 200 | 17209920 | `475b31150454dc05e90b9c4c1adbd699f4e2774b` | `6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b` | no | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/unsloth/Llama-3.1-8B-Instruct/resolve/2f8563d9823175c14532d4cb880596456dd6d9a9/tokenizer.json |
| `aifeifei798/Meta-Llama-3.1-8B-Instruct` | `0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` | 200 | 9085657 | `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8` | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/aifeifei798/Meta-Llama-3.1-8B-Instruct/resolve/0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f/tokenizer.json |
| selected `public_copy` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 9085657 | `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8` | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/tokenizer.json |

#### `tokenizer_config.json`

Official identity: `{"blob_id": "db88166e2bc4c799fd5d1ae643b75e84d03ee70e", "lfs_sha256": null, "repository": "meta-llama/Llama-3.1-8B-Instruct", "revision": "f4a84bcc480f3281dedf0f8d0d7da6be3a57742f", "size_bytes": 55351}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 50870 | `421cda369d1e01e742b01d82e3a39c7cc82a8586` | `24e8a6dc2547164b7002e3125f10b415105644fcf02bf9ad8b674c87b1eaaed6` | no | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/tokenizer_config.json |
| `unsloth/Llama-3.1-8B-Instruct` | `2f8563d9823175c14532d4cb880596456dd6d9a9` | 200 | 55492 | `c363e4a8f27281356aed0aa5a0c397d41993d98f` | `671ecdff1a4241f7d3e0ad21d347ada7d90f673810906727c124972e3ce03465` | no | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/unsloth/Llama-3.1-8B-Instruct/resolve/2f8563d9823175c14532d4cb880596456dd6d9a9/tokenizer_config.json |
| `aifeifei798/Meta-Llama-3.1-8B-Instruct` | `0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` | 200 | 55351 | `db88166e2bc4c799fd5d1ae643b75e84d03ee70e` | `177c7b61e616fecb84c17ce0591acb92c6c4d60e9ac5ababfb940ff23bbcd424` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/aifeifei798/Meta-Llama-3.1-8B-Instruct/resolve/0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f/tokenizer_config.json |
| selected `public_copy` | `0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` | 200 | 55351 | `db88166e2bc4c799fd5d1ae643b75e84d03ee70e` | `177c7b61e616fecb84c17ce0591acb92c6c4d60e9ac5ababfb940ff23bbcd424` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/aifeifei798/Meta-Llama-3.1-8B-Instruct/resolve/0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f/tokenizer_config.json |

#### `special_tokens_map.json`

Official identity: `{"blob_id": "02ee80b6196926a5ad790a004d9efd6ab1ba6542", "lfs_sha256": null, "repository": "meta-llama/Llama-3.1-8B-Instruct", "revision": "f4a84bcc480f3281dedf0f8d0d7da6be3a57742f", "size_bytes": 296}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 296 | `02ee80b6196926a5ad790a004d9efd6ab1ba6542` | `6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/special_tokens_map.json |
| `unsloth/Llama-3.1-8B-Instruct` | `2f8563d9823175c14532d4cb880596456dd6d9a9` | 200 | 454 | `3c1d04911c269b925af977a3151c9704e990e4d0` | `94e708c3f5e64acf85bbe5ad01467a1248faadb73e83b41793087ecced586e8f` | no | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/unsloth/Llama-3.1-8B-Instruct/resolve/2f8563d9823175c14532d4cb880596456dd6d9a9/special_tokens_map.json |
| `aifeifei798/Meta-Llama-3.1-8B-Instruct` | `0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f` | 200 | 296 | `02ee80b6196926a5ad790a004d9efd6ab1ba6542` | `6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/aifeifei798/Meta-Llama-3.1-8B-Instruct/resolve/0c65bc9a23fb254e90f7cd4ba4c61a2cc11ee18f/special_tokens_map.json |
| selected `public_copy` | `e6d5338aa07a836803bfb874d19498b9ab918a04` | 200 | 296 | `02ee80b6196926a5ad790a004d9efd6ab1ba6542` | `6f38c73729248f6c127296386e3cdde96e254636cc58b4169d3fd32328d9a8ec` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/e6d5338aa07a836803bfb874d19498b9ab918a04/special_tokens_map.json |

## Config comparison

Pinned revision: `f4a84bcc480f3281dedf0f8d0d7da6be3a57742f`.

| Field | Checked-in Frontier | Upstream | Equal |
| --- | --- | --- | --- |
| `architectures` | `["LlamaForCausalLM"]` | `["LlamaForCausalLM"]` | yes |
| `attention_bias` | `false` | `false` | yes |
| `attention_dropout` | `0.0` | `0.0` | yes |
| `bos_token_id` | `128000` | `128000` | yes |
| `eos_token_id` | `[128001, 128008, 128009]` | `[128001, 128008, 128009]` | yes |
| `head_dim` | `128` | `"<missing>"` | no |
| `hidden_act` | `"silu"` | `"silu"` | yes |
| `hidden_size` | `4096` | `4096` | yes |
| `initializer_range` | `0.02` | `0.02` | yes |
| `intermediate_size` | `14336` | `14336` | yes |
| `max_position_embeddings` | `131072` | `131072` | yes |
| `mlp_bias` | `false` | `false` | yes |
| `model_type` | `"llama"` | `"llama"` | yes |
| `num_attention_heads` | `32` | `32` | yes |
| `num_hidden_layers` | `32` | `32` | yes |
| `num_key_value_heads` | `8` | `8` | yes |
| `pretraining_tp` | `1` | `1` | yes |
| `rms_norm_eps` | `1e-05` | `1e-05` | yes |
| `rope_scaling.factor` | `8.0` | `8.0` | yes |
| `rope_scaling.high_freq_factor` | `4.0` | `4.0` | yes |
| `rope_scaling.low_freq_factor` | `1.0` | `1.0` | yes |
| `rope_scaling.original_max_position_embeddings` | `8192` | `8192` | yes |
| `rope_scaling.rope_type` | `"llama3"` | `"llama3"` | yes |
| `rope_theta` | `500000.0` | `500000.0` | yes |
| `tie_word_embeddings` | `false` | `false` | yes |
| `torch_dtype` | `"bfloat16"` | `"bfloat16"` | yes |
| `transformers_version` | `"4.47.1"` | `"4.42.3"` | no |
| `use_cache` | `false` | `true` | no |
| `vocab_size` | `128256` | `128256` | yes |

### `qwen3-a3b-30b-moe`

#### `config.json`

Official identity: `{"blob_id": "06163156f7465806e84062cf35818afa638b6221", "lfs_sha256": null, "repository": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879", "size_bytes": 963}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| selected `official` | `d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879` | 200 | 963 | `06163156f7465806e84062cf35818afa638b6221` | `a1ee086a68d0cbfc87316da00ba4b8507bd1292978108e2496201a30a450f438` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/Qwen/Qwen3-30B-A3B-Instruct-2507/resolve/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879/config.json |

#### `generation_config.json`

Official identity: `{"blob_id": "a6d85d282d6ae2661cc6146ef840d1706371b91c", "lfs_sha256": null, "repository": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879", "size_bytes": 239}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| selected `official` | `d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879` | 200 | 239 | `a6d85d282d6ae2661cc6146ef840d1706371b91c` | `19d306dd769db12a9d710b44cf7f83b635efbe5166b84fb4358a08fb7d88bb53` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/Qwen/Qwen3-30B-A3B-Instruct-2507/resolve/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879/generation_config.json |

#### `tokenizer.json`

Official identity: `{"blob_id": null, "lfs_sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", "repository": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879", "size_bytes": 11422654}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| selected `official` | `d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879` | 200 | 11422654 | `949e1ec83f61520a25c75426edc4a43acc36f29a` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/Qwen/Qwen3-30B-A3B-Instruct-2507/resolve/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879/tokenizer.json |

#### `tokenizer_config.json`

Official identity: `{"blob_id": "51c1be0d9192e7f6e6596de71d0f07d58fbc32ac", "lfs_sha256": null, "repository": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879", "size_bytes": 9377}`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| selected `official` | `d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879` | 200 | 9377 | `51c1be0d9192e7f6e6596de71d0f07d58fbc32ac` | `a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3` | yes | https://a.z01.normandyfunc.com/artifactory/api/huggingfaceml/huggingface-mirror/Qwen/Qwen3-30B-A3B-Instruct-2507/resolve/d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879/tokenizer_config.json |

#### `special_tokens_map.json`

Official identity: `unavailable`.

| Candidate/source | Revision | HTTP | Size | Computed blob ID | Computed SHA-256 | Match | URL |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| selected source | — | — | — | — | — | no | — |

## Config comparison

Pinned revision: `d253a4fc1cd1282cf04cb5ff05bfb05e3d84f879`.

| Field | Checked-in Frontier | Upstream | Equal |
| --- | --- | --- | --- |
| `architectures` | `["Qwen3MoeForCausalLM"]` | `["Qwen3MoeForCausalLM"]` | yes |
| `attention_bias` | `false` | `false` | yes |
| `attention_dropout` | `0.0` | `0.0` | yes |
| `bos_token_id` | `151643` | `151643` | yes |
| `decoder_sparse_step` | `1` | `1` | yes |
| `eos_token_id` | `151645` | `151645` | yes |
| `head_dim` | `128` | `128` | yes |
| `hidden_act` | `"silu"` | `"silu"` | yes |
| `hidden_size` | `2048` | `2048` | yes |
| `initializer_range` | `0.02` | `0.02` | yes |
| `intermediate_size` | `6144` | `6144` | yes |
| `max_position_embeddings` | `262144` | `262144` | yes |
| `max_window_layers` | `48` | `48` | yes |
| `mlp_only_layers` | `[]` | `[]` | yes |
| `model_type` | `"qwen3_moe"` | `"qwen3_moe"` | yes |
| `moe_intermediate_size` | `768` | `768` | yes |
| `norm_topk_prob` | `true` | `true` | yes |
| `num_attention_heads` | `32` | `32` | yes |
| `num_experts` | `128` | `128` | yes |
| `num_experts_per_tok` | `8` | `8` | yes |
| `num_hidden_layers` | `48` | `48` | yes |
| `num_key_value_heads` | `4` | `4` | yes |
| `output_router_logits` | `false` | `false` | yes |
| `rms_norm_eps` | `1e-06` | `1e-06` | yes |
| `rope_scaling` | `null` | `null` | yes |
| `rope_theta` | `10000000` | `10000000` | yes |
| `router_aux_loss_coef` | `0.001` | `0.001` | yes |
| `sliding_window` | `null` | `null` | yes |
| `tie_word_embeddings` | `false` | `false` | yes |
| `torch_dtype` | `"bfloat16"` | `"bfloat16"` | yes |
| `transformers_version` | `"4.52.3"` | `"4.51.0"` | no |
| `use_cache` | `true` | `true` | yes |
| `use_qk_norm` | `true` | `"<missing>"` | no |
| `use_sliding_window` | `false` | `false` | yes |
| `vocab_size` | `151936` | `151936` | yes |

## D15 result

The verified official Llama config reports `vocab_size=128256` and `eos_token_id=[128001, 128008, 128009]`. The checked-in Frontier config now reports `vocab_size=128256` and `eos_token_id=[128001, 128008, 128009]`. D15 condition satisfied: `True`. The pinned Frontier config hash is `6c3aba00d7114299b6f86b0f192c613aada5ca49508484a558ec94cddeced9c4`.

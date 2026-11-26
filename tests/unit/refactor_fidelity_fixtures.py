"""Current predictor defaults for synthetic fidelity comparison artifacts."""


def engine_step_defaults():
    """The three paths a current predictor writes into config.json."""
    from frontier.config import RandomForrestExecutionTimePredictorConfig
    config = RandomForrestExecutionTimePredictorConfig()
    return {key: getattr(config, key) for key in (
        "kv_cache_blocks_kernel_only_input_file", "input_preparation_kernel_only_input_file",
        "sampling_kernel_only_input_file",
    )}

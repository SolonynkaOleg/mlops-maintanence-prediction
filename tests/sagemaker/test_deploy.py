from maintenance_prediction.sagemaker_pipeline.entrypoints.deploy import (
    _deployment_names,
    _production_variant,
)


def test_serverless_variant_is_the_demo_default_shape() -> None:
    variant = _production_variant(
        "candidate-model",
        use_serverless=True,
        instance_type="ml.m5.large",
        memory_size_mb=2048,
        max_concurrency=1,
    )

    assert variant["ServerlessConfig"] == {
        "MemorySizeInMB": 2048,
        "MaxConcurrency": 1,
    }
    assert "InstanceType" not in variant


def test_realtime_variant_and_name_do_not_collide_with_serverless() -> None:
    realtime = _production_variant(
        "candidate-model",
        use_serverless=False,
        instance_type="ml.m5.large",
        memory_size_mb=2048,
        max_concurrency=1,
    )
    serverless_names = _deployment_names(
        "maintenance-prediction-dev",
        "arn:aws:sagemaker:eu-central-1:123456789012:model-package/example/1",
        use_serverless=True,
        instance_type="ml.m5.large",
        memory_size_mb=2048,
        max_concurrency=1,
    )
    realtime_names = _deployment_names(
        "maintenance-prediction-dev",
        "arn:aws:sagemaker:eu-central-1:123456789012:model-package/example/1",
        use_serverless=False,
        instance_type="ml.m5.large",
        memory_size_mb=2048,
        max_concurrency=1,
    )

    assert realtime["InitialInstanceCount"] == 1
    assert realtime["InstanceType"] == "ml.m5.large"
    assert "ServerlessConfig" not in realtime
    assert serverless_names != realtime_names

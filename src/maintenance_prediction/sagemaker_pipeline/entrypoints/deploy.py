"""Idempotently create or update an explicitly enabled SageMaker endpoint."""

from __future__ import annotations

import argparse
import hashlib
from typing import Any

import boto3
from botocore.exceptions import ClientError


def _not_found(error: ClientError) -> bool:
    return error.response.get("Error", {}).get("Code") == "ValidationException"


def _deployment_names(
    endpoint_name: str,
    model_package_arn: str,
    *,
    use_serverless: bool,
    instance_type: str,
    memory_size_mb: int,
    max_concurrency: int,
) -> tuple[str, str]:
    mode = (
        f"serverless:{memory_size_mb}:{max_concurrency}"
        if use_serverless
        else f"realtime:{instance_type}"
    )
    suffix = hashlib.sha256(f"{model_package_arn}:{mode}".encode()).hexdigest()[:10]
    return f"{endpoint_name}-model-{suffix}", f"{endpoint_name}-config-{suffix}"


def _production_variant(
    model_name: str,
    *,
    use_serverless: bool,
    instance_type: str,
    memory_size_mb: int,
    max_concurrency: int,
) -> dict[str, Any]:
    variant: dict[str, Any] = {"VariantName": "AllTraffic", "ModelName": model_name}
    if use_serverless:
        variant["ServerlessConfig"] = {
            "MemorySizeInMB": memory_size_mb,
            "MaxConcurrency": max_concurrency,
        }
    else:
        variant.update({"InitialInstanceCount": 1, "InstanceType": instance_type})
    return variant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-package-arn", required=True)
    parser.add_argument("--endpoint-name", required=True)
    parser.add_argument("--instance-type", required=True)
    parser.add_argument("--use-serverless", default="true")
    parser.add_argument("--serverless-memory-size-mb", type=int, default=2048)
    parser.add_argument("--serverless-max-concurrency", type=int, default=1)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--environment", required=True)
    args = parser.parse_args()
    use_serverless = args.use_serverless.lower() == "true"
    if args.serverless_memory_size_mb not in {1024, 2048, 3072, 4096, 5120, 6144}:
        raise ValueError("serverless memory must be 1024-6144 MB in 1024 MB increments")
    if not 1 <= args.serverless_max_concurrency <= 200:
        raise ValueError("serverless max concurrency must be between 1 and 200")

    model_name, config_name = _deployment_names(
        args.endpoint_name,
        args.model_package_arn,
        use_serverless=use_serverless,
        instance_type=args.instance_type,
        memory_size_mb=args.serverless_memory_size_mb,
        max_concurrency=args.serverless_max_concurrency,
    )
    tags = [
        {"Key": "project", "Value": args.project},
        {"Key": "environment", "Value": args.environment},
        {"Key": "managed-by", "Value": "sagemaker-pipelines"},
    ]
    client = boto3.client("sagemaker")
    try:
        client.describe_model(ModelName=model_name)
    except ClientError as exc:
        if not _not_found(exc):
            raise
        client.create_model(
            ModelName=model_name,
            ExecutionRoleArn=args.role_arn,
            PrimaryContainer={"ModelPackageName": args.model_package_arn},
            Tags=tags,
        )
    try:
        client.describe_endpoint_config(EndpointConfigName=config_name)
    except ClientError as exc:
        if not _not_found(exc):
            raise
        variant = _production_variant(
            model_name,
            use_serverless=use_serverless,
            instance_type=args.instance_type,
            memory_size_mb=args.serverless_memory_size_mb,
            max_concurrency=args.serverless_max_concurrency,
        )
        client.create_endpoint_config(
            EndpointConfigName=config_name,
            ProductionVariants=[variant],
            Tags=tags,
        )
    try:
        endpoint = client.describe_endpoint(EndpointName=args.endpoint_name)
    except ClientError as exc:
        if not _not_found(exc):
            raise
        client.create_endpoint(
            EndpointName=args.endpoint_name,
            EndpointConfigName=config_name,
            Tags=tags,
        )
    else:
        if endpoint["EndpointConfigName"] != config_name:
            client.update_endpoint(
                EndpointName=args.endpoint_name,
                EndpointConfigName=config_name,
            )
    client.get_waiter("endpoint_in_service").wait(EndpointName=args.endpoint_name)


if __name__ == "__main__":
    main()

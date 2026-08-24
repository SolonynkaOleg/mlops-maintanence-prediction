from pathlib import Path


def test_cloudformation_is_tagged_and_does_not_require_custom_ecr() -> None:
    template = Path("deploy/sagemaker/infrastructure.yaml").read_text(encoding="utf-8")

    assert "AWS::S3::Bucket" in template
    assert "AWS::IAM::Role" in template
    assert "AWS::SageMaker::ModelPackageGroup" in template
    assert "AWS::ECR::Repository" not in template
    assert template.count("Key: project") >= 3
    assert template.count("Key: environment") >= 3
    assert "BlockPublicAcls: true" in template
    assert "DeletionPolicy: Retain" in template


def test_iam_scope_does_not_use_administrator_managed_policy() -> None:
    template = Path("deploy/sagemaker/infrastructure.yaml").read_text(encoding="utf-8")

    assert "AdministratorAccess" not in template
    assert "AmazonSageMakerFullAccess" not in template
    assert "PassOnlyThisRole" in template
    assert "${PipelineBucket.Arn}/raw/*" in template


def test_execution_role_can_tag_pipeline_generated_jobs() -> None:
    template = Path("deploy/sagemaker/infrastructure.yaml").read_text(encoding="utf-8")

    assert "sagemaker:AddTags" in template
    assert "processing-job/pipelines-*" in template
    assert "training-job/pipelines-*" in template
    assert "hyper-parameter-tuning-job/pipelines-*" in template

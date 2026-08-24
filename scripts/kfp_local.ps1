param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "status", "run", "cleanup")]
    [string]$Action = "status"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Kind = Join-Path $ProjectRoot ".tools\kind.exe"
$Kubeconfig = Join-Path $ProjectRoot "artifacts\kfp\kubeconfig"
$ClusterName = "mlops-kfp"
$KfpVersion = "2.16.0"
$KfpImage = "maintenance-prediction-kfp:0.1.0"

function Install-Kind {
    if (Test-Path -LiteralPath $Kind) { return }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Kind) | Out-Null
    $binary = "https://kind.sigs.k8s.io/dl/v0.31.0/kind-windows-amd64"
    Invoke-WebRequest -Uri $binary -OutFile $Kind
    Invoke-WebRequest -Uri "$binary.sha256sum" -OutFile "$Kind.sha256sum"
    $expected = ((Get-Content "$Kind.sha256sum" -Raw).Split()[0]).ToLower()
    $actual = (Get-FileHash $Kind -Algorithm SHA256).Hash.ToLower()
    if ($expected -ne $actual) { throw "kind binary checksum mismatch" }
}

function Invoke-Kubectl {
    & kubectl --kubeconfig $Kubeconfig @args
    if ($LASTEXITCODE -ne 0) { throw "kubectl failed: $args" }
}

function Read-LocalEnvironment {
    $values = @{}
    $path = Join-Path $ProjectRoot ".env"
    if (Test-Path -LiteralPath $path) {
        foreach ($line in Get-Content $path) {
            if ($line -match '^\s*([^#=]+)=(.*)$') {
                $values[$matches[1].Trim()] = $matches[2].Trim()
            }
        }
    }
    return $values
}

function Install-RuntimeSecret {
    $values = Read-LocalEnvironment
    $access = if ($values["MINIO_ROOT_USER"]) { $values["MINIO_ROOT_USER"] } else { "localadmin" }
    $secret = if ($values["MINIO_ROOT_PASSWORD"]) { $values["MINIO_ROOT_PASSWORD"] } else { "localminio123" }
    $manifest = & kubectl --kubeconfig $Kubeconfig -n kubeflow create secret generic maintenance-runtime-secrets `
        --from-literal="access-key=$access" `
        --from-literal="secret-key=$secret" `
        --dry-run=client -o json
    if ($LASTEXITCODE -ne 0) { throw "could not render Kubernetes Secret" }
    $manifest | & kubectl --kubeconfig $Kubeconfig apply -f - | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "could not apply Kubernetes Secret" }
}

function Show-Status {
    Install-Kind
    & $Kind get clusters
    if (Test-Path -LiteralPath $Kubeconfig) {
        Invoke-Kubectl get pods -n kubeflow
        Invoke-Kubectl get service -n kubeflow ml-pipeline-ui-nodeport ml-pipeline-api-nodeport
        Invoke-Kubectl get workflows -n kubeflow
    }
    docker compose -f (Join-Path $ProjectRoot "compose.yaml") ps
}

if ($Action -eq "setup") {
    Install-Kind
    docker info | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Docker Desktop is not running" }
    Push-Location $ProjectRoot
    try {
        uv sync --frozen --group dev --group kfp
        uv run --group kfp python scripts/compile_kfp_pipeline.py
        docker compose up -d --build
        if ($LASTEXITCODE -ne 0) { throw "Docker Compose build/start failed" }
        $clusters = & $Kind get clusters
        if ($clusters -notcontains $ClusterName) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Kubeconfig) | Out-Null
            & $Kind create cluster --name $ClusterName --config deploy/kfp/kind-config.yaml --kubeconfig $Kubeconfig
            if ($LASTEXITCODE -ne 0) { throw "kind cluster creation failed" }
        }
        elseif (-not (Test-Path -LiteralPath $Kubeconfig)) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Kubeconfig) | Out-Null
            & $Kind export kubeconfig --name $ClusterName --kubeconfig $Kubeconfig
            if ($LASTEXITCODE -ne 0) { throw "could not export mlops-kfp kubeconfig" }
        }
        Invoke-Kubectl cluster-info
        Invoke-Kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$KfpVersion"
        Invoke-Kubectl wait --for condition=established --timeout=120s crd/applications.app.k8s.io
        Invoke-Kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=$KfpVersion"
        Invoke-Kubectl apply -f deploy/kfp/runtime.yaml
        Install-RuntimeSecret
        # The upstream inverse proxy registers a GCE VM and is not used by the
        # local NodePort exposure. Keep it disabled in this dedicated kind cluster.
        Invoke-Kubectl scale deployment/proxy-agent -n kubeflow --replicas=0
        docker build -f Dockerfile.kfp -t $KfpImage .
        if ($LASTEXITCODE -ne 0) { throw "KFP component image build failed" }
        & $Kind load docker-image $KfpImage --name $ClusterName
        if ($LASTEXITCODE -ne 0) { throw "could not load KFP image into kind" }
        Invoke-Kubectl rollout status deployment/mysql -n kubeflow --timeout=600s
        Invoke-Kubectl rollout restart deployment/metadata-grpc-deployment -n kubeflow
        $requiredDeployments = @(
            "cache-server", "metadata-grpc-deployment", "metadata-writer",
            "ml-pipeline", "ml-pipeline-persistenceagent",
            "ml-pipeline-scheduledworkflow", "ml-pipeline-ui",
            "ml-pipeline-visualizationserver", "mysql", "seaweedfs",
            "workflow-controller"
        )
        foreach ($deployment in $requiredDeployments) {
            Invoke-Kubectl rollout status "deployment/$deployment" -n kubeflow --timeout=600s
        }
        Show-Status
        Write-Host "KFP UI: http://localhost:8081"
        Write-Host "KFP API: http://localhost:8888"
    }
    finally { Pop-Location }
}
elseif ($Action -eq "status") {
    Push-Location $ProjectRoot
    try { Show-Status } finally { Pop-Location }
}
elseif ($Action -eq "run") {
    Push-Location $ProjectRoot
    try {
        docker compose exec airflow-scheduler airflow dags unpause cmapss_dataset_ingestion | Out-Null
        docker compose exec airflow-scheduler airflow dags trigger cmapss_dataset_ingestion
    }
    finally { Pop-Location }
}
elseif ($Action -eq "cleanup") {
    Install-Kind
    $clusters = & $Kind get clusters
    if ($clusters -contains $ClusterName) {
        & $Kind delete cluster --name $ClusterName
        if ($LASTEXITCODE -ne 0) { throw "kind cluster cleanup failed" }
    }
    Write-Host "Deleted only kind cluster '$ClusterName'. Compose data was preserved."
}

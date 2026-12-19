# Finsights AI API Helm chart

ArgoCD deploys this chart from `finsights-ai-service/deploy/helm` into the
`orchestration` namespace. The API image tag is stored in `values.yaml`; the
`sync-api-image` workflow updates it after the API image publishing workflow
completes successfully on `main`.

The chart expects the existing `finsights-ai-api-provider-keys` PVC,
`mysql-ca-certificates` ConfigMap, and the `dagster-pipeline-secrets` and
`finsights-embeddings-postgresql-secret` Kubernetes Secrets. The first two
remain provisioned by the Dagster platform chart so the provider key data is
preserved across API image rollouts.

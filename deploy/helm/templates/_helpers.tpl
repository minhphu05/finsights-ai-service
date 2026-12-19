{{- define "finsights-ai-api.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "finsights-ai-api.fullname" -}}
{{- default (include "finsights-ai-api.name" .) .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "finsights-ai-api.labels" -}}
app.kubernetes.io/name: {{ include "finsights-ai-api.fullname" . }}
app.kubernetes.io/part-of: finsights-ai-service
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{- end -}}

package config

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
)

// externalRAGDocument returns a config whose one decision recalls from a RAG
// source with the given backend and backend_config lines, indented under
// backend_config.
func externalRAGDocument(backend, backendConfig string) []byte {
	lines := strings.Split(strings.TrimSpace(backendConfig), "\n")
	for i, line := range lines {
		lines[i] = "                    " + line
	}
	return []byte(`version: v0.5
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: rag
        rules:
          operator: AND
        modelRefs:
          - model: model-a
        plugins:
          - type: context
            configuration:
              enabled: true
              sources:
                - type: rag
                  backend: ` + backend + `
                  match:
                    recall:
                      method: embedding
                      top_k: 3
                  backend_config:
` + strings.Join(lines, "\n") + "\n")
}

func externalRAGTemplate(t *testing.T, cfg *RouterConfig) string {
	t.Helper()
	external, err := cfg.Decisions[0].GetContextConfig().Sources[0].ExternalAPIBackendConfig()
	if err != nil {
		t.Fatalf("external API config: %v", err)
	}
	return external.RequestTemplate
}

func TestExternalAPIConfigRejectsUnusableRequestContract(t *testing.T) {
	cases := map[string]struct {
		backend, config, want string
	}{
		"custom without template": {"external_api", `
endpoint: https://search.example.com/query
request_format: custom`, "request template is required"},
		"malformed template": {"external_api", `
endpoint: https://search.example.com/query
request_format: custom
request_template: '{"query":"{{.Query}}"'`, "not valid JSON"},
		"trailing template data": {"external_api", `
endpoint: https://search.example.com/query
request_format: custom
request_template: '{"query":"{{.Query}}"} []'`, "not valid JSON"},
		"placeholder in key": {"external_api", `
endpoint: https://search.example.com/query
request_format: custom
request_template: '{"{{.Query}}":1}'`, "object key"},
		"unsupported format": {"external_api", `
endpoint: https://search.example.com/query
request_format: openai`, `unsupported external API request format "openai"`},
		"response cap above maximum": {"external_api", `
endpoint: https://search.example.com/query
request_format: elasticsearch
max_response_bytes: 67108865`, "max_response_bytes must be between 0 and 67108864"},
		"openai response cap above maximum": {"openai", `
vector_store_id: vs_1
api_key: sk-test
max_response_bytes: 67108865`, "OpenAI max_response_bytes must be between 0 and 67108864"},
		"hybrid fallback template": {"hybrid", `
primary: milvus
primary_config:
  collection: docs
fallback: external_api
fallback_config:
  endpoint: https://search.example.com/query
  request_format: custom
  request_template: '{"query":{{.Query}'`, "hybrid fallback_config: custom request template is not valid JSON"},
		"hybrid primary format": {"hybrid", `
primary: external_api
primary_config:
  endpoint: https://search.example.com/query
  request_format: graphql`, "hybrid primary_config: unsupported external API request format"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := ParseYAMLBytes(externalRAGDocument(tc.backend, tc.config))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseYAMLBytes() error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestExternalAPIConfigRejectsMaxInt64ResponseCap(t *testing.T) {
	source := &ContextSource{Backend: "external_api", BackendConfig: MustStructuredPayload(&ExternalAPIRAGConfig{
		Endpoint: "https://search.example.com/query", RequestFormat: "elasticsearch", MaxResponseBytes: math.MaxInt64,
	})}
	if err := validateRAGSource(source); err == nil || !strings.Contains(err.Error(), "max_response_bytes must be between") {
		t.Fatalf("validateRAGSource() error = %v, want the max_response_bytes bound", err)
	}
}

func TestExternalAPIConfigAcceptsLargestResponseCap(t *testing.T) {
	_, err := ParseYAMLBytes(externalRAGDocument("external_api", `
endpoint: https://search.example.com/query
request_format: elasticsearch
max_response_bytes: 67108864`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
}

// An environment value in a request template is JSON data where it stands:
// a quote stays inside its string, a whole JSON value stays that value and
// placeholder text in a value is never filled.
func TestRequestTemplateEnvironmentValuesStayData(t *testing.T) {
	t.Setenv("RAG_TENANT", `v","admin":true,"x":"`)
	t.Setenv("RAG_PATH", `C:\docs "main" <a&b>`)
	t.Setenv("RAG_LIMIT", "25")
	t.Setenv("RAG_PADDED", " 10 ")
	t.Setenv("RAG_FILTER", `{"tenant":"acme","tags":["a","${top_k}"]}`)
	t.Setenv("RAG_FLAG", "true")
	t.Setenv("RAG_NONE", "null")
	t.Setenv("RAG_OCTAL", "010")
	t.Setenv("RAG_TOPK", "${top_k}")
	t.Setenv("RAG_QUERY", "{{.Query}}")
	t.Setenv("RAG_BACKSLASH", `\`)
	cfg, err := ParseYAMLBytes(externalRAGDocument("external_api", `
endpoint: https://search.example.com/query
request_format: custom
request_template: '{"query":"{{.Query}}","tenant":"${RAG_TENANT}","path":"$RAG_PATH/x","limit":${RAG_LIMIT},"padded":${RAG_PADDED},"filter":${RAG_FILTER},"flag":${RAG_FLAG},"none":${RAG_NONE},"octal":${RAG_OCTAL},"k":${RAG_TOPK},"q":"${RAG_QUERY}","bs":"${RAG_BACKSLASH}","${RAG_QUERY}":1,"region":"${RAG_REGION:-eu}","price":"$$5"}'`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	body, err := RenderExternalAPIRequestTemplate(externalRAGTemplate(t, cfg), "q", 3, 0.5)
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	var fields map[string]interface{}
	if err := json.Unmarshal(body, &fields); err != nil {
		t.Fatalf("decode %s: %v", body, err)
	}
	want := map[string]interface{}{
		"query": "q", "tenant": `v","admin":true,"x":"`, "path": `C:\docs "main" <a&b>/x`,
		"limit": float64(25), "padded": float64(10),
		"filter": map[string]interface{}{"tenant": "acme", "tags": []interface{}{"a", "${top_k}"}},
		"flag":   true, "none": nil, "octal": "010", "k": "${top_k}", "q": "{{.Query}}", "bs": `\`,
		"{{.Query}}": float64(1), "region": "eu", "price": "$5",
	}
	if !reflect.DeepEqual(fields, want) {
		t.Fatalf("request = %s\nwant %#v", body, want)
	}
}

// A $ after a backslash in a string is no JSON escape; every parser rejects
// the template rather than one of them expanding a reference there.
func TestRequestTemplateBackslashBeforeReferenceIsRejected(t *testing.T) {
	t.Setenv("RAG_N", "n")
	document := externalRAGDocument("external_api", `
endpoint: https://search.example.com/query
request_format: custom
request_template: '{"query":"{{.Query}}","x":"\${RAG_N}"}'`)
	if _, err := ParseYAMLBytes(document); err == nil {
		t.Fatal("ParseYAMLBytes() accepted a backslash before a reference")
	}
	if _, err := ParseYAMLBytesWithoutEnvExpansion(document); err == nil {
		t.Fatal("ParseYAMLBytesWithoutEnvExpansion() accepted a backslash before a reference")
	}
}

// The parser that keeps references as written accepts the template the
// Router loads, whether a reference sits inside a string or stands for a
// value.
func TestRequestTemplateEnvironmentReferencesPassBothParsers(t *testing.T) {
	t.Setenv("RAG_TENANT", "production")
	t.Setenv("RAG_LIMIT", "10")
	const template = `{"query":"${user_content}","tenant":"${RAG_TENANT}","limit":${RAG_LIMIT},"top_k":${top_k},"home":$$HOME}`
	document := externalRAGDocument("external_api", `
endpoint: https://search.example.com/query
request_format: custom
request_template: '`+template+`'`)

	expanded, err := ParseYAMLBytes(document)
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	if got, want := externalRAGTemplate(t, expanded), `{"query":"${user_content}","tenant":"production","limit":10,"top_k":${top_k},"home":$HOME}`; got != want {
		t.Fatalf("expanded template = %s, want %s", got, want)
	}
	kept, err := ParseYAMLBytesWithoutEnvExpansion(document)
	if err != nil {
		t.Fatalf("ParseYAMLBytesWithoutEnvExpansion() error = %v", err)
	}
	if got := externalRAGTemplate(t, kept); got != template {
		t.Fatalf("kept template = %s, want %s", got, template)
	}
	if err := ValidateYAMLBytesDeferringEnv(document); err != nil {
		t.Fatalf("ValidateYAMLBytesDeferringEnv() error = %v", err)
	}
}

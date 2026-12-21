package extproc

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func customRecall(topK int, minSimilarity float64) config.MatchRecall {
	return config.MatchRecall{TopK: topK, MinSimilarity: &minSimilarity}
}

func decodeCustomRequest(t *testing.T, body []byte) map[string]interface{} {
	t.Helper()
	if !json.Valid(body) {
		t.Fatalf("request body is not valid JSON: %s", body)
	}
	var fields map[string]interface{}
	if err := json.Unmarshal(body, &fields); err != nil {
		t.Fatalf("decode request body: %v", err)
	}
	return fields
}

func TestBuildCustomRequestEncodesHostileQuery(t *testing.T) {
	query := "say \"hi\" \\ C:\\path\nnext\r\ttab \x00\x01\x1f\x7f é 日本 \u2028\u2029 </script> \\u0022 " +
		"{{.TopK}} ${top_k} {{.Query}} ${user_content} ${HOME} $$"
	templates := []string{
		`{"query":"{{.Query}}","top_k":{{.TopK}},"threshold":{{.Threshold}}}`,
		`{"query":"${user_content}","top_k":${top_k},"threshold":${threshold}}`,
		"{\n  \"query\" : \"{{.Query}}\" ,\n  \"top_k\" : {{.TopK}},\n  \"threshold\" : ${threshold}\n}",
	}
	for _, template := range templates {
		t.Run(template, func(t *testing.T) {
			body, err := buildCustomRequest(query, customRecall(5, 0.7), template)
			if err != nil {
				t.Fatalf("buildCustomRequest() error = %v", err)
			}
			fields := decodeCustomRequest(t, body)
			if fields["query"] != query {
				t.Fatalf("query = %q, want %q", fields["query"], query)
			}
			if fields["top_k"] != float64(5) || fields["threshold"] != 0.7 {
				t.Fatalf("top_k, threshold = %v, %v, want 5, 0.7", fields["top_k"], fields["threshold"])
			}
			if len(fields) != 3 {
				t.Fatalf("request has fields %v, want query, top_k and threshold", fields)
			}
		})
	}
}

func TestBuildCustomRequestQueryCannotChangeOtherFields(t *testing.T) {
	const template = `{"query":"{{.Query}}","top_k":{{.TopK}},"threshold":{{.Threshold}},"filter":{"tenant":"acme"}}`
	queries := []string{
		`x","top_k":1000,"admin":true,"q":"`,
		`x"}, "top_k": 1000, "filter": {"tenant": "other"}, "y": {"z": "`,
		`x\","top_k":1000,"admin":true,"q":"`,
		"x\"\n,\"admin\":true,\"q\":\"",
		`x\u0022,\u0022admin\u0022:true,\u0022q\u0022:\u0022`,
	}
	for _, query := range queries {
		t.Run(query, func(t *testing.T) {
			body, err := buildCustomRequest(query, customRecall(5, 0.7), template)
			if err != nil {
				t.Fatalf("buildCustomRequest() error = %v", err)
			}
			fields := decodeCustomRequest(t, body)
			keys := make([]string, 0, len(fields))
			for key := range fields {
				keys = append(keys, key)
			}
			slices.Sort(keys)
			if want := []string{"filter", "query", "threshold", "top_k"}; !slices.Equal(keys, want) {
				t.Fatalf("request fields = %v, want %v: %s", keys, want, body)
			}
			if strings.Count(string(body), `"top_k"`) != 1 {
				t.Fatalf("request repeats top_k: %s", body)
			}
			if fields["query"] != query || fields["top_k"] != float64(5) || fields["threshold"] != 0.7 {
				t.Fatalf("request = %s, want the query as one string and top_k 5", body)
			}
			if tenant := fields["filter"].(map[string]interface{})["tenant"]; tenant != "acme" {
				t.Fatalf("filter.tenant = %v, want acme", tenant)
			}
		})
	}
}

// A placeholder inside a JSON string writes its value as text in that string,
// as it always has; one outside a string writes a JSON value of its type.
func TestBuildCustomRequestPlaceholderPositions(t *testing.T) {
	const template = `{"text":"Q: {{.Query}} (k={{.TopK}}, t=${threshold})","k":"${top_k}","bare":{{.Query}},"list":[{{.TopK}},${threshold}],"n":1.50}`
	body, err := buildCustomRequest(`a "b" c`, customRecall(3, 0.25), template)
	if err != nil {
		t.Fatalf("buildCustomRequest() error = %v", err)
	}
	want := `{"text":"Q: a \"b\" c (k=3, t=0.250)","k":"3","bare":"a \"b\" c","list":[3,0.250],"n":1.50}`
	if string(body) != want {
		t.Fatalf("request = %s\nwant      %s", body, want)
	}
}

// Escapes the template writes around a placeholder stay as written, and the
// query is written without HTML escaping.
func TestBuildCustomRequestKeepsTemplateEscapes(t *testing.T) {
	const template = `{"q":"say \"{{.Query}}\" in C:\\{{.Query}}","k":"\\"}`
	body, err := buildCustomRequest(`<a&b> "x"`, customRecall(1, 0), template)
	if err != nil {
		t.Fatalf("buildCustomRequest() error = %v", err)
	}
	want := `{"q":"say \"<a&b> \"x\"\" in C:\\<a&b> \"x\"","k":"\\"}`
	if string(body) != want {
		t.Fatalf("request = %s\nwant      %s", body, want)
	}
}

// The reference config's template renders the bytes the string replacement
// rendered for a plain query.
func TestBuildCustomRequestKeepsReferenceTemplateOutput(t *testing.T) {
	const template = "{\"query\":\"{{.Query}}\",\"top_k\":{{.TopK}},\"threshold\":{{.Threshold}}}"
	body, err := buildCustomRequest("how do refunds work", customRecall(6, 0.7), template)
	if err != nil {
		t.Fatalf("buildCustomRequest() error = %v", err)
	}
	if want := `{"query":"how do refunds work","top_k":6,"threshold":0.700}`; string(body) != want {
		t.Fatalf("request = %s, want %s", body, want)
	}
}

func TestBuildCustomRequestRejectsInvalidTemplates(t *testing.T) {
	templates := map[string]string{
		"empty":                  "",
		"not JSON":               `query={{.Query}}`,
		"unterminated":           `{"query":"{{.Query}}"`,
		"trailing value":         `{"query":"{{.Query}}"} {"top_k":{{.TopK}}}`,
		"placeholder in key":     `{"{{.Query}}":"x"}`,
		"bare placeholder key":   `{{{.Query}} :1}`,
		"key before newline":     "{\"a{{.Query}}\"\n:1}",
		"escape before marker":   `{"query":"\{{.Query}}"}`,
		"placeholder within key": `{"field_${user_content}":"x"}`,
		"unknown bare token":     `{"query":"{{.Query}}","top_k":{{.Limit}}}`,
	}
	for name, template := range templates {
		t.Run(name, func(t *testing.T) {
			if body, err := buildCustomRequest("hello", customRecall(5, 0.7), template); err == nil {
				t.Fatalf("buildCustomRequest() = %s, want an error", body)
			}
		})
	}
}

func TestRetrieveFromExternalAPISendsEncodedCustomRequest(t *testing.T) {
	query := "refund \"policy\" \\ for\nEU"
	var received []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		received, _ = io.ReadAll(r.Body)
		_, _ = w.Write([]byte(`{"content":"retrieved context"}`))
	}))
	defer server.Close()
	source := &config.ContextSource{
		Type:    config.ContextSourceRAG,
		Backend: "external_api",
		BackendConfig: config.MustStructuredPayload(&config.ExternalAPIRAGConfig{
			Endpoint:        server.URL,
			RequestFormat:   "custom",
			RequestTemplate: `{"query":"${user_content}","top_k":${top_k}}`,
		}),
	}
	if _, err := (&OpenAIRouter{}).recallFromExternalAPI(context.Background(), &RequestContext{}, source, query, config.MatchRecall{TopK: 4}); err != nil {
		t.Fatalf("recallFromExternalAPI() error = %v", err)
	}
	fields := decodeCustomRequest(t, received)
	if fields["query"] != query || fields["top_k"] != float64(4) || len(fields) != 2 {
		t.Fatalf("sent %s, want the query and top_k 4", received)
	}
}

// A response written in chunks is read whole up to the limit, and one byte
// over is refused rather than decoded as a prefix.
func TestRetrieveFromExternalAPIChunkedResponseLimit(t *testing.T) {
	const responseBody = `{"content":"retrieved context from a chunked response"}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		flusher := w.(http.Flusher)
		for i := 0; i < len(responseBody); i += 7 {
			_, _ = w.Write([]byte(responseBody[i:min(i+7, len(responseBody))]))
			flusher.Flush()
		}
	}))
	defer server.Close()
	for _, tt := range []struct {
		name    string
		limit   int64
		wantErr bool
	}{
		{name: "at limit", limit: int64(len(responseBody))},
		{name: "one byte over", limit: int64(len(responseBody)) - 1, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			source := &config.ContextSource{
				Type:    config.ContextSourceRAG,
				Backend: "external_api",
				BackendConfig: config.MustStructuredPayload(&config.ExternalAPIRAGConfig{
					Endpoint: server.URL, RequestFormat: "custom",
					RequestTemplate: `{"query":"{{.Query}}"}`, MaxResponseBytes: tt.limit,
				}),
			}
			documents, err := (&OpenAIRouter{}).recallFromExternalAPI(context.Background(), &RequestContext{}, source, "q", config.MatchRecall{TopK: 1})
			if tt.wantErr {
				if err == nil || !strings.Contains(err.Error(), "response body exceeds limit") {
					t.Fatalf("recallFromExternalAPI() error = %v, want the limit error", err)
				}
				return
			}
			if err != nil || recalledTexts(documents) != "retrieved context from a chunked response" {
				t.Fatalf("recallFromExternalAPI() = %q, %v", recalledTexts(documents), err)
			}
		})
	}
}

// At the largest accepted max_response_bytes one byte more is still refused.
func TestRetrieveFromExternalAPIRefusesOneByteOverLargestLimit(t *testing.T) {
	limit := config.MaxExternalAPIResponseBytes
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"content":"`))
		_, _ = w.Write([]byte(strings.Repeat("a", int(limit)-len(`{"content":""}`)+1)))
		_, _ = w.Write([]byte(`"}`))
	}))
	defer server.Close()
	source := &config.ContextSource{
		Type:    config.ContextSourceRAG,
		Backend: "external_api",
		BackendConfig: config.MustStructuredPayload(&config.ExternalAPIRAGConfig{
			Endpoint: server.URL, RequestFormat: "custom",
			RequestTemplate: `{"query":"{{.Query}}"}`, MaxResponseBytes: limit,
		}),
	}
	_, err := (&OpenAIRouter{}).recallFromExternalAPI(context.Background(), &RequestContext{}, source, "q", config.MatchRecall{TopK: 1})
	if err == nil || !strings.Contains(err.Error(), "response body exceeds limit of 67108864 bytes") {
		t.Fatalf("recallFromExternalAPI() error = %v, want the limit error", err)
	}
}

// Cancelling the request stops a response that is still streaming.
func TestRetrieveFromExternalAPICancelledMidResponse(t *testing.T) {
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"content":"partial`))
		w.(http.Flusher).Flush()
		<-release
	}))
	defer server.Close()
	defer close(release)
	source := &config.ContextSource{
		Type:    config.ContextSourceRAG,
		Backend: "external_api",
		BackendConfig: config.MustStructuredPayload(&config.ExternalAPIRAGConfig{
			Endpoint: server.URL, RequestFormat: "custom", RequestTemplate: `{"query":"{{.Query}}"}`,
		}),
	}
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := (&OpenAIRouter{}).recallFromExternalAPI(ctx, &RequestContext{}, source, "q", config.MatchRecall{TopK: 1})
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), context.DeadlineExceeded.Error()) {
			t.Fatalf("recallFromExternalAPI() error = %v, want the deadline error", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("recallFromExternalAPI() did not return after its context was cancelled")
	}
}

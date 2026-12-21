package extproc

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const responsesMetadataRequest = `{"model":"public-model","input":"hello","max_output_tokens":64,"metadata":{"conversation":"c-1"}}`

// responsesMetadataDispatch prepares a Responses request with metadata as
// ingress does, which records it on the Router's response object, and encodes
// it for the backend.
func responsesMetadataDispatch(t *testing.T, backend llmprotocol.WireFormat) ([]byte, *RequestContext, error) {
	t.Helper()
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIResponsesV1, TargetFormat: backend,
		RequestID: "responses-metadata", TraceContext: t.Context(),
	}
	request, immediate := router.prepareProtocolRequest([]byte(responsesMetadataRequest), ctx)
	require.Nil(t, immediate)
	require.NotNil(t, request)
	require.NotNil(t, ctx.ResponseObjectState, "ingress keeps no response object for a Responses request")
	require.Equal(t, map[string]string{"conversation": "c-1"}, ctx.ResponseObjectState.Metadata)
	_, err := router.prepareModelInput(request, ctx)
	require.NoError(t, err)
	request.Model = "backend-model"
	request.Generation++
	body, err := router.encodeDispatchRequest(ctx)
	return body, ctx, err
}

// The Router keeps a Responses request's metadata on the response object it
// owns and repeats it to the client, so a Messages backend, which has no
// request metadata, receives the request without it.
func TestResponsesMetadataIsLeftOutForAMessagesBackend(t *testing.T) {
	body, ctx, err := responsesMetadataDispatch(t, llmprotocol.AnthropicMessagesV1)
	require.NoError(t, err, "a Responses request with metadata cannot be sent to a Messages backend")
	require.False(t, bytes.Contains(body, []byte(`"metadata"`)), "metadata reached the Messages backend: %s", body)
	require.Equal(t, map[string]string{"conversation": "c-1"}, ctx.ResponseObjectState.Metadata, "the response object lost the metadata")
	require.Contains(t, ctx.ProtocolDiagnostics, llmprotocol.Diagnostic{
		Source: llmprotocol.OpenAIResponsesV1, Target: llmprotocol.AnthropicMessagesV1, Field: "metadata",
		Action: llmprotocol.DiagnosticDropped, Reason: responseObjectMetadataReason,
	})
}

// Chat Completions and Responses backends carry request metadata, so they
// still receive it.
func TestResponsesMetadataReachesChatAndResponsesBackends(t *testing.T) {
	for _, backend := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		body, ctx, err := responsesMetadataDispatch(t, backend)
		require.NoError(t, err, backend)
		require.True(t, bytes.Contains(body, []byte(`"metadata":{"conversation":"c-1"}`)), "%s: %s", backend, body)
		for _, diagnostic := range ctx.ProtocolDiagnostics {
			require.NotEqual(t, "metadata", diagnostic.Field, backend)
		}
	}
}

// A Chat request's metadata has no Router-owned response object to keep it,
// so a Messages backend still refuses it.
func TestChatMetadataIsStillRefusedForAMessagesBackend(t *testing.T) {
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.AnthropicMessagesV1,
		RequestID: "chat-metadata", TraceContext: t.Context(),
	}
	body := []byte(`{"model":"public-model","messages":[{"role":"user","content":"hello"}],"max_tokens":64,"metadata":{"conversation":"c-1"}}`)
	request, immediate := router.prepareProtocolRequest(body, ctx)
	require.Nil(t, immediate)
	require.NotNil(t, request)
	request.Model = "backend-model"
	request.Generation++
	_, err := router.encodeDispatchRequest(ctx)
	require.ErrorContains(t, err, "request_metadata")
}

// Each guard stands alone: metadata stays on the request unless the source is
// Responses and the Router holds its response object.
func TestResponseObjectMetadataProjectionNeedsAResponsesSourceAndItsObject(t *testing.T) {
	request := llmprotocol.Request{Metadata: map[string]string{"conversation": "c-1"}}
	for name, ctx := range map[string]*RequestContext{
		"chat source with a response object": {
			SourceFormat: llmprotocol.OpenAIChatV1, ResponseObjectState: &ResponseObjectState{},
		},
		"responses source without a response object": {SourceFormat: llmprotocol.OpenAIResponsesV1},
	} {
		projected, diagnostics := (&OpenAIRouter{}).projectResponseObjectMetadata(ctx, request, llmprotocol.AnthropicMessagesV1)
		require.Equal(t, request.Metadata, projected.Metadata, name)
		require.Empty(t, diagnostics, name)
	}
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, ResponseObjectState: &ResponseObjectState{}}
	projected, diagnostics := (&OpenAIRouter{}).projectResponseObjectMetadata(ctx, request, llmprotocol.AnthropicMessagesV1)
	require.Nil(t, projected.Metadata)
	require.Len(t, diagnostics, 1)
}

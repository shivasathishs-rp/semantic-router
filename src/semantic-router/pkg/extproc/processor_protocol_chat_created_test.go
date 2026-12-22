package extproc

import (
	"bytes"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// chatCreatedContext is a Chat request served by backend.
func chatCreatedContext(t *testing.T, backend llmprotocol.WireFormat) *RequestContext {
	t.Helper()
	return &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: backend,
		RequestModel: "public-model", RequestID: "chat-created", TraceContext: t.Context(),
	}
}

// expectedChatCreated checks a Chat created: the backend's creation time (100
// in the stream fixtures, 1792418136 in the replies), or the Router's for a
// Messages backend, which reports none.
func expectedChatCreated(t *testing.T, backend llmprotocol.WireFormat, created, backendCreated int64, before time.Time) {
	t.Helper()
	if backend == llmprotocol.AnthropicMessagesV1 {
		require.GreaterOrEqual(t, created, before.Unix())
		require.LessOrEqual(t, created, time.Now().Unix())
		return
	}
	require.Equal(t, backendCreated, created)
}

// OpenAI's chat.completion.chunk requires created, the same on every chunk;
// Rust's async-openai (created: u32) refuses a chunk without it.
func TestChatCreatedOnCrossFormatStream(t *testing.T) {
	for _, backend := range []llmprotocol.WireFormat{llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1} {
		t.Run(string(backend), func(t *testing.T) {
			before := time.Now()
			ctx := chatCreatedContext(t, backend)
			require.NoError(t, (&OpenAIRouter{}).ensureSemanticResponseStream(ctx))
			wire := pushExtProcStreamFixture(t, ctx, extProcStreamFixture(backend))
			created := map[int64]int{}
			for _, frame := range bytes.Split(bytes.TrimSpace(wire.Bytes()), []byte("\n\n")) {
				payload := bytes.TrimPrefix(frame, []byte("data: "))
				if string(payload) == "[DONE]" {
					continue
				}
				var chunk struct {
					Object  string `json:"object"`
					Created *int64 `json:"created"`
				}
				require.NoError(t, json.Unmarshal(payload, &chunk), string(frame))
				require.Equal(t, "chat.completion.chunk", chunk.Object, string(payload))
				require.NotNil(t, chunk.Created, "chunk has no created: %s", payload)
				created[*chunk.Created]++
			}
			require.Len(t, created, 1, "every chunk carries one created: %s", wire.String())
			for value := range created {
				expectedChatCreated(t, backend, value, 100, before)
			}
		})
	}
}

func TestChatCreatedOnCrossFormatReply(t *testing.T) {
	replies := map[llmprotocol.WireFormat][]byte{
		llmprotocol.AnthropicMessagesV1: []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"provider-model","content":[{"type":"text","text":"It is noon"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":3}}`),
		llmprotocol.OpenAIResponsesV1:   []byte(`{"id":"resp_1","object":"response","created_at":1792418136,"model":"provider-model","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"It is noon","annotations":[]}]}],"usage":{"input_tokens":5,"input_tokens_details":{"cached_tokens":0},"output_tokens":3,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":8}}`),
	}
	for backend, reply := range replies {
		t.Run(string(backend), func(t *testing.T) {
			before := time.Now()
			ctx := chatCreatedContext(t, backend)
			response := (&OpenAIRouter{}).handleNonStreamingResponseBody(reply, ctx, 0, false)
			body := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			var object struct {
				Object  string `json:"object"`
				Created int64  `json:"created"`
			}
			require.NoError(t, json.Unmarshal(body, &object), string(body))
			require.Equal(t, "chat.completion", object.Object, string(body))
			expectedChatCreated(t, backend, object.Created, 1792418136, before)
		})
	}
}

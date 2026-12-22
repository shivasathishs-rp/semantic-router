package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// goldenChatCreated is the Chat created the golden tests pin for a backend
// that reports no creation time.
const goldenChatCreated = 1700000000

// pinChatCreatedClock fixes the clock a Chat stream reads when its backend
// reports no creation time.
func pinChatCreatedClock(t *testing.T, seconds int64) {
	t.Helper()
	previous := chatCreatedNow
	chatCreatedNow = func() time.Time { return time.Unix(seconds, 0) }
	t.Cleanup(func() { chatCreatedNow = previous })
}

// OpenAI's chat.completion.chunk requires created, the same on every chunk.
// Strict clients such as Rust's async-openai (created: u32, no default) fail to
// deserialize a chunk without it.
func TestChatStreamChunksCarryCreated(t *testing.T) {
	const routerTime = 1800000000
	pinChatCreatedClock(t, routerTime)
	ev := func(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }
	for _, test := range []struct {
		name     string
		source   llmprotocol.WireFormat
		upstream string
		want     int64
		carries  string // a member one chunk must hold
	}{
		{
			name:   "chat",
			source: llmprotocol.OpenAIChatV1,
			upstream: `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}` + "\n\n" +
				`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
				`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}` + "\n\n" +
				"data: [DONE]\n\n",
			want: 1700000000,
		},
		{
			name:   "messages text",
			source: llmprotocol.AnthropicMessagesV1,
			upstream: ev("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`) +
				ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`) +
				ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`) +
				ev("content_block_stop", `{"type":"content_block_stop","index":0}`) +
				ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}`) +
				ev("message_stop", `{"type":"message_stop"}`),
			want: routerTime,
		},
		{
			name: "messages tool call",
			// A call whose arguments arrive in content_block_start, with no
			// delta, goes out when the call completes.
			source: llmprotocol.AnthropicMessagesV1,
			upstream: ev("message_start", `{"type":"message_start","message":{"id":"msg_2","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`) +
				ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"lookup","input":{"q":"x"}}}`) +
				ev("content_block_stop", `{"type":"content_block_stop","index":0}`) +
				ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":2}}`) +
				ev("message_stop", `{"type":"message_stop"}`),
			want:    routerTime,
			carries: `"tool_calls":[`,
		},
		{
			name:   "responses",
			source: llmprotocol.OpenAIResponsesV1,
			upstream: ev("response.created", `{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","created_at":1700000000,"model":"m","status":"in_progress","output":[]}}`) +
				ev("response.output_item.added", `{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","status":"in_progress","content":[]}}`) +
				ev("response.content_part.added", `{"type":"response.content_part.added","sequence_number":2,"output_index":0,"item_id":"msg_1","content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}`) +
				ev("response.output_text.delta", `{"type":"response.output_text.delta","sequence_number":3,"output_index":0,"item_id":"msg_1","content_index":0,"delta":"hi"}`) +
				ev("response.output_text.done", `{"type":"response.output_text.done","sequence_number":4,"output_index":0,"item_id":"msg_1","content_index":0,"text":"hi"}`) +
				ev("response.content_part.done", `{"type":"response.content_part.done","sequence_number":5,"output_index":0,"item_id":"msg_1","content_index":0,"part":{"type":"output_text","text":"hi","annotations":[]}}`) +
				ev("response.output_item.done", `{"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi","annotations":[]}]}}`) +
				ev("response.completed", `{"type":"response.completed","sequence_number":7,"response":{"id":"resp_1","object":"response","created_at":1700000000,"model":"m","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi","annotations":[]}]}],"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":0},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`),
			want: 1700000000,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			stream, err := NewBuiltinEngine().NewStream(test.source, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
				Context: context.Background(), PublicModel: "m",
				Options: llmprotocol.StreamOptions{IncludeUsage: boolPointer(true)},
			})
			if err != nil {
				t.Fatal(err)
			}
			frames, _, _, err := stream.Push([]byte(test.upstream))
			if err != nil {
				t.Fatal(err)
			}
			final, _, _, err := stream.Finalize(nil)
			if err != nil {
				t.Fatal(err)
			}
			var chunks [][]byte
			for _, frame := range append(frames, final...) {
				payload := bytes.TrimSpace(bytes.TrimPrefix(bytes.TrimSpace(frame), []byte("data: ")))
				if string(payload) == "[DONE]" {
					continue
				}
				var chunk struct {
					Created *int64 `json:"created"`
				}
				if err := json.Unmarshal(payload, &chunk); err != nil {
					t.Fatalf("chunk is not JSON: %s", frame)
				}
				if chunk.Created == nil || *chunk.Created != test.want {
					t.Fatalf("chunk created is not %d: %s", test.want, payload)
				}
				chunks = append(chunks, payload)
			}
			if test.carries != "" && !bytes.Contains(bytes.Join(chunks, nil), []byte(test.carries)) {
				t.Fatalf("no chunk holds %s", test.carries)
			}
			// The finish and usage chunks come from their own encoders.
			if len(chunks) < 3 || !bytes.Contains(chunks[len(chunks)-2], []byte(`"finish_reason":"`)) ||
				!bytes.Contains(chunks[len(chunks)-1], []byte(`"usage":{`)) {
				t.Fatalf("stream lacks content, finish and usage chunks: %s", bytes.Join(chunks, []byte("\n")))
			}
		})
	}
}

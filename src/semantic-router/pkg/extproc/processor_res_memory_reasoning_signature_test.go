package extproc

import (
	"encoding/json"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// signedThinkingHistory is the history a Messages client with extended
// thinking, such as Claude Code, sends on its second turn. The assistant turn
// holds signed thinking, then redacted thinking alone in its own message, then
// redacted thinking beside text and a tool call.
func signedThinkingHistory(t *testing.T) []llmprotocol.Message {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(`{
		"model": "claude",
		"max_tokens": 1024,
		"messages": [
			{"role": "user", "content": "My favourite editor is Helix."},
			{"role": "assistant", "content": [
				{"type": "thinking", "thinking": "The user states a preference.", "signature": "sig-abc"},
				{"type": "text", "text": "Noted, Helix it is."}
			]},
			{"role": "user", "content": "And my shell?"},
			{"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque-xyz"}]},
			{"role": "user", "content": "Check my config."},
			{"role": "assistant", "content": [
				{"type": "redacted_thinking", "data": "opaque-uvw"},
				{"type": "text", "text": "Reading it."},
				{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "config.toml"}}
			]},
			{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "editor = helix"}]},
			{"role": "user", "content": "Which editor do I use?"}
		]
	}`))
	require.NoError(t, err)
	return historyBeforeCurrentTurn(request.Messages)
}

func TestMemoryHistoryForExtractorDropsSignedAndRedactedThinking(t *testing.T) {
	history := signedThinkingHistory(t)
	counter := metrics.TranslationLossyTotal.WithLabelValues(
		normalizeProtocol(""), normalizeProtocol(string(llmprotocol.OpenAIChatV1)), "dropped", memoryHistoryReasoningDropped)
	before := testutil.ToFloat64(counter)

	// No lossy field is accepted: nothing reaches a client or a signing model.
	messages, err := memoryHistoryForExtractor(nil, nil, history)
	require.NoError(t, err)
	encoded, err := json.Marshal(messages)
	require.NoError(t, err)
	assert.JSONEq(t, `[
		{"role": "user", "content": "My favourite editor is Helix."},
		{"role": "assistant", "content": "Noted, Helix it is."},
		{"role": "user", "content": "And my shell?"},
		{"role": "user", "content": "Check my config."},
		{"role": "assistant", "content": "Reading it.", "tool_calls": [
			{"id": "toolu_1", "type": "function", "function": {"name": "Read", "arguments": "{\"path\": \"config.toml\"}"}}
		]},
		{"role": "tool", "tool_call_id": "toolu_1", "content": "editor = helix"}
	]`, string(encoded))
	assert.Equal(t, 1.0, testutil.ToFloat64(counter)-before, "one dropped diagnostic per history")
	assert.Equal(t, "sig-abc", history[1].Content[0].Signature, "the caller's history is not edited")
	assert.Equal(t, llmprotocol.ReasoningScopeRedacted, history[3].Content[0].Reasoning, "the caller's history is not edited")
}

func TestMemoryHistoryForExtractorAcceptsOnlyRedactedThinking(t *testing.T) {
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(`{
		"model": "claude",
		"max_tokens": 1024,
		"messages": [
			{"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque-xyz"}]},
			{"role": "user", "content": "next"}
		]
	}`))
	require.NoError(t, err)

	messages, err := memoryHistoryForExtractor(nil, nil, historyBeforeCurrentTurn(request.Messages))
	require.NoError(t, err)
	assert.Empty(t, messages)
}

func TestMemoryPersistenceJobStoresSignedThinkingHistory(t *testing.T) {
	outcome, err := memoryPersistenceJob{
		userID:            "user",
		userMessage:       "Which editor do I use?",
		assistantResponse: "Helix.",
		history:           signedThinkingHistory(t),
	}.run(t.Context())
	require.NoError(t, err)
	// A nil extractor stores nothing, so reaching it reports no_write
	// rather than history_encode_error.
	assert.Equal(t, "no_write", outcome.Reason)
}

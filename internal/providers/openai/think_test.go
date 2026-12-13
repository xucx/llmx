package openai

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/xucx/llmx/internal/utils"
	"github.com/xucx/llmx/types"
)

func TestReasoningLevelRequest(t *testing.T) {
	nested := map[string]any{"enable_thinking": false}
	args := &types.ProviderThinkArgs{Levels: []types.ProviderThinkLevel{
		{From: utils.Ptr(0), Params: map[string]any{"chat_template_kwargs": nested}},
		{From: utils.Ptr(1), Params: map[string]any{"reasoning_effort": "low"}},
		{From: utils.Ptr(4), Params: map[string]any{"thinking_budget": 4096}},
		{From: utils.Ptr(10), Params: map[string]any{}},
	}}
	provider, err := NewOpenaiProvider(types.ProviderWithThinkArgs(args))
	if err != nil {
		t.Fatal(err)
	}
	nested["enable_thinking"] = true
	for _, tc := range []struct {
		level *int
		want  string
	}{
		{nil, `{}`},
		{utils.Ptr(0), `{"chat_template_kwargs":{"enable_thinking":false}}`},
		{utils.Ptr(1), `{"reasoning_effort":"low"}`},
		{utils.Ptr(3), `{"reasoning_effort":"low"}`},
		{utils.Ptr(4), `{"thinking_budget":4096}`},
		{utils.Ptr(9), `{"thinking_budget":4096}`},
		{utils.Ptr(10), `{}`},
	} {
		req, err := provider.(*OpenaiProvider).toCompletion("", nil, &types.CompletionOptions{ReasoningLevel: tc.level})
		if err != nil {
			t.Fatal(err)
		}
		data, err := json.Marshal(req)
		if err != nil || string(data) != tc.want {
			t.Errorf("got %s (%v), want %s", data, err, tc.want)
		}
	}
}

func TestReasoningOffRequiresItsOwnLevel(t *testing.T) {
	args := &types.ProviderThinkArgs{Levels: []types.ProviderThinkLevel{{From: utils.Ptr(1), Params: map[string]any{}}}}
	provider, err := NewOpenaiProvider(types.ProviderWithThinkArgs(args))
	if err != nil {
		t.Fatal(err)
	}
	for _, level := range []int{-1, 0, 11} {
		_, err = provider.(*OpenaiProvider).toCompletion("m", nil, &types.CompletionOptions{ReasoningLevel: &level})
		if !errors.Is(err, types.ErrUnsupported) {
			t.Errorf("level %d: got %v, want unsupported", level, err)
		}
	}
	for _, tc := range []struct{ url, want string }{
		{DefaultBaseUrl, `{"reasoning_effort":"medium"}`},
		{"http://localhost/v1", `{}`},
	} {
		provider, err := NewOpenaiProvider(types.ProviderWithURL(tc.url))
		if err != nil {
			t.Fatal(err)
		}
		req, err := provider.(*OpenaiProvider).toCompletion("", nil, &types.CompletionOptions{ReasoningLevel: utils.Ptr(6)})
		if err != nil {
			t.Fatal(err)
		}
		got, err := json.Marshal(req)
		if err != nil || string(got) != tc.want {
			t.Errorf("unconfigured %s: got %s (%v), want %s", tc.url, got, err, tc.want)
		}
	}
}

func TestInvalidThinkLevels(t *testing.T) {
	for _, input := range []string{
		`{}`, `{"levels":[]}`, `{"levels":[{"from":0,"params":{}}]}`,
		`{"levels":[{"params":{}},{"from":1,"params":{}}]}`,
		`{"levels":[{"from":1}]}`,
		`{"levels":[{"from":1,"params":{}},{"from":1,"params":{}}]}`,
		`{"levels":[{"from":1,"params":{}},{"from":0,"params":{}}]}`,
		`{"levels":[{"from":1,"params":{}},{"from":11,"params":{}}]}`,
		`{"levels":[{"from":1,"params":{"messages":[]}}]}`,
	} {
		var args types.ProviderThinkArgs
		if err := json.Unmarshal([]byte(input), &args); err != nil {
			t.Fatal(err)
		}
		if _, err := NewOpenaiProvider(types.ProviderWithThinkArgs(&args)); err == nil {
			t.Errorf("accepted invalid config %s", input)
		}
	}
}

package llmx

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func TestToolExtraFields(t *testing.T) {
	call := ToolCall{ID: "1", Name: "example"}
	for _, err := range []error{nil, errors.New("failed")} {
		private := []any{"host-only"}
		out := &Output{Value: "visible", ExtraFields: map[string]any{"custom": map[string]any{"items": private}}}
		events, execErr := ToolOutcome(call, out, err, false)
		if execErr != nil || len(events) != 1 {
			t.Fatal(events, execErr)
		}
		private[0] = "changed"
		clone := events[0].Clone()
		clone.ToolResult.ExtraFields["custom"].(map[string]any)["items"].([]any)[0] = "changed"
		data, e := json.Marshal(events[0])
		if e != nil || !strings.Contains(string(data), "host-only") {
			t.Fatal(string(data), e)
		}
		var result Event
		if e = json.Unmarshal(data, &result); e != nil || result.ToolResult.ExtraFields["custom"] == nil {
			t.Fatal(e, result)
		}
		if (err != nil) != (result.ToolResult.Error != "") {
			t.Fatal(result.ToolResult)
		}
		input := NewInputEvent(NewUserInput(InputQueue, "go"))
		reply := NewReplyEvent(&Reply{BaseSeq: 1, ToolCalls: []ToolCall{call}})
		input.Seq, reply.Seq, result.Seq = 1, 2, 3
		body, e := json.Marshal(BuildMessages(Fold([]*Event{input, reply, &result})))
		want := "visible"
		if err != nil {
			want = err.Error()
		}
		if e != nil || strings.Contains(string(body), "host-only") || !strings.Contains(string(body), want) {
			t.Fatalf("messages: %s (%v)", body, e)
		}
	}
}

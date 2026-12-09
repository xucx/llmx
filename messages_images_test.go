package llmx

import (
	"testing"

	"github.com/xucx/llmx/types"
)

func TestBuildMessagesShowsToolImagesInUserMessage(t *testing.T) {
	events := []*Event{
		NewInputEvent(NewUserInput(InputQueue, "look")),
		{ID: "r1", Reply: &Reply{BaseSeq: 1, ToolCalls: []ToolCall{{ID: "c1", Name: "shot"}}}},
		NewToolResultEvent(&ToolResult{CallID: "c1", Name: "shot", Value: "ok", Images: []string{"data:image/jpeg;base64,AAAA"}}),
	}
	messages := BuildMessages(Fold(events))
	if len(messages) != 4 {
		t.Fatalf("want 4 messages, got %d", len(messages))
	}
	images := messages[3]
	if images.Role != types.MessageRoleUser || images.ID != ToolResultID("c1")+ImagesMessageSuffix {
		t.Fatalf("unexpected images message %+v", images)
	}
	if len(images.Parts) != 2 || images.Parts[1].ImageURL == nil || images.Parts[1].ImageURL.URL != "data:image/jpeg;base64,AAAA" {
		t.Fatalf("unexpected parts %+v", images.Parts)
	}
	// A failed call shows no images.
	failed := BuildMessages(Fold([]*Event{events[0], events[1],
		NewToolResultEvent(&ToolResult{CallID: "c1", Error: "boom", Images: []string{"data:image/png;base64,BB"}})}))
	if len(failed) != 3 {
		t.Fatalf("failed call must not add an images message, got %d", len(failed))
	}
}

// The results of parallel tool calls must stay together: providers reject
// anything between an assistant's tool calls and the last of their results.
func TestBuildMessagesKeepsParallelToolResultsTogether(t *testing.T) {
	events := []*Event{
		{ID: "u1", Input: NewUserInput(InputQueue, "look")},
		{ID: "r1", Reply: &Reply{BaseSeq: 1, ToolCalls: []ToolCall{{ID: "c1", Name: "shot"}, {ID: "c2", Name: "list"}, {ID: "c3", Name: "shot"}}}},
		NewToolResultEvent(&ToolResult{CallID: "c1", Name: "shot", Value: "ok", Images: []string{"data:image/jpeg;base64,AAAA"}}),
		// An event that renders no message does not end the run of results.
		NewPatchEvent(map[string]string{"k": "v"}, false),
		NewToolResultEvent(&ToolResult{CallID: "c2", Name: "list", Value: "[]"}),
		NewToolResultEvent(&ToolResult{CallID: "c3", Name: "shot", Value: "ok", Images: []string{"data:image/jpeg;base64,BBBB"}}),
		{ID: "r2", Reply: &Reply{BaseSeq: 6, ToolCalls: []ToolCall{{ID: "c4", Name: "shot"}}}},
		NewToolResultEvent(&ToolResult{CallID: "c4", Name: "shot", Value: "ok", Images: []string{"data:image/jpeg;base64,CCCC"}}),
	}
	messages := BuildMessages(Fold(events))
	got := make([]string, len(messages))
	for i, message := range messages {
		got[i] = message.ID
	}
	want := []string{
		"u1", "r1",
		ToolResultID("c1"), ToolResultID("c2"), ToolResultID("c3"),
		// Images follow the whole run, in the order of their results.
		ToolResultID("c1") + ImagesMessageSuffix, ToolResultID("c3") + ImagesMessageSuffix,
		"r2",
		ToolResultID("c4"), ToolResultID("c4") + ImagesMessageSuffix,
	}
	if len(got) != len(want) {
		t.Fatalf("messages = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("messages = %v, want %v", got, want)
		}
	}
	for _, index := range []int{5, 6, 9} {
		if message := messages[index]; message.Role != types.MessageRoleUser || len(message.Parts) != 2 || message.Parts[1].ImageURL == nil {
			t.Fatalf("message %d is not an images message: %+v", index, message)
		}
	}
	if url := messages[6].Parts[1].ImageURL.URL; url != "data:image/jpeg;base64,BBBB" {
		t.Fatalf("images must stay with their own result, got %q", url)
	}
}

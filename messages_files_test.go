package llmx

import (
	"strings"
	"testing"

	"github.com/xucx/llmx/types"
)

func TestFileReferenceInputPlansModelAndRendersAttachedTag(t *testing.T) {
	input := &Input{
		Mode: InputQueue,
		Content: []Content{
			{
				File: &File{
					Name:     "季度财报.pdf",
					URI:      "userfile:42?v=2",
					MIMEType: "application/pdf",
					Size:     12345,
					Meta:     map[string]string{"path": "reports/季度财报.pdf", "file_id": "42"},
				},
			},
			{
				Instruction: map[string]string{"system-reminder": "now"},
			},
		},
	}
	if !input.HasContent() {
		t.Fatal("file-only input must report HasContent")
	}
	if got := input.Text(); got != "" {
		t.Fatalf("Input.Text() = %q, want empty", got)
	}

	event := NewInputEvent(input)
	if err := event.Validate(); err != nil {
		t.Fatalf("Validate() error = %v", err)
	}
	// Mutating caller input after NewInputEvent must not leak into the event.
	input.Content[0].File.Name = "mutated.pdf"
	input.Content[0].File.Meta["path"] = "mutated"

	state := Fold(numbered(event))
	effects := Plan(state, testAgent)
	if len(effects) != 1 || effects[0].CallModel == nil {
		t.Fatalf("Plan() effects = %+v, want CallModel", effects)
	}

	messages := effects[0].CallModel.Messages
	if len(messages) != 1 {
		t.Fatalf("len(messages) = %d, want 1", len(messages))
	}
	if err := types.ValidateMessages(messages); err != nil {
		t.Fatalf("ValidateMessages() error = %v", err)
	}
	if got := messages[0].Text(); got != "" {
		t.Fatalf("Message.Text() = %q, want empty", got)
	}
	rendered := messages[0].Parts[0].Text.TextWithInstruction()
	want := `<attached-file>name="季度财报.pdf" uri="userfile:42?v=2" mime_type="application/pdf" size=12345 file_id="42" path="reports/季度财报.pdf"</attached-file>`
	if !strings.Contains(rendered, want) {
		t.Fatalf("rendered = %q, want substring %q", rendered, want)
	}
}

func TestInlineFileInputRendersMessageFilePart(t *testing.T) {
	event := NewInputEvent(&Input{
		Mode: InputQueue,
		Content: []Content{
			{File: &File{Name: "spec.pdf", MIMEType: "application/pdf", Data: "JVBERi0="}},
			{Text: "summarize this"},
		},
	})
	if err := event.Validate(); err != nil {
		t.Fatalf("Validate() error = %v", err)
	}
	messages := BuildMessages(Fold(numbered(event)))
	if len(messages) != 1 || len(messages[0].Parts) != 2 {
		t.Fatalf("unexpected messages: %+v", messages)
	}
	if err := types.ValidateMessages(messages); err != nil {
		t.Fatalf("ValidateMessages() error = %v", err)
	}
	if got := messages[0].Parts[0].File; got == nil || got.Name != "spec.pdf" || got.MIMEType != "application/pdf" || got.Data != "JVBERi0=" {
		t.Fatalf("unexpected file part: %+v", got)
	}
	if got := messages[0].Text(); got != "summarize this" {
		t.Fatalf("Message.Text() = %q, want summarize this", got)
	}
}

func TestWithoutImagesStripsInlineImageFile(t *testing.T) {
	msg := &types.Message{
		Role: types.MessageRoleUser,
		Parts: []*types.MessagePart{
			{File: &types.MessageFile{Name: "pic.png", MIMEType: "image/png", Data: "AA=="}},
			{File: &types.MessageFile{Name: "doc.pdf", MIMEType: "application/pdf", Data: "BB=="}},
		},
	}
	out := withoutImages([]*types.Message{msg})
	if out[0].Parts[0].File != nil || out[0].Parts[0].Text == nil || out[0].Parts[0].Text.Text != ImageOmittedNote {
		t.Fatalf("inline image file was not replaced: %+v", out[0].Parts[0])
	}
	if out[0].Parts[1].File == nil || out[0].Parts[1].File.Name != "doc.pdf" {
		t.Fatalf("non-image file was altered: %+v", out[0].Parts[1])
	}
}

func TestContentFileValidation(t *testing.T) {
	cases := []struct {
		name    string
		content Content
	}{
		{name: "empty file", content: Content{File: &File{}}},
		{name: "negative size", content: Content{File: &File{URI: "userfile:1", Size: -1}}},
		{name: "inline without mime", content: Content{File: &File{Name: "a.bin", Data: "AA=="}}},
		{name: "empty meta key", content: Content{File: &File{URI: "userfile:1", Meta: map[string]string{"": "v"}}}},
		{name: "text and file together", content: Content{Text: "hi", File: &File{URI: "userfile:1"}}},
	}
	for _, tc := range cases {
		in := &Input{Mode: InputQueue, Content: []Content{tc.content}}
		if err := in.Validate(); err == nil {
			t.Errorf("%s: expected validation error", tc.name)
		}
	}
}

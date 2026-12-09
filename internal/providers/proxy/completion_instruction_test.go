package proxy

import (
	"testing"

	"github.com/xucx/llmx/types"
)

// Instruction tags reach the model behind the proxy as part of the text.
func TestTextInstructionCrossesProxy(t *testing.T) {
	text := &types.MessageText{Text: "summarize it"}
	text.AddInstruction("attached-file", "report.pdf")
	for _, role := range []types.MessageRole{types.MessageRoleSystem, types.MessageRoleUser} {
		wire, err := FromMessage(&types.Message{ID: "m1", Role: role, Parts: []*types.MessagePart{{Text: text}}})
		if err != nil {
			t.Fatal(err)
		}
		got, err := ToMessage(wire)
		if err != nil {
			t.Fatal(err)
		}
		if want := "summarize it\n<attached-file>report.pdf</attached-file>\n"; got.Text() != want {
			t.Fatalf("%s text = %q, want %q", role, got.Text(), want)
		}
	}

	// A reply is passed on as written, the way providers send it.
	wire, err := FromMessage(&types.Message{ID: "r1", Role: types.MessageRoleAssistant, Parts: []*types.MessagePart{{Text: text}}})
	if err != nil {
		t.Fatal(err)
	}
	if got := wire.Contents[0].GetText().Text; got != "summarize it" {
		t.Fatalf("assistant text = %q", got)
	}
}

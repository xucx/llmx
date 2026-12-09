package proxy

import (
	"testing"

	apiv1 "github.com/xucx/llmx/api/v1"
	"github.com/xucx/llmx/types"
	"google.golang.org/protobuf/proto"
)

func TestToolSignatureRoundTrip(t *testing.T) {
	call := &types.MessageToolCall{
		ID: "c1", Type: types.ToolTypeFunction, Name: "lookup", Arguments: "{}",
		ThoughtSignature: "/wCAAA==",
	}
	message := &types.Message{
		Role: types.MessageRoleAssistant, Parts: []*types.MessagePart{{ToolCall: call}},
	}
	wire, err := FromMessage(message)
	if err != nil {
		t.Fatal(err)
	}
	data, err := proto.Marshal(wire)
	if err != nil {
		t.Fatal(err)
	}
	var decoded apiv1.ChatMessage
	if err := proto.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	got, err := ToMessage(&decoded)
	if err != nil {
		t.Fatal(err)
	}
	if calls := got.ToolCalls(); len(calls) != 1 || *calls[0] != *call {
		t.Fatalf("tool call changed in transit: %+v", calls)
	}
}

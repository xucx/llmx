package proxy

import (
	"reflect"
	"testing"

	apiv1 "github.com/xucx/llmx/api/v1"
	"github.com/xucx/llmx/types"
	"google.golang.org/protobuf/proto"
)

// Images cross the proxy unchanged, whichever way the message carries them.
func TestImagePartsRoundTrip(t *testing.T) {
	message := &types.Message{ID: "u1", Role: types.MessageRoleUser, Parts: []*types.MessagePart{
		{Text: &types.MessageText{Text: "what is in these"}},
		{ImageURL: &types.MessageImageURL{URL: "data:image/png;base64,iVBORw0KGgo=", Detail: "high", Format: "png"}},
		{File: &types.MessageFile{MIMEType: "image/jpeg", Name: "photo.jpg", Data: "/9j/4AAQ"}},
	}}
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
	if !reflect.DeepEqual(got, message) {
		t.Fatalf("message changed in transit:\n got %+v\nwant %+v", got.Parts, message.Parts)
	}
}

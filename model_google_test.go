package llmx

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/genai"
)

func TestGeminiToolSignatureReplay(t *testing.T) {
	for _, mode := range []string{"sync", "stream"} {
		t.Run(mode, func(t *testing.T) {
			const signature = "/wCAAA=="
			parts := []string{
				`{"text":"Checking"}`,
				`{"functionCall":{"id":"c1","name":"first","args":{}},"thoughtSignature":"` + signature + `"}`,
				`{"functionCall":{"id":"c2","name":"second","args":{}}}`,
			}
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct{ Contents []genai.Content }
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
					http.Error(w, "bad JSON", 400)
					return
				}
				responseParts := parts
				if len(request.Contents) > 1 {
					replayed := request.Contents[1].Parts
					if len(replayed) != 3 || replayed[0].Text != "Checking" ||
						replayed[1].FunctionCall == nil || replayed[1].FunctionCall.Name != "first" ||
						replayed[2].FunctionCall == nil || replayed[2].FunctionCall.Name != "second" {
						t.Errorf("unexpected replayed parts: %+v", replayed)
					} else if base64.StdEncoding.EncodeToString(replayed[1].ThoughtSignature) != signature ||
						len(replayed[0].ThoughtSignature) != 0 || len(replayed[2].ThoughtSignature) != 0 {
						t.Error("signature must be replayed unchanged on the first function call only")
					}
					responseParts = []string{`{"text":"done"}`}
				}
				const response = `{"candidates":[{"content":{"role":"model","parts":[%s]}}]}`
				if mode == "stream" {
					w.Header().Set("Content-Type", "text/event-stream")
					for _, part := range responseParts {
						fmt.Fprintf(w, "data: "+response+"\n\n", part)
					}
				} else {
					w.Header().Set("Content-Type", "application/json")
					fmt.Fprintf(w, response, strings.Join(responseParts, ","))
				}
			}))
			defer server.Close()
			t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
			models := NewModels()
			_, err := models.AddProvider(ProviderConfig{Name: "gemini", Provider: ProviderGoogle, Url: server.URL, Sk: "test"})
			if err != nil {
				t.Fatal(err)
			}
			var opts []ModelOption
			if mode == "stream" {
				opts = append(opts, WithDeltaSink(func(context.Context, *Delta) {}))
			}
			executor := ModelExecutor(models, opts...)
			state := &State{Admitted: []*Event{NewInputEvent(NewUserInput("", "Run both tools"))}}
			call := func() *Event {
				t.Helper()
				events, err := executor.Exec(t.Context(), state, &Effect{CallModel: &EffectCallModel{
					Model: "gemini/test", Messages: BuildMessages(state),
					Tools: []ToolSpec{{Name: "first"}, {Name: "second"}},
				}})
				if err != nil {
					t.Fatal(err)
				}
				return events[0]
			}
			reply := call()
			if len(reply.Reply.ToolCalls) != 2 {
				t.Fatalf("expected two tool calls, got %+v", reply.Reply)
			}
			state.Admitted = append(state.Admitted, reply)
			for _, tool := range reply.Reply.ToolCalls {
				state.Admitted = append(state.Admitted, NewToolResultEvent(&ToolResult{CallID: tool.ID, Name: tool.Name, Value: "ok"}))
			}
			if next := call(); next.Reply.Text != "done" {
				t.Fatalf("unexpected follow-up reply: %+v", next.Reply)
			}
		})
	}
}

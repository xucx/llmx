package v1

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/labstack/echo/v4"
	"github.com/xucx/llmx"
)

// The array form of content (text, pictures, files) reaches the upstream
// model; clients send it even for plain text.
func TestOpenaiCompletionAcceptsContentParts(t *testing.T) {
	var upstream struct{ Messages []json.RawMessage }
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(body, &upstream); err != nil {
			t.Errorf("upstream request: %v: %s", err, body)
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"c1","model":"test","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"a cat"}}]}`)
	}))
	defer server.Close()
	models := llmx.NewModels()
	if _, err := models.AddProvider(llmx.ProviderConfig{Name: "up", Provider: llmx.ProviderOpenAI, Url: server.URL, Sk: "test"}); err != nil {
		t.Fatal(err)
	}
	service := NewApiService(models)

	post := func(body string) *httptest.ResponseRecorder {
		t.Helper()
		request := httptest.NewRequest(http.MethodPost, "/api/v1/openai/completions", strings.NewReader(body))
		request.Header.Set(echo.HeaderContentType, echo.MIMEApplicationJSON)
		recorder := httptest.NewRecorder()
		server := echo.New()
		if err := service.OpenaiCompletion(server.NewContext(request, recorder)); err != nil {
			server.HTTPErrorHandler(err, server.NewContext(request, recorder))
		}
		return recorder
	}

	response := post(`{"model":"up/test","messages":[
		{"role":"system","content":[{"type":"text","text":"be "},{"type":"text","text":"brief"}]},
		{"role":"user","content":[
			{"type":"text","text":"what is this"},
			{"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","detail":"low"}},
			{"type":"file","file":{"filename":"doc.pdf","file_data":"data:application/pdf;base64,AA=="}}
		]},
		{"role":"assistant","content":"a cat"},
		{"role":"user","content":"sure?"}
	]}`)
	if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), `"content":"a cat"`) {
		t.Fatalf("status %d: %s", response.Code, response.Body)
	}
	want := []string{
		`{"role":"system","content":"be brief"}`,
		`{"role":"user","content":[` +
			`{"type":"text","text":"what is this"},` +
			`{"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","detail":"low"}},` +
			`{"type":"file","file":{"filename":"doc.pdf","file_data":"data:application/pdf;base64,AA=="}}]}`,
		`{"role":"assistant","content":"a cat"}`,
		`{"role":"user","content":"sure?"}`,
	}
	if len(upstream.Messages) != len(want) {
		t.Fatalf("upstream got %d messages: %s", len(upstream.Messages), upstream.Messages)
	}
	for i, message := range upstream.Messages {
		if string(message) != want[i] {
			t.Fatalf("upstream message %d = %s, want %s", i, message, want[i])
		}
	}

	// What cannot be passed on is refused, not dropped.
	for name, content := range map[string]string{
		"picture outside a user message": `{"role":"system","content":[{"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}]}`,
		"file by reference":              `{"role":"user","content":[{"type":"file","file":{"file_id":"file-1"}}]}`,
		"unknown part":                   `{"role":"user","content":[{"type":"input_audio"}]}`,
	} {
		if response := post(`{"model":"up/test","messages":[` + content + `]}`); response.Code != http.StatusBadRequest {
			t.Fatalf("%s: status %d: %s", name, response.Code, response.Body)
		}
	}
}

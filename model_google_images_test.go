package llmx

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/xucx/llmx/types"
	"google.golang.org/genai"
)

// Images reach Gemini as inline data, whichever way the message carries them.
func TestGeminiImageInput(t *testing.T) {
	pixels := []byte("\x89PNG not really a picture")
	encoded := base64.StdEncoding.EncodeToString(pixels)

	var parts []*genai.Part
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct{ Contents []genai.Content }
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
			http.Error(w, "bad JSON", 400)
			return
		}
		if len(request.Contents) == 1 {
			parts = request.Contents[0].Parts
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"a cat"}]}}]}`)
	}))
	defer server.Close()
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
	models := NewModels()
	if _, err := models.AddProvider(ProviderConfig{Name: "gemini", Provider: ProviderGoogle, Url: server.URL, Sk: "test"}); err != nil {
		t.Fatal(err)
	}

	message := &types.Message{ID: "u1", Role: types.MessageRoleUser, Parts: []*types.MessagePart{
		{Text: &types.MessageText{Text: "what is in these"}},
		// What a tool returned (ToolResult.Images) arrives as a data URL.
		{ImageURL: &types.MessageImageURL{URL: "data:image/png;base64," + encoded}},
		// A named file: the Gemini API refuses a name on inline data.
		{File: &types.MessageFile{MIMEType: "image/jpeg", Name: "photo.jpg", Data: encoded}},
		// A remote image stays a reference.
		{ImageURL: &types.MessageImageURL{URL: "https://example.com/cat.png"}},
	}}
	completion, err := models.Completion(t.Context(), "gemini/test", []*types.Message{message})
	if err != nil {
		t.Fatal(err)
	}
	if completion.Message.Text() != "a cat" {
		t.Fatalf("unexpected reply %q", completion.Message.Text())
	}

	if len(parts) != 4 || parts[0].Text != "what is in these" {
		t.Fatalf("unexpected parts: %+v", parts)
	}
	for index, mimeType := range map[int]string{1: "image/png", 2: "image/jpeg"} {
		blob := parts[index].InlineData
		if blob == nil || parts[index].FileData != nil {
			t.Fatalf("part %d must be inline data: %+v", index, parts[index])
		}
		if blob.MIMEType != mimeType || string(blob.Data) != string(pixels) || blob.DisplayName != "" {
			t.Fatalf("part %d = %q %q name=%q", index, blob.MIMEType, blob.Data, blob.DisplayName)
		}
	}
	if file := parts[3].FileData; file == nil || file.FileURI != "https://example.com/cat.png" || parts[3].InlineData != nil {
		t.Fatalf("remote image must stay a file reference: %+v", parts[3])
	}

	// A data URL that cannot be decoded fails the call instead of reaching the model as garbage.
	broken := &types.Message{ID: "u2", Role: types.MessageRoleUser, Parts: []*types.MessagePart{
		{ImageURL: &types.MessageImageURL{URL: "data:image/png;base64,***"}},
	}}
	if _, err := models.Completion(t.Context(), "gemini/test", []*types.Message{broken}); err == nil {
		t.Fatal("expected an undecodable data URL to fail")
	}
}

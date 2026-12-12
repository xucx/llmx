package compress

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/xucx/llmx"
	"github.com/xucx/llmx/types"
)

// exchange is one completion the provider was asked for.
type exchange struct {
	messages []*types.Message
	streamed bool
}

// summarized returns the history of a summary call: its messages without the
// closing request.
func (e exchange) summarized() []*types.Message { return e.messages[:len(e.messages)-1] }

type testProvider struct {
	types.ProviderNop
	complete func(exchange) (*types.Completion, error)
}

func (p testProvider) Completion(
	_ context.Context,
	_ string,
	messages []*types.Message,
	options ...types.CompletionOption,
) (*types.Completion, error) {
	opts := types.ApplyCompletionOptions(&types.CompletionOptions{}, options...)
	return p.complete(exchange{
		messages: messages,
		streamed: opts.StreamingFunc != nil || opts.StreamingAccFunc != nil,
	})
}

// modelScript plays the model: it records the summary calls and the model calls
// apart, and answers them with summarize and answer. By default a summary is
// a snapshot and an answer is "done" with a small context size.
type modelScript struct {
	mu        sync.Mutex
	summaries []exchange
	calls     []exchange
	summarize func(exchange) (*types.Completion, error)
	answer    func(exchange) (*types.Completion, error)
}

func (s *modelScript) complete(e exchange) (*types.Completion, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if e.messages[len(e.messages)-1].Text() == summaryRequest {
		s.summaries = append(s.summaries, e)
		if s.summarize != nil {
			return s.summarize(e)
		}
		return text("<state_snapshot>snapshot</state_snapshot>", 0), nil
	}
	s.calls = append(s.calls, e)
	if s.answer != nil {
		return s.answer(e)
	}
	return text("done", 50), nil
}

// text is a completion saying text, reporting a context of tokens.
func text(text string, tokens int64) *types.Completion {
	return &types.Completion{
		Message: types.NewTextMessage(types.MessageRoleAssistant, text),
		Usage:   types.CompletionUsage{TotalTokens: tokens},
	}
}

// errOverflow is how a provider rejects a context larger than its window.
var errOverflow = errors.New("This model's maximum context length is 1000 tokens")

// newTestModels registers one model "fake" played by script, with a window
// of maxToken tokens.
func newTestModels(t *testing.T, maxToken int64, script *modelScript) *llmx.Models {
	t.Helper()
	models := llmx.NewModels()
	if err := models.RegisterProvider("fake", testProvider{complete: script.complete}); err != nil {
		t.Fatal(err)
	}
	if _, err := models.AddModel(llmx.ModelConfig{
		Name:     "fake",
		Model:    "fake-provider-model",
		Provider: "fake",
		MaxToken: maxToken,
	}); err != nil {
		t.Fatal(err)
	}
	return models
}

// compactedSession loads like a store that reads no further back than the
// newest Compact.
type compactedSession struct{ *llmx.MemorySession }

func (s compactedSession) Load(ctx context.Context) ([]*llmx.Event, int64, error) {
	events, seq, err := s.MemorySession.Load(ctx)
	for index := len(events) - 1; index >= 0; index-- {
		compact := events[index]
		if compact.Compact == nil {
			continue
		}
		unit := []*llmx.Event{compact}
		for _, event := range events {
			if event.Seq > compact.Compact.BaseSeq && event != compact {
				unit = append(unit, event)
			}
		}
		return unit, seq, err
	}
	return events, seq, err
}

// run sends text to the session and drives it until it is idle, with the
// model wrapped by interceptors. It returns the ID of the input.
func run(
	t *testing.T,
	session llmx.Session,
	models *llmx.Models,
	text string,
	tools []*llmx.Tool,
	interceptors ...llmx.Interceptor,
) string {
	t.Helper()
	input := llmx.NewInputEvent(llmx.NewUserInput(llmx.InputQueue, text))
	if err := session.Append(t.Context(), -1, input); err != nil {
		t.Fatal(err)
	}
	agent := &llmx.Agent{Model: "fake", MaxTurn: 16}
	if _, err := llmx.Drive(t.Context(), session, agent, llmx.DriveOptions{ExitWhenIdle: true},
		llmx.ModelExecutor(models, llmx.WithInterceptors(interceptors...)),
		llmx.ToolExecutor(tools...),
		llmx.EmitExecutor(),
	); err != nil {
		t.Fatal(err)
	}
	return input.ID
}

// eventsOf returns every event of the session.
func eventsOf(t *testing.T, session *llmx.MemorySession) []*llmx.Event {
	t.Helper()
	events, _, err := session.Load(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	return events
}

func compactsOf(events []*llmx.Event) []*llmx.Event {
	var compacts []*llmx.Event
	for _, event := range events {
		if event.Compact != nil {
			compacts = append(compacts, event)
		}
	}
	return compacts
}

// stopOf returns the error the round stopped with, or "".
func stopOf(events []*llmx.Event) string {
	for _, event := range events {
		if event.Stop != nil && event.Stop.Reason == llmx.StopError {
			return event.Stop.Error
		}
	}
	return ""
}

func idsOf(messages []*types.Message) []string {
	ids := make([]string, 0, len(messages))
	for _, message := range messages {
		ids = append(ids, message.ID)
	}
	return ids
}

// filler makes a message long enough that a summary bridge is shorter than
// it: about 700 estimated tokens.
var filler = strings.Repeat("filler ", 400)

// answered is a finished exchange as a session holds it: a question, a long
// answer and the context size the model reported for it.
func answered(tokens int64) []*llmx.Event {
	return []*llmx.Event{
		{ID: "first", Input: llmx.NewUserInput(llmx.InputQueue, "first question")},
		llmx.NewReplyEvent(&llmx.Reply{BaseSeq: 1, Text: "first answer " + filler}),
		llmx.NewUsageEvent(1, "fake", types.CompletionUsage{TotalTokens: tokens}),
	}
}

// latestInput is the message a model call answers, which a compression keeps.
func latestInput() *types.Message {
	return types.NewTextMessage(types.MessageRoleUser, "latest")
}

// toolStep is one assistant tool call and its result.
func toolStep(id string, result string) []*types.Message {
	call := types.NewMessage(types.MessageRoleAssistant)
	call.Parts = append(call.Parts, &types.MessagePart{
		ToolCall: &types.MessageToolCall{ID: id, Name: "tool", Arguments: "{}"},
	})
	return []*types.Message{call, types.NewToolResultMessage(id, "tool", result, "")}
}

// summarizeAll has the interceptor summarize history, followed by the latest
// input.
func summarizeAll(t *testing.T, models *llmx.Models, options Options, history []*types.Message) (*types.Message, error) {
	t.Helper()
	interceptor := New(models, options).(*interceptor)
	model, err := models.GetModel("fake")
	if err != nil {
		t.Fatal(err)
	}
	return interceptor.summarize(t.Context(), model, append(history, latestInput()), len(history))
}

func TestCompressionActivityBracketsSummary(t *testing.T) {
	for _, name := range []string{"success", "failure", "cancel", "empty summary", "no history"} {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var activity []llmx.Activity
			script := &modelScript{summarize: func(exchange) (*types.Completion, error) {
				if len(activity) != 1 || activity[0].Status != "started" {
					t.Fatalf("activity at summary call: %v", activity)
				}
				switch name {
				case "failure":
					return nil, errors.New("summary failed")
				case "cancel":
					cancel()
					return nil, ctx.Err()
				case "empty summary":
					return text("", 0), nil
				}
				return text("short summary", 0), nil
			}}
			models := newTestModels(t, 1000, script)
			history := answered(600)
			if name == "no history" {
				history = nil
			}
			input := llmx.NewInputEvent(llmx.NewUserInput(llmx.InputQueue, filler))
			state := llmx.Fold(eventsOf(t, llmx.NewMemorySession(append(history, input)...)))
			exec := llmx.ModelExecutor(models, llmx.WithInterceptors(New(models, Options{Ratio: 0.5})),
				llmx.WithLiveSink(func(_ context.Context, frame *llmx.LiveFrame) {
					if frame.Activity != nil {
						activity = append(activity, *frame.Activity)
					}
				}))
			effects := llmx.Plan(state, &llmx.Agent{Model: "fake"})
			_, _ = exec.Exec(ctx, state, &effects[0])
			if name == "no history" {
				if len(activity) != 0 || len(script.summaries) != 0 {
					t.Fatalf("unexpected activity %v or summary calls %d", activity, len(script.summaries))
				}
				return
			}
			if len(activity) != 2 || activity[0].ID == "" || activity[0].Type != "compacting" ||
				activity[1] != (llmx.Activity{ID: activity[0].ID, Type: "compacting", Status: "ended"}) {
				t.Fatalf("unpaired compression activity: %v", activity)
			}
		})
	}
}

func TestCompressesOnceTheContextPassesTheRatio(t *testing.T) {
	script := &modelScript{}
	models := newTestModels(t, 1000, script)
	session := llmx.NewMemorySession(answered(600)...)

	latest := run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))

	// The model summarized the conversation before the input it is asked,
	// over a streamed call.
	if len(script.summaries) != 1 || !script.summaries[0].streamed {
		t.Fatalf("unexpected summary calls: %+v", script.summaries)
	}
	if got := idsOf(script.summaries[0].summarized()); strings.Join(got, ",") != "first,reply:1" {
		t.Fatalf("summarized %v, want the answered exchange", got)
	}
	// It was then asked with the summary in place of that conversation.
	if len(script.calls) != 1 || len(script.calls[0].messages) != 2 {
		t.Fatalf("unexpected model calls: %+v", script.calls)
	}
	bridge, kept := script.calls[0].messages[0], script.calls[0].messages[1]
	if !isBridge(bridge) || !strings.Contains(bridge.Text(), "<state_snapshot>snapshot</state_snapshot>") ||
		!strings.Contains(bridge.Text(), "- first question") || kept.ID != latest {
		t.Fatalf("unexpected compressed context: %v", idsOf(script.calls[0].messages))
	}

	// The compression is recorded ahead of the reply, as the split it is.
	since := eventsOf(t, session)[3:]
	if len(since) != 4 || since[0].ID != latest || since[1].Compact == nil || since[2].Reply == nil || since[3].Usage == nil {
		t.Fatalf("unexpected events: %+v", since)
	}
	compact := since[1]
	if compact.ID != "compact:4" || compact.Compact.BaseSeq != 4 || compact.Compact.Summary.ID != compact.ID ||
		compact.Compact.Summary.Text() != bridge.Text() ||
		len(compact.Compact.Carry) != 1 || compact.Compact.Carry[0].ID != latest {
		t.Fatalf("unexpected compact: %+v", compact.Compact)
	}
}

func TestContextBelowTheRatioIsLeftAlone(t *testing.T) {
	for name, options := range map[string]Options{
		// The reported size decides, however long the messages look.
		"below the ratio": {Ratio: 0.9},
		"no ratio":        {},
	} {
		script := &modelScript{}
		models := newTestModels(t, 1000, script)
		session := llmx.NewMemorySession(answered(600)...)
		run(t, session, models, "latest", nil, New(models, options))
		if len(script.summaries) != 0 || len(compactsOf(eventsOf(t, session))) != 0 || len(script.calls) != 1 {
			t.Fatalf("%s: compressed: summaries=%d calls=%d", name, len(script.summaries), len(script.calls))
		}
	}

	// A model without a known window has no ratio to measure against.
	script := &modelScript{}
	models := newTestModels(t, 0, script)
	session := llmx.NewMemorySession(answered(600)...)
	run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))
	if len(script.summaries) != 0 || len(script.calls) != 1 {
		t.Fatalf("compressed for a model without a window: summaries=%d", len(script.summaries))
	}
}

func TestLaterCallsStartFromTheCompact(t *testing.T) {
	for name, wrap := range map[string]func(*llmx.MemorySession) llmx.Session{
		"loading every event":             func(s *llmx.MemorySession) llmx.Session { return s },
		"loading from the newest compact": func(s *llmx.MemorySession) llmx.Session { return compactedSession{s} },
	} {
		script := &modelScript{}
		models := newTestModels(t, 1000, script)
		memory := llmx.NewMemorySession(answered(600)...)
		session := wrap(memory)
		compress := New(models, Options{Ratio: 0.5})

		latest := run(t, session, models, "latest", nil, compress)
		again := run(t, session, models, "again", nil, compress)

		// The second call sees the recorded summary, then what followed. It
		// is not compressed again: the size reported since is small.
		if len(script.calls) != 2 || len(script.summaries) != 1 {
			t.Fatalf("%s: calls=%d summaries=%d", name, len(script.calls), len(script.summaries))
		}
		want := []string{"compact:4", latest, "reply:4", again}
		if got := idsOf(script.calls[1].messages); strings.Join(got, ",") != strings.Join(want, ",") {
			t.Fatalf("%s: second call saw %v, want %v", name, got, want)
		}
		if script.calls[1].messages[0].Text() != script.calls[0].messages[0].Text() {
			t.Fatalf("%s: the summary changed between calls", name)
		}
		if got := len(compactsOf(eventsOf(t, memory))); got != 1 {
			t.Fatalf("%s: %d compacts recorded, want 1", name, got)
		}
	}
}

type emptyParam struct{}

func TestCompressKeepsTheStepOfALongRunItAnswers(t *testing.T) {
	const steps = 3
	for name, wrap := range map[string]func(*llmx.MemorySession) llmx.Session{
		"loading every event":             func(s *llmx.MemorySession) llmx.Session { return s },
		"loading from the newest compact": func(s *llmx.MemorySession) llmx.Session { return compactedSession{s} },
	} {
		script := &modelScript{}
		// Every step reports a context above the ratio.
		script.answer = func(exchange) (*types.Completion, error) {
			if len(script.calls) > steps {
				return text("done", 600), nil
			}
			call := toolStep("call-"+strconv.Itoa(len(script.calls)), "")[0]
			return &types.Completion{Message: call, Usage: types.CompletionUsage{TotalTokens: 600}}, nil
		}
		models := newTestModels(t, 1000, script)
		tool := llmx.MustNewTool("tool", "", func(llmx.ToolContext, *emptyParam) (any, error) {
			return "result " + filler, nil
		})
		memory := llmx.NewMemorySession()
		run(t, wrap(memory), models, "long task", []*llmx.Tool{tool}, New(models, Options{Ratio: 0.5}))

		// The whole run is one request. Each call sees the step it answers as
		// it is, and a summary for the steps before it.
		if len(script.calls) != steps+1 {
			t.Fatalf("%s: %d model calls, want %d", name, len(script.calls), steps+1)
		}
		last := script.calls[steps].messages
		if len(last) != 3 || !isBridge(last[0]) ||
			last[1].Role != types.MessageRoleAssistant || last[2].Role != types.MessageRoleTool {
			t.Fatalf("%s: last call saw %v", name, idsOf(last))
		}
		if result := last[2].Parts[0].ToolResult; result.ID != "call-"+strconv.Itoa(steps) || !strings.Contains(result.Result, filler) {
			t.Fatalf("%s: the step being answered was not kept as it is: %+v", name, result)
		}
		if bridge := last[0].Text(); !strings.Contains(bridge, "still in progress") || !strings.Contains(bridge, "- long task") {
			t.Fatalf("%s: bridge does not carry the request in progress: %s", name, bridge)
		}
		// The first step alone leaves nothing worth summarizing before it; the
		// two calls after it compress.
		compacts := compactsOf(eventsOf(t, memory))
		if len(compacts) != 2 {
			t.Fatalf("%s: %d compacts recorded, want 2", name, len(compacts))
		}
		if got := compacts[1].Compact.Summary.GetState(summaryUserPromptsState); got != `["long task"]` {
			t.Fatalf("%s: carried prompts = %s", name, got)
		}
	}
}

func TestCompressRetriesOnceWhenTheModelRejectsTheContext(t *testing.T) {
	// tooLong rejects a context still holding the long answer.
	tooLong := func(e exchange) (*types.Completion, error) {
		for _, message := range e.messages {
			if strings.Contains(message.Text(), filler) {
				return nil, errOverflow
			}
		}
		return text("done", 50), nil
	}

	// No window to measure against: the rejection is what triggers.
	script := &modelScript{answer: tooLong}
	models := newTestModels(t, 0, script)
	session := llmx.NewMemorySession(answered(600)...)
	run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))
	events := eventsOf(t, session)
	if len(script.calls) != 2 || len(script.summaries) != 1 || len(compactsOf(events)) != 1 || stopOf(events) != "" {
		t.Fatalf("not retried compressed: calls=%d summaries=%d stop=%q", len(script.calls), len(script.summaries), stopOf(events))
	}
	if got := script.calls[1].messages; len(got) != 2 || !isBridge(got[0]) {
		t.Fatalf("retry saw %v", idsOf(got))
	}

	// A failed summary leaves the rejection as the outcome.
	script = &modelScript{answer: tooLong, summarize: func(exchange) (*types.Completion, error) {
		return nil, errors.New("boom")
	}}
	models = newTestModels(t, 0, script)
	session = llmx.NewMemorySession(answered(600)...)
	run(t, session, models, "latest", nil, New(models, Options{}))
	events = eventsOf(t, session)
	if len(script.calls) != 1 || len(compactsOf(events)) != 0 || !strings.Contains(stopOf(events), errOverflow.Error()) {
		t.Fatalf("unexpected outcome: calls=%d stop=%q", len(script.calls), stopOf(events))
	}

	// A call that already tried ahead of the model does not try again.
	script = &modelScript{answer: tooLong, summarize: func(exchange) (*types.Completion, error) {
		return nil, errors.New("boom")
	}}
	models = newTestModels(t, 1000, script)
	session = llmx.NewMemorySession(answered(600)...)
	run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))
	events = eventsOf(t, session)
	if len(script.summaries) != 1 || len(script.calls) != 1 || !strings.Contains(stopOf(events), errOverflow.Error()) {
		t.Fatalf("unexpected outcome: summaries=%d calls=%d stop=%q", len(script.summaries), len(script.calls), stopOf(events))
	}

	// Another failure is not a reason to compress.
	script = &modelScript{answer: func(exchange) (*types.Completion, error) { return nil, errors.New("boom") }}
	models = newTestModels(t, 0, script)
	session = llmx.NewMemorySession(answered(600)...)
	run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))
	if len(script.summaries) != 0 || len(script.calls) != 1 {
		t.Fatalf("compressed on an unrelated failure: summaries=%d", len(script.summaries))
	}
}

func TestCompressRetryStartsFromTheRequestItHandedOn(t *testing.T) {
	// An interceptor nearer the model adds to the request of every call.
	decorate := llmx.InterceptorFunc(func(next llmx.ModelHandler) llmx.ModelHandler {
		return func(ctx llmx.ModelContext) (*types.Completion, error) {
			request := ctx.Request()
			request.Messages = append(request.Messages, types.NewTextMessage(types.MessageRoleUser, "decoration"))
			ctx.SetRequest(request)
			return next(ctx)
		}
	})
	script := &modelScript{answer: func(e exchange) (*types.Completion, error) {
		for _, message := range e.messages {
			if strings.Contains(message.Text(), filler) {
				return nil, errOverflow
			}
		}
		return text("done", 50), nil
	}}
	models := newTestModels(t, 0, script)
	session := llmx.NewMemorySession(answered(600)...)
	input := run(t, session, models, "latest", nil, New(models, Options{}), decorate)

	if len(script.calls) != 2 || len(script.summaries) != 1 {
		t.Fatalf("not retried compressed: calls=%d summaries=%d", len(script.calls), len(script.summaries))
	}
	// The summary covers the conversation only, and the retry is decorated
	// once like any other call.
	if got := idsOf(script.summaries[0].summarized()); len(got) != 2 || got[0] != "first" {
		t.Fatalf("summarized %v", got)
	}
	got := script.calls[1].messages
	if len(got) != 3 || !isBridge(got[0]) || got[1].ID != input || got[2].Text() != "decoration" {
		t.Fatalf("retry saw %v", idsOf(got))
	}
}

func TestCompactSurvivesAFailedModelCall(t *testing.T) {
	script := &modelScript{answer: func(exchange) (*types.Completion, error) { return nil, errors.New("boom") }}
	models := newTestModels(t, 1000, script)
	session := llmx.NewMemorySession(answered(600)...)
	compress := New(models, Options{Ratio: 0.5})

	run(t, session, models, "latest", nil, compress)
	events := eventsOf(t, session)
	if len(compactsOf(events)) != 1 || stopOf(events) != "boom" {
		t.Fatalf("the compact was not kept with the failed call: stop=%q", stopOf(events))
	}

	// The next call starts from it. No model call reported a size since, so
	// what is left is estimated, and is small.
	script.answer = nil
	run(t, session, models, "again", nil, compress)
	if len(script.summaries) != 1 || len(compactsOf(eventsOf(t, session))) != 1 {
		t.Fatalf("compressed again: summaries=%d", len(script.summaries))
	}
	if got := script.calls[1].messages; len(got) != 3 || got[0].ID != "compact:4" {
		t.Fatalf("the recorded compact was not used: %v", idsOf(got))
	}
}

func TestFailedSummaryDoesNotFailTheModelCall(t *testing.T) {
	for name, summarize := range map[string]func(exchange) (*types.Completion, error){
		"error":      func(exchange) (*types.Completion, error) { return nil, errors.New("boom") },
		"no message": func(exchange) (*types.Completion, error) { return &types.Completion{}, nil },
		"no text":    func(exchange) (*types.Completion, error) { return text("", 0), nil },
		// A summary longer than what it replaces saves nothing.
		"too long": func(exchange) (*types.Completion, error) { return text(filler+filler, 0), nil },
	} {
		script := &modelScript{summarize: summarize}
		models := newTestModels(t, 1000, script)
		session := llmx.NewMemorySession(answered(600)...)
		run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))
		events := eventsOf(t, session)
		if stopOf(events) != "" || len(compactsOf(events)) != 0 {
			t.Fatalf("%s: stop=%q compacts=%d", name, stopOf(events), len(compactsOf(events)))
		}
		if len(script.calls) != 1 || len(script.calls[0].messages) != 3 {
			t.Fatalf("%s: the model was not asked with the context as it is", name)
		}
	}
}

func TestNothingBeforeTheUnansweredStepIsNothingToCompress(t *testing.T) {
	script := &modelScript{}
	models := newTestModels(t, 1000, script)
	session := llmx.NewMemorySession()
	// The first input alone is estimated above the ratio.
	run(t, session, models, "task "+filler, nil, New(models, Options{Ratio: 0.5}))
	if len(script.summaries) != 0 || len(script.calls) != 1 {
		t.Fatalf("summaries=%d calls=%d", len(script.summaries), len(script.calls))
	}
}

func TestSummaryFallsBackWhenTheProviderCannotStream(t *testing.T) {
	script := &modelScript{summarize: func(e exchange) (*types.Completion, error) {
		if e.streamed {
			return nil, fmt.Errorf("%w: streaming", types.ErrUnsupported)
		}
		return text("snapshot", 0), nil
	}}
	models := newTestModels(t, 1000, script)
	session := llmx.NewMemorySession(answered(600)...)
	run(t, session, models, "latest", nil, New(models, Options{Ratio: 0.5}))
	if len(script.summaries) != 2 || script.summaries[1].streamed || len(compactsOf(eventsOf(t, session))) != 1 {
		t.Fatalf("no plain summary call after the streamed one was refused: %+v", script.summaries)
	}
}

func TestContextTokens(t *testing.T) {
	question := types.NewTextMessage(types.MessageRoleUser, "question")
	reply := types.NewTextMessage(types.MessageRoleAssistant, "answer")
	reply.ID = llmx.ReplyID(1)
	latest := types.NewTextMessage(types.MessageRoleUser, filler)
	request := llmx.ModelRequest{
		Messages: []*types.Message{question, reply, latest},
		Options: &types.CompletionOptions{
			Instructions: filler,
			Tools:        []*types.Tool{types.NewFunctionTool("tool", filler, nil)},
		},
	}
	after := estimateTokens([]*types.Message{latest})
	all := estimateTokens(request.Messages)
	usage := func(baseSeq, tokens int64) *llmx.Event {
		return llmx.NewUsageEvent(baseSeq, "fake", types.CompletionUsage{TotalTokens: tokens})
	}
	compact := &llmx.Event{ID: "compact:1", Compact: &llmx.Compact{}}

	// The reported size covers the context up to the reply; only what
	// follows is estimated.
	if got := contextTokens([]*llmx.Event{usage(1, 300)}, request); got != 300+after {
		t.Fatalf("contextTokens = %d, want %d", got, 300+after)
	}
	// A usage that reports nothing is passed over for the one before it.
	if got := contextTokens([]*llmx.Event{usage(1, 300), usage(2, 0)}, request); got != 300+after {
		t.Fatalf("contextTokens = %d, want %d", got, 300+after)
	}
	// Without a usable report, everything the request sends is estimated.
	for name, events := range map[string][]*llmx.Event{
		"no usage":                 nil,
		"usage before the compact": {usage(1, 300), compact},
		"reply not in the request": {usage(7, 300)},
	} {
		got := contextTokens(events, request)
		if got <= all+after || got >= all+3*after {
			t.Fatalf("%s: contextTokens = %d, want the messages, instructions and tools estimated", name, got)
		}
	}
	// The usage of the call that compressed measures the compressed context.
	if got := contextTokens([]*llmx.Event{compact, usage(1, 300)}, request); got != 300+after {
		t.Fatalf("contextTokens = %d, want %d", got, 300+after)
	}
}

func TestSummarizesInPartsWhenTheHistoryOverflowsTheModel(t *testing.T) {
	// fits accepts a summary call of at most limit messages.
	fits := func(limit int) func(exchange) (*types.Completion, error) {
		return func(e exchange) (*types.Completion, error) {
			if len(e.summarized()) > limit {
				return nil, errOverflow
			}
			return text("<state_snapshot>snapshot</state_snapshot>", 0), nil
		}
	}
	history := func() []*types.Message {
		images := types.NewTextMessage(types.MessageRoleUser, "Images returned by tool tool:")
		images.ID = "tool:b" + llmx.ImagesMessageSuffix
		var messages []*types.Message
		messages = append(messages, types.NewTextMessage(types.MessageRoleUser, "question 0"))
		messages = append(messages, toolStep("a", "result a")...)
		messages = append(messages, types.NewTextMessage(types.MessageRoleAssistant, "answer 0"))
		messages = append(messages, types.NewTextMessage(types.MessageRoleUser, "question 1"))
		messages = append(messages, toolStep("b", "result b")...)
		messages = append(messages, images)
		messages = append(messages, types.NewTextMessage(types.MessageRoleAssistant, "answer 1"))
		messages = append(messages, types.NewTextMessage(types.MessageRoleUser, "question 2"))
		messages = append(messages, types.NewTextMessage(types.MessageRoleAssistant, "answer 2"))
		return messages
	}

	script := &modelScript{summarize: fits(4)}
	models := newTestModels(t, 1000, script)
	bridge, err := summarizeAll(t, models, Options{}, history())
	if err != nil {
		t.Fatal(err)
	}
	// One bridge stands for the whole history, the prompts of every part
	// included.
	if got, want := bridge.GetState(summaryUserPromptsState), `["question 0","question 1","question 2"]`; got != want {
		t.Fatalf("carried prompts = %s, want %s", got, want)
	}
	accepted := 0
	for _, summary := range script.summaries {
		part := summary.summarized()
		if len(part) > 4 {
			continue
		}
		accepted++
		// No part ends between a tool call and its result or images, and
		// each takes in more than the bridge of the part before it.
		calls, results, fresh := 0, 0, 0
		for _, message := range part {
			calls += len(message.ToolCalls())
			if message.Role == types.MessageRoleTool {
				results++
			}
			if !isBridge(message) {
				fresh++
			}
		}
		last := part[len(part)-1]
		if calls != results || fresh == 0 || last.Role == types.MessageRoleTool && last.Parts[0].ToolResult.ID == "b" {
			t.Fatalf("part cuts a tool step or summarizes nothing new: %v", idsOf(part))
		}
	}
	if accepted < 2 {
		t.Fatalf("history was not summarized in parts: %d accepted calls", accepted)
	}

	// A history the model takes at once costs one call.
	script = &modelScript{summarize: fits(100)}
	models = newTestModels(t, 1000, script)
	if _, err := summarizeAll(t, models, Options{}, history()); err != nil || len(script.summaries) != 1 {
		t.Fatalf("summaries=%d err=%v", len(script.summaries), err)
	}

	// A history no part of which fits fails with the rejection.
	script = &modelScript{summarize: fits(0)}
	models = newTestModels(t, 1000, script)
	if _, err := summarizeAll(t, models, Options{}, history()); !errors.Is(err, errOverflow) {
		t.Fatalf("err = %v, want the overflow", err)
	}
}

func TestHalve(t *testing.T) {
	bridge := types.NewTextMessage(types.MessageRoleUser, "bridge")
	bridge.SetState(summaryUserPromptsState, "[]")
	user := types.NewTextMessage(types.MessageRoleUser, "question")
	step := toolStep("a", "result")

	for name, test := range map[string]struct {
		messages []*types.Message
		cut      int
		want     int
	}{
		"half way":                       {[]*types.Message{user, user, user, user}, 4, 2},
		"not before a tool result":       {[]*types.Message{user, step[0], step[1], user}, 4, 1},
		"after the step when not before": {[]*types.Message{step[0], step[1], user, user}, 3, 2},
		"more than a lone bridge":        {[]*types.Message{bridge, user, user}, 3, 2},
		"a lone message":                 {[]*types.Message{user, user}, 1, 0},
		"a bridge and one message":       {[]*types.Message{bridge, user, user}, 2, 0},
		"one tool step":                  {[]*types.Message{step[0], step[1], user}, 2, 0},
	} {
		if got := halve(test.messages, test.cut); got != test.want {
			t.Fatalf("%s: halve = %d, want %d", name, got, test.want)
		}
	}
}

func TestSummaryKeepsUserPromptsAcrossRepeatedSummaries(t *testing.T) {
	models := newTestModels(t, 1000, &modelScript{})
	options := Options{SummaryBridgeTag: "summary"}

	first, err := summarizeAll(t, models, options, []*types.Message{
		types.NewTextMessage(types.MessageRoleUser, "first question"),
		types.NewTextMessage(types.MessageRoleAssistant, "first answer"),
	})
	if err != nil {
		t.Fatal(err)
	}
	second, err := summarizeAll(t, models, options, []*types.Message{
		first,
		types.NewTextMessage(types.MessageRoleUser, "second question"),
		types.NewTextMessage(types.MessageRoleAssistant, "second answer"),
	})
	if err != nil {
		t.Fatal(err)
	}

	// The second bridge must list the prompts the first bridge replaced, and
	// must not list the first bridge itself as a prompt.
	if got, want := second.GetState(summaryUserPromptsState),
		`["first question","second question"]`; got != want {
		t.Fatalf("unexpected carried prompts: %s, want %s", got, want)
	}
	// With a tag, the bridge is an instruction rather than user text.
	if second.Text() != "" {
		t.Fatalf("tagged bridge has user text: %s", second.Text())
	}
	bridge := second.Parts[0].Text.TextWithInstruction()
	if !strings.Contains(bridge, "- first question") || !strings.Contains(bridge, "- second question") {
		t.Fatalf("bridge lost user prompts: %s", bridge)
	}
}

func TestSummaryBridgeMarksAnInProgressRequest(t *testing.T) {
	models := newTestModels(t, 1000, &modelScript{})
	interceptor := New(models, Options{}).(*interceptor)
	model, err := models.GetModel("fake")
	if err != nil {
		t.Fatal(err)
	}
	bridge := func(messages []*types.Message, end int) string {
		t.Helper()
		bridge, err := interceptor.summarize(t.Context(), model, messages, end)
		if err != nil {
			t.Fatal(err)
		}
		return bridge.Text()
	}

	// The step being answered continues the request that was summarized.
	task := append([]*types.Message{types.NewTextMessage(types.MessageRoleUser, "task")}, toolStep("1", "result")...)
	task = append(task, toolStep("2", "result")...)
	if text := bridge(task, 3); !strings.Contains(text, "still in progress") || !strings.Contains(text, "- task") {
		t.Fatalf("bridge of a request being worked on does not mark it in progress: %s", text)
	}

	chat := []*types.Message{
		types.NewTextMessage(types.MessageRoleUser, "question"),
		types.NewTextMessage(types.MessageRoleAssistant, "answer"),
		latestInput(),
	}
	if text := bridge(chat, 2); strings.Contains(text, "still in progress") {
		t.Fatalf("bridge of a finished request marks it in progress: %s", text)
	}
}

func TestSummaryBridgeCarriesTheNewestUserPromptsOnly(t *testing.T) {
	script := &modelScript{summarize: func(exchange) (*types.Completion, error) {
		return text("<scratchpad>private notes</scratchpad>\n<state_snapshot>snapshot</state_snapshot>", 0), nil
	}}
	models := newTestModels(t, 1000, script)
	var history []*types.Message
	for index := range summaryUserPromptsLimit + 3 {
		history = append(history,
			types.NewTextMessage(types.MessageRoleUser, "question "+strconv.Itoa(index)),
			types.NewTextMessage(types.MessageRoleAssistant, "answer"),
		)
	}

	bridge, err := summarizeAll(t, models, Options{}, history)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := bridge.GetState(summaryUserPromptsState),
		`["question 3","question 4","question 5","question 6","question 7"]`; got != want {
		t.Fatalf("carried prompts = %s, want %s", got, want)
	}
	if text := bridge.Text(); strings.Contains(text, "question 2") || strings.Contains(text, "private notes") ||
		!strings.Contains(text, "<state_snapshot>snapshot</state_snapshot>") {
		t.Fatalf("unexpected bridge: %s", text)
	}
	// The summary model is asked for the snapshot after the history.
	sent := script.summaries[0].messages
	if last := sent[len(sent)-1]; last.Role != types.MessageRoleUser || last.Text() != summaryRequest {
		t.Fatalf("summary request does not end with the snapshot request: %+v", last)
	}
}

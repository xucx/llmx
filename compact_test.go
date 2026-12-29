package llmx

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/xucx/llmx/types"
)

// conversation plays a session the way drivers do, to compare the two ways
// of folding it at every step.
type conversation struct {
	t      *testing.T
	events []*Event
}

// add appends events as a Session would, then checks that folding from any
// Compact agrees with folding everything.
func (c *conversation) add(events ...*Event) {
	c.t.Helper()
	for _, event := range events {
		event = event.Clone()
		event.Seq = int64(len(c.events) + 1)
		event.At = event.Seq * 1000
		c.events = append(c.events, event)
	}
	whole := Fold(c.events)
	for _, event := range c.events {
		if event.Compact != nil {
			requireSameState(c.t, whole, Fold(unitFrom(c.events, event)))
		}
	}
}

// state folds what a Session loads: from the newest Compact when there is one.
func (c *conversation) state() *State {
	for index := len(c.events) - 1; index >= 0; index-- {
		if c.events[index].Compact != nil {
			return Fold(unitFrom(c.events, c.events[index]))
		}
	}
	return Fold(c.events)
}

// model answers the model call the state plans. With compact, the call
// compresses the conversation first; arriving are inputs appended while the
// model is asked.
func (c *conversation) model(compact bool, arriving []*Event, answer *Reply) {
	c.t.Helper()
	state := c.state()
	effects := plan(state, testAgent)
	if len(effects) != 1 || effects[0].CallModel == nil {
		c.t.Fatalf("no model call planned: %v", ids(effects))
	}
	var outcome []*Event
	if compact {
		outcome = append(outcome, c.compact(state))
	}
	c.add(arriving...)
	if answer != nil {
		answer.BaseSeq = effects[0].CallModel.BaseSeq
		outcome = append(outcome, NewReplyEvent(answer))
	}
	c.add(outcome...)
}

// compact builds the Compact of a model call made from state, as it is
// stored: through JSON.
func (c *conversation) compact(state *State) *Event {
	c.t.Helper()
	event := NewCompactEvent(state, types.NewTextMessage(types.MessageRoleUser, "summary up to "+CompactID(state.Seq)))
	if err := event.Validate(); err != nil {
		c.t.Fatal(err)
	}
	data, err := json.Marshal(event)
	if err != nil {
		c.t.Fatal(err)
	}
	stored := &Event{}
	if err := json.Unmarshal(data, stored); err != nil {
		c.t.Fatal(err)
	}
	return stored
}

// emit performs the bookkeeping effect the state plans (an interruption).
func (c *conversation) emit() {
	c.t.Helper()
	effects := plan(c.state(), testAgent)
	if len(effects) != 1 || effects[0].Emit == nil {
		c.t.Fatalf("no emit planned: %v", ids(effects))
	}
	c.add(effects[0].Emit.Events...)
}

// unitFrom is what Session.Load may return in place of every event: compact,
// then the other events after its BaseSeq.
func unitFrom(events []*Event, compact *Event) []*Event {
	unit := []*Event{compact}
	for _, event := range events {
		if event.Seq > compact.Compact.BaseSeq && event != compact {
			unit = append(unit, event)
		}
	}
	return unit
}

// requireSameState fails unless both states plan the same effects from the
// same context and would restore the same way.
func requireSameState(t *testing.T, want, got *State) {
	t.Helper()
	view := func(s *State) string {
		data, err := json.Marshal(map[string]any{
			"seq":         s.Seq,
			"messages":    BuildMessages(s),
			"pending":     append([]PendingCall{}, s.Pending...),
			"stopped":     s.Stopped,
			"needsAnswer": s.NeedsAnswer(),
			"snapshot":    s.snapshot(),
			"unanswered":  eventIDs(s.Unanswered()),
			"effects":     ids(Plan(s, testAgent)),
		})
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	if want, got := view(want), view(got); want != got {
		t.Fatalf("folding from a compact differs from folding everything:\n want %s\n  got %s", want, got)
	}
	for _, known := range append(slices.Clone(got.Admitted), got.Inputs...) {
		if !slices.ContainsFunc(got.Events, func(event *Event) bool { return event.ID == known.ID }) {
			t.Fatalf("event %q of the conversation is not among the folded events", known.ID)
		}
	}
}

func TestFoldFromACompactEqualsFoldingEverything(t *testing.T) {
	c := &conversation{t: t}
	level := 3

	// A request answered through two parallel tool calls, compressed at the
	// call after their results.
	first := input("u1", InputQueue, "first")
	first.Input.Tools = []ToolSpec{{Name: "search"}}
	first.Input.State = map[string]string{"user": "alice"}
	c.add(first)
	c.model(false, nil, &Reply{ToolCalls: []ToolCall{call("a", "search"), call("b", "search")}})
	c.add(result("a", "ra"))
	// A queued input waits out the whole round: it is still waiting at the
	// compression.
	c.add(input("u2", InputQueue, "second"))
	c.add(result("b", "rb"), NewPatchEvent(map[string]string{"card": "shown"}, false))
	c.model(true, nil, &Reply{Text: "answer one"})
	c.add(result("a", "late duplicate"))

	// The queued input was admitted with the reply. Its call compresses
	// while an interjection arrives, which must wait for the reply.
	c.model(true, []*Event{input("u3", InputInterject, "third")}, &Reply{ToolCalls: []ToolCall{call("c", "search")}})

	// A tool asks before answering; the call after its result compresses
	// right behind the previous compression.
	c.add(NewToolAskEvent(&ToolAsk{CallID: "c", Args: map[string]any{"confirm": true}}))
	c.add(NewToolAnswerEvent(&ToolAnswer{CallID: "c", Result: map[string]any{"ok": true}}))
	c.add(NewToolRunOnceEvent(&ToolRunOnce{CallID: "c"}))
	c.add(result("c", "rc"))
	c.model(true, nil, &Reply{Text: "answer three"})

	// An input overrides the model, the reasoning level, the tools and
	// resets the state.
	override := input("u4", InputQueue, "fourth")
	override.Input.Model, override.Input.ReasonLevel = "other", &level
	override.Input.Tools = []ToolSpec{}
	override.Input.State, override.Input.Reset = map[string]string{"user": "bob"}, true
	c.add(override)

	// The model call is lost with its driver while an interjection waits for
	// it: the next driver compresses with the interjection still held.
	c.add(input("u5", InputInterject, "fifth"))
	c.model(true, nil, &Reply{ToolCalls: []ToolCall{call("d", "search")}})

	// A result with images, then an interruption cuts the compressing call
	// short before the model said anything: the Compact lands alone and the
	// interruption stops the round.
	withImages := result("d", "rd")
	withImages.ToolResult.Images = []string{"https://example.com/shot.png"}
	c.add(withImages)
	c.model(true, []*Event{input("u6", InputInterrupt, "sixth")}, nil)
	c.emit()
	// The next compressing call is cut short as well, with a partial reply.
	c.model(true, []*Event{input("u7", InputInterrupt, "seventh")}, &Reply{Text: "cut", Partial: true})

	// A compressing call that fails leaves its Compact and a Stop.
	c.model(true, nil, nil)
	c.add(NewStopEvent("stop:error:test", StopError, "boom"))
	c.add(input("u8", InputQueue, "eighth"))
	c.model(true, nil, &Reply{Text: "answer eight"})

	// A final tool result needs no answer; the next request starts a round.
	c.add(input("u9", InputQueue, "ninth"))
	c.model(false, nil, &Reply{ToolCalls: []ToolCall{call("e", "search")}})
	final := result("e", "re")
	final.ToolResult.Final = true
	c.add(final)
	c.add(input("u10", InputQueue, "tenth"))
	c.model(true, nil, &Reply{Text: "answer ten"})

	compacts := 0
	for _, event := range c.events {
		if event.Compact != nil {
			compacts++
		}
	}
	if compacts != 9 {
		t.Fatalf("played %d compacts, want 9", compacts)
	}
}

func TestCompactKeepsTheUnansweredStepAndSummarizesTheRest(t *testing.T) {
	events := numbered(
		input("u1", InputQueue, "first"),
		reply(1, "answer"),
		input("u2", InputQueue, "second"),
		reply(3, "", call("a", "search")),
		result("a", "found"),
	)
	state := Fold(events)
	if got := eventIDs(state.Unanswered()); strings.Join(got, ",") != "reply:3,tool:a" {
		t.Fatalf("unanswered step = %v, want the call and its result", got)
	}

	compact := NewCompactEvent(state, types.NewTextMessage(types.MessageRoleUser, "summary"))
	compact.Seq = 6
	if compact.ID != "compact:5" || compact.Compact.BaseSeq != 5 || compact.Compact.Summary.ID != compact.ID {
		t.Fatalf("unexpected compact: %+v", compact)
	}
	if compact.Compact.State.Round != "u2" || compact.Compact.State.Turns != 1 {
		t.Fatalf("unexpected snapshot: %+v", compact.Compact.State)
	}

	for name, folded := range map[string]*State{
		"everything":   Fold(append(slices.Clone(events), compact)),
		"from compact": Fold([]*Event{compact}),
	} {
		messages := BuildMessages(folded)
		if len(messages) != 3 || messages[0].Text() != "summary" ||
			messages[1].ID != "reply:3" || messages[2].ID != "tool:a" {
			t.Fatalf("%s: model sees %d messages, want the summary and the unanswered step", name, len(messages))
		}
		if folded.Seq != 6 {
			t.Fatalf("%s: seq = %d, want 6", name, folded.Seq)
		}
	}
	// Folding everything keeps the whole conversation for those who read it.
	if got := len(Fold(append(slices.Clone(events), compact)).Admitted); got != 5 {
		t.Fatalf("admitted %d events, want all 5", got)
	}

	// With no reply before it, the unanswered step is the whole context.
	if got := eventIDs(Fold(events[:1]).Unanswered()); strings.Join(got, ",") != "u1" {
		t.Fatalf("unanswered step = %v, want the input", got)
	}
	if got := Fold(events[:2]).Unanswered(); len(got) != 0 {
		t.Fatalf("an answered conversation has an unanswered step: %v", eventIDs(got))
	}
}

func TestCompactLosingARaceIsIgnored(t *testing.T) {
	events := numbered(
		input("u1", InputQueue, "first"),
		reply(1, "answer"),
		input("u2", InputQueue, "second"),
	)
	older := NewCompactEvent(Fold(events[:1]), types.NewTextMessage(types.MessageRoleUser, "older"))
	newer := NewCompactEvent(Fold(events), types.NewTextMessage(types.MessageRoleUser, "newer"))
	state := Fold(numbered(append(slices.Clone(events), newer, older)...))
	if messages := BuildMessages(state); len(messages) != 2 || messages[0].Text() != "newer" || messages[1].ID != "u2" {
		t.Fatalf("a compact older than the context replaced it: %d messages", len(messages))
	}
}

func TestCompactEventValidate(t *testing.T) {
	state := Fold(numbered(input("u1", InputQueue, "first")))
	summary := types.NewTextMessage(types.MessageRoleUser, "summary")
	if err := NewCompactEvent(state, summary).Validate(); err != nil {
		t.Fatal(err)
	}
	for name, broken := range map[string]func(*Compact){
		"no summary": func(c *Compact) { c.Summary = nil },
		"no state":   func(c *Compact) { c.State = nil },
		"no carry":   func(c *Compact) { c.Carry = nil },
		"carried event outside the conversation": func(c *Compact) {
			c.Carry = []*Event{NewPatchEvent(map[string]string{"k": "v"}, false)}
		},
		"waiting event that is no input": func(c *Compact) { c.State.Inputs = []*Event{reply(1, "x")} },
	} {
		event := NewCompactEvent(state, summary)
		broken(event.Compact)
		if err := event.Validate(); err == nil {
			t.Fatalf("%s: compact event is valid", name)
		}
	}

	// A clone shares nothing with the event it was made from.
	event := NewCompactEvent(state, summary)
	clone := event.Clone()
	clone.Compact.Carry[0].Input.Content[0].Text = "changed"
	clone.Compact.State.KV = map[string]string{"k": "v"}
	clone.Compact.Summary.Parts[0].Text.Text = "changed"
	if event.Compact.Carry[0].Input.Text() != "first" || len(event.Compact.State.KV) != 0 ||
		event.Compact.Summary.Text() != "summary" {
		t.Fatalf("clone shares state with its source: %+v", event.Compact)
	}
}

// compactTwice tries to compress every model call it wraps twice.
func compactTwice(errs *[]error) Interceptor {
	return InterceptorFunc(func(next ModelHandler) ModelHandler {
		return func(ctx ModelContext) (*types.Completion, error) {
			for range 2 {
				*errs = append(*errs, ctx.Compact(types.NewTextMessage(types.MessageRoleUser, "summary")))
			}
			return next(ctx)
		}
	})
}

func TestModelCallCompactsOnceAndKeepsItWhenItFails(t *testing.T) {
	var errs []error
	exec := &modelExecutor{options: &modelOptions{}}
	exec.handler = compactTwice(&errs).InterceptModel(func(ModelContext) (*types.Completion, error) {
		return nil, errors.New("boom")
	})
	state := Fold(numbered(input("u1", InputQueue, "first")))
	effects := Plan(state, testAgent)

	events, err := exec.Exec(context.Background(), state, &effects[0])
	if err == nil {
		t.Fatal("the failed model call was not reported")
	}
	if len(errs) != 2 || errs[0] != nil || errs[1] == nil {
		t.Fatalf("a model call must compact once: %v", errs)
	}
	if len(events) != 1 || events[0].Compact == nil || events[0].ID != "compact:1" {
		t.Fatalf("the compact was not kept with the failed call: %v", eventIDs(events))
	}
	if got := eventIDs(events[0].Compact.Carry); strings.Join(got, ",") != "u1" {
		t.Fatalf("carried %v, want the unanswered input", got)
	}
}

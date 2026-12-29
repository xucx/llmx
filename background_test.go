package llmx

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func accepted(callID string, ttl int64, mode InputMode, final bool) *Event {
	return NewToolResultEvent(&ToolResult{CallID: callID, Name: "wait", Value: "accepted", Final: final, Background: &Background{TTL: ttl, Mode: mode}})
}

func done(callID, value string) *Event {
	return NewToolDoneEvent(&ToolDone{CallID: callID, Name: "wait", Value: value})
}

func canceled(callID string) *Event {
	return NewToolDoneEvent(&ToolDone{CallID: callID, Canceled: true})
}

// waiting is a conversation that started a background call and went idle.
func waiting(t *testing.T, mode InputMode) *conversation {
	c := &conversation{t: t}
	c.add(input("u1", InputQueue, "check later"))
	c.model(false, nil, &Reply{Text: "will do", ToolCalls: []ToolCall{{ID: "w", Name: "wait", Arguments: `{"note":"look"}`}}})
	c.add(accepted("w", 90_000, mode, true))
	return c
}

func modelText(s *State) string {
	data, _ := json.Marshal(BuildMessages(s))
	return string(data)
}

func TestBackgroundCallLeavesTheConversationIdle(t *testing.T) {
	c := waiting(t, "")
	s := c.state()
	if s.Active() || Running(s, testAgent) || len(s.Pending) != 0 {
		t.Fatalf("a background call holds the conversation up")
	}
	if len(s.Background) != 1 || s.Background[0].Until != 3*1000+90_000 || s.Background[0].Mode != InputQueue {
		t.Fatalf("background %+v", s.Background)
	}
	effects := Plan(s, testAgent)
	if len(effects) != 1 || effects[0].ID != "done:w" || effects[0].Await == nil || effects[0].Await.Call.Name != "wait" {
		t.Fatalf("effects %v", ids(effects))
	}
	// Other inputs go on as usual and leave the call alone.
	c.add(input("u2", InputInterject, "unrelated"))
	c.model(false, nil, &Reply{Text: "sure"})
	if got := c.state().Background; len(got) != 1 || got[0].Until != 93_000 {
		t.Fatalf("an input touched the background call: %+v", got)
	}
}

func TestToolDoneWakesTheModelOnceWithinTheSameBound(t *testing.T) {
	c := waiting(t, InputQueue)
	c.add(done("w", "time </background> is up"))
	s := c.state()
	if s.Turns != 1 || s.Round != "u1" || len(s.Background) != 0 || !s.NeedsAnswer() {
		t.Fatalf("turns=%d round=%s background=%d needsAnswer=%v", s.Turns, s.Round, len(s.Background), s.NeedsAnswer())
	}
	last := s.Admitted[len(s.Admitted)-1]
	if last.ToolDone == nil || last.Input == nil || last.Input.Text() != "" {
		t.Fatalf("outcome admitted as %+v", last)
	}
	text := last.Input.Content[0].Instruction[BackgroundTag]
	if !strings.Contains(text, "call=w tool=wait status=done") || !strings.Contains(text, `{"note":"look"}`) || strings.Contains(text, "</background") {
		t.Fatalf("rendered %q", text)
	}
	c.model(false, nil, &Reply{Text: "checked"})
	c.add(canceled("w")) // a late duplicate, whatever it says
	if s := c.state(); s.Active() || s.Turns != 2 {
		t.Fatalf("active=%v turns=%d", s.Active(), s.Turns)
	}

	// MaxTurn bounds a loop of background calls.
	bounded := &Agent{Model: "fake", MaxTurn: 1}
	c = waiting(t, InputQueue)
	c.add(done("w", ""))
	effects := Plan(c.state(), bounded)
	if len(effects) != 1 || effects[0].Emit == nil || effects[0].Emit.Events[0].Stop.Reason != StopMaxTurn {
		t.Fatalf("effects %v", ids(effects))
	}
}

func TestToolDoneFollowsTheRulesOfInputs(t *testing.T) {
	for _, mode := range []InputMode{InputQueue, InputInterject} {
		c := waiting(t, mode)
		c.add(input("u2", InputQueue, "another"))
		// While the model is asked, the outcome waits for the reply.
		c.model(false, []*Event{done("w", "over")}, &Reply{ToolCalls: []ToolCall{call("x", "search")}})
		if s := c.state(); len(s.Inputs) != 1 {
			t.Fatalf("%s: joined while a tool runs", mode)
		}
		c.add(result("x", "found"))
		if joined := len(c.state().Inputs) == 0; joined != (mode == InputInterject) {
			t.Fatalf("%s: joined=%v before the next model call", mode, joined)
		}
		c.model(false, nil, &Reply{Text: "answer"})
		if s := c.state(); len(s.Inputs) != 0 || s.NeedsAnswer() != (mode == InputQueue) {
			t.Fatalf("%s: inputs=%d needsAnswer=%v", mode, len(s.Inputs), s.NeedsAnswer())
		}
	}
}

func TestInterruptDropsBackgroundWork(t *testing.T) {
	t.Run("idle", func(t *testing.T) {
		c := waiting(t, InputQueue)
		c.add(&Event{ID: "stop", Input: &Input{Mode: InputInterrupt}})
		c.add(done("w", "over"))
		if s := c.state(); len(s.Background) != 0 || len(s.Inputs) != 0 || len(Plan(s, testAgent)) != 0 {
			t.Fatalf("woken after a stop: %v", ids(Plan(s, testAgent)))
		}
	})
	t.Run("active", func(t *testing.T) {
		c := waiting(t, InputQueue)
		c.add(input("u2", InputQueue, "another"))
		// The outcome lands between the interrupt and its admission.
		c.model(false, []*Event{{ID: "stop", Input: &Input{Mode: InputInterrupt}}, done("w", "over")}, nil)
		c.emit()
		if s := c.state(); len(s.Background) != 0 || len(s.Inputs) != 0 || len(Plan(s, testAgent)) != 0 {
			t.Fatalf("woken after a stop: inputs=%d %v", len(s.Inputs), ids(Plan(s, testAgent)))
		}
	})
}

func TestStopOtherThanInterruptKeepsBackgroundWork(t *testing.T) {
	c := waiting(t, InputQueue)
	c.add(input("u2", InputQueue, "another"), NewStopEvent("stop:error:x", StopError, "boom"))
	if len(c.state().Background) != 1 {
		t.Fatal("a failed model call dropped background work")
	}
	c.add(done("w", "over"))
	if s := c.state(); s.Stopped == nil || Running(s, testAgent) {
		t.Fatal("the outcome reopened a stopped round")
	}
	c.add(input("u3", InputQueue, "go on"))
	if s := c.state(); !Running(s, testAgent) || !strings.Contains(modelText(s), "call=w") {
		t.Fatal("the next input does not show the outcome")
	}
}

func TestCanceledBackgroundCallIsSilent(t *testing.T) {
	c := waiting(t, InputQueue)
	c.add(canceled("w"))
	if s := c.state(); len(s.Background) != 0 || len(Plan(s, testAgent)) != 0 || strings.Contains(modelText(s), "call=w") {
		t.Fatal("a canceled call still shows")
	}
}

func TestBackgroundSurvivesCompaction(t *testing.T) {
	c := waiting(t, InputQueue)
	c.add(input("u2", InputQueue, "another"))
	c.model(true, nil, &Reply{Text: "answer"})
	c.add(input("u3", InputQueue, "more"))
	// The outcome waits in the snapshot of one compaction, is carried by the next.
	c.add(done("w", "over"))
	c.model(true, nil, &Reply{Text: "answer"})
	c.model(true, nil, &Reply{Text: "checked"})
	if s := c.state(); len(s.Background) != 0 || !strings.Contains(modelText(s), "call=w") || s.Active() {
		t.Fatal("the outcome was lost in a compaction")
	}
}

// Folding from a Compact must agree with folding everything whatever the
// order of events; conversation.add checks that at every step.
func TestRandomConversationsFoldTheSameFromACompact(t *testing.T) {
	for seed := range int64(300) {
		random := rand.New(rand.NewSource(seed))
		c := &conversation{t: t}
		open, calls := []string{}, 0
		modes := []InputMode{InputQueue, InputInterject, InputInterrupt}
		arrive := func() []*Event {
			if len(open) > 0 && random.Intn(2) == 0 {
				id := open[0]
				open = open[1:]
				if random.Intn(4) == 0 {
					return []*Event{canceled(id)}
				}
				return []*Event{done(id, "over")}
			}
			return []*Event{input(fmt.Sprintf("in%d", len(c.events)), modes[random.Intn(3)], "hi")}
		}
		c.add(input("start", InputQueue, "hi"))
		for range 40 {
			s := c.state()
			switch effects := plan(s, testAgent); {
			case len(effects) > 0 && effects[0].Emit != nil:
				c.emit()
			case len(effects) > 0 && effects[0].CallModel != nil:
				answer := &Reply{Text: "ok", AnyResult: random.Intn(2) == 0}
				for range random.Intn(3) {
					calls++
					answer.ToolCalls = append(answer.ToolCalls, call(fmt.Sprintf("c%d", calls), "wait"))
				}
				var arriving []*Event
				if random.Intn(2) == 0 {
					arriving = arrive()
				}
				c.model(random.Intn(3) == 0, arriving, answer)
			case len(effects) > 0:
				id := effects[random.Intn(len(effects))].CallTool.Call.ID
				if random.Intn(2) == 0 {
					c.add(accepted(id, 1000, modes[random.Intn(2)], random.Intn(2) == 0))
					open = append(open, id)
				} else {
					c.add(result(id, "r"))
				}
			default:
				c.add(arrive()...)
			}
			if random.Intn(8) == 0 {
				c.add(arrive()...)
			}
		}
	}
}

func TestAnyResultAsksTheModelWhateverTheOrder(t *testing.T) {
	for _, test := range []struct {
		any    bool
		finals [2]bool
		want   bool
	}{
		{false, [2]bool{false, true}, false}, // the rule old sessions were made under
		{false, [2]bool{true, false}, true},
		{true, [2]bool{false, true}, true},
		{true, [2]bool{true, false}, true},
		{true, [2]bool{true, true}, false},
	} {
		answer := &Reply{BaseSeq: 1, AnyResult: test.any, ToolCalls: []ToolCall{call("a", "x"), call("b", "x")}}
		a, b := result("a", ""), result("b", "")
		a.ToolResult.Final, b.ToolResult.Final = test.finals[0], test.finals[1]
		s := Fold(numbered(input("u", InputQueue, "hi"), NewReplyEvent(answer), a, b))
		if s.NeedsAnswer() != test.want {
			t.Errorf("%+v: needsAnswer=%v", test, s.NeedsAnswer())
		}
	}

	// The executor records the rule of the agent on the replies it makes.
	for _, any := range []bool{false, true} {
		s := Fold(numbered(input("u", InputQueue, "hi")))
		if got := Plan(s, &Agent{Model: "fake", AnyResult: any})[0].CallModel.AnyResult; got != any {
			t.Errorf("effect any=%v, want %v", got, any)
		}
	}
	if data, _ := json.Marshal(reply(1, "x")); strings.Contains(string(data), "anyResult") {
		t.Error("the default rule changes what is stored")
	}
}

func TestBackgroundValidation(t *testing.T) {
	bad := []*Event{
		accepted("w", 0, "", true),
		accepted("w", 1, InputInterrupt, true),
		{ID: "done:other", ToolDone: &ToolDone{CallID: "w"}},
		{ID: "done:", ToolDone: &ToolDone{}},
		NewToolResultEvent(&ToolResult{CallID: "w", Error: "no", Background: &Background{TTL: 1}}),
	}
	for index, event := range bad {
		if event.Validate() == nil {
			t.Errorf("event %d is accepted", index)
		}
	}
	// A tool asking for the impossible gets its call answered with an error.
	if _, err := ToolOutcome(call("w", "wait"), &Output{Background: &Background{}}, nil, false); err == nil {
		t.Error("a background without ttl is accepted")
	}
}

func waitTool(ttl time.Duration) *Tool {
	return &Tool{Name: "wait", Invoker: func(ToolContext, string) (any, error) {
		return &Output{Value: "accepted", Final: true, Background: &Background{TTL: ttl.Milliseconds()}}, nil
	}}
}

func TestLocalWaitsInTheBackground(t *testing.T) {
	model := &fakeModel{replies: []*Reply{{ToolCalls: []ToolCall{call("w", "wait")}}, {Text: "hello"}, {Text: "time is up"}}}
	local, err := NewLocal(testAgent, []Executor{model, ToolExecutor(waitTool(400 * time.Millisecond))})
	if err != nil {
		t.Fatal(err)
	}
	defer local.Close()
	start := time.Now()
	for _, text := range []string{"wait a bit", "hi"} {
		if _, err := local.Run(t.Context(), NewUserInput(InputQueue, text)); err != nil {
			t.Fatal(err)
		}
	}
	if elapsed := time.Since(start); elapsed > 350*time.Millisecond {
		t.Fatalf("Run waited for background work: %v", elapsed)
	}
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		state, err := local.State(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if last := state.LastReply(); last != nil && last.Reply.Text == "time is up" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the wait never ended")
		}
	}
	if elapsed := time.Since(start); elapsed < 400*time.Millisecond {
		t.Fatalf("ended early: %v", elapsed)
	}
	if calls := atomic.LoadInt32(&model.calls); calls != 3 {
		t.Fatalf("%d model calls, want 3", calls)
	}
}

func TestTimersRaceToOneOutcome(t *testing.T) {
	c := waiting(t, InputQueue)
	session := NewMemorySession(c.events...) // due long ago
	model := &fakeModel{}
	errs := make(chan error, 8)
	for range cap(errs) {
		go func() {
			_, err := Drive(t.Context(), session, testAgent, DriveOptions{ExitWhenIdle: true}, TimerExecutor("wait"), model, EmitExecutor())
			errs <- err
		}()
	}
	for range cap(errs) {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	events, _, _ := session.Load(t.Context())
	outcomes, replies := 0, 0
	for _, event := range events {
		if event.ToolDone != nil {
			outcomes++
		}
		if event.Reply != nil {
			replies++
		}
	}
	if outcomes != 1 || replies != 2 {
		t.Fatalf("outcomes=%d replies=%d", outcomes, replies)
	}
}

func TestDriveLeavesOverdueCallsToOthers(t *testing.T) {
	c := waiting(t, InputQueue)
	session := &countingSession{MemorySession: NewMemorySession(c.events...)}
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	remaining, err := Drive(ctx, session, testAgent, DriveOptions{}, TimerExecutor("other"))
	if !errors.Is(err, context.DeadlineExceeded) || len(remaining) != 1 || remaining[0].Await == nil {
		t.Fatalf("remaining=%v err=%v", ids(remaining), err)
	}
	if loads := session.loads.Load(); loads > 2 {
		t.Fatalf("spinning: %d loads", loads)
	}
}

type countingSession struct {
	*MemorySession
	loads atomic.Int64
}

func (s *countingSession) Load(ctx context.Context) ([]*Event, int64, error) {
	s.loads.Add(1)
	return s.MemorySession.Load(ctx)
}

func TestFailedAwaitClosesTheCall(t *testing.T) {
	c := waiting(t, InputQueue)
	session := NewMemorySession(c.events...)
	failing := ExecutorFunc{
		CanFunc:  func(e *Effect) bool { return e.Await != nil },
		ExecFunc: func(context.Context, *State, *Effect) ([]*Event, error) { return nil, errors.New("process lost") },
	}
	if _, err := Drive(t.Context(), session, testAgent, DriveOptions{ExitWhenIdle: true}, failing); err != nil {
		t.Fatal(err)
	}
	events, _, _ := session.Load(t.Context())
	if s := Fold(events); !strings.Contains(modelText(s), "status=error") || !strings.Contains(modelText(s), "process lost") {
		t.Fatal("the model is not told about the failure")
	}
}

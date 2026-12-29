package llmx

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
)

// Background marks a ToolResult whose work goes on after the call was
// answered: the conversation moves on, and a ToolDone closes the work later.
type Background struct {
	// TTL bounds the work, in milliseconds from the append time of the
	// result. Work past it is closed by whoever performs its Await effect.
	TTL int64 `json:"ttl"`
	// Mode tells when the outcome joins the conversation, as it does for an
	// input: InputQueue (the default) or InputInterject.
	Mode InputMode `json:"mode,omitempty"`
}

func (b *Background) validate() error {
	if b.TTL <= 0 {
		return fmt.Errorf("background ttl must be positive")
	}
	switch b.Mode {
	case "", InputQueue, InputInterject:
		return nil
	}
	return fmt.Errorf("invalid background mode %q", b.Mode)
}

func (b *Background) clone() *Background {
	if b == nil {
		return nil
	}
	clone := *b
	return &clone
}

// ToolDone closes a background call. Completion, expiry and cancellation
// share one event ID, so the first appended wins. Once the call is no longer
// open (an interrupt closes them all) a ToolDone is ignored.
type ToolDone struct {
	CallID string `json:"callId"`
	Name   string `json:"name,omitempty"`
	Value  string `json:"value,omitempty"`
	Error  string `json:"error,omitempty"`
	// Canceled closes the call without telling the model.
	Canceled bool `json:"canceled,omitempty"`
}

func (d *ToolDone) Clone() *ToolDone {
	if d == nil {
		return nil
	}
	clone := *d
	return &clone
}

func ToolDoneID(callID string) string { return "done:" + callID }

func NewToolDoneEvent(done *ToolDone) *Event {
	return &Event{ID: ToolDoneID(done.CallID), ToolDone: done.Clone()}
}

// BackgroundCall is an answered call whose work goes on.
type BackgroundCall struct {
	Call ToolCall `json:"call"`
	// Since is the append time of the result that started the work, Until
	// that time plus its TTL, both in unix milliseconds.
	Since int64     `json:"since,omitempty"`
	Until int64     `json:"until"`
	Mode  InputMode `json:"mode"`
}

// BackgroundTag names the instruction tag that shows the outcome of a
// background call to the model.
const BackgroundTag = "background"

// startBackground opens the background call a result announced.
func (s *State) startBackground(event *Event) {
	result := event.ToolResult
	if result.Background == nil || result.Error != "" {
		return
	}
	mode := result.Background.Mode
	if mode == "" {
		mode = InputQueue
	}
	s.Background = append(s.Background, BackgroundCall{
		Call:  s.calls[result.CallID],
		Since: event.At,
		Until: event.At + result.Background.TTL,
		Mode:  mode,
	})
}

// endBackground closes a background call. Its outcome then waits and joins
// by the rules of an input: the event put in Inputs, and later in Admitted,
// is the ToolDone together with the Input that renders it.
func (s *State) endBackground(event *Event) {
	done := event.ToolDone
	index := slices.IndexFunc(s.Background, func(call BackgroundCall) bool { return call.Call.ID == done.CallID })
	if index < 0 {
		return
	}
	call := s.Background[index]
	s.Background = slices.Delete(s.Background, index, index+1)
	if done.Canceled {
		return
	}
	s.receive(&Event{ID: event.ID, Seq: event.Seq, At: event.At, ToolDone: done, Input: &Input{
		Mode:    call.Mode,
		Content: []Content{{Instruction: map[string]string{BackgroundTag: renderDone(call.Call, done)}}},
	}})
}

// dropBackground forgets the open background calls and the outcomes not
// admitted yet: an interrupt stops them like everything else.
func (s *State) dropBackground() {
	s.Background = nil
	s.Inputs = slices.DeleteFunc(slices.Clone(s.Inputs), func(event *Event) bool { return event.ToolDone != nil })
}

// renderDone repeats the call, which a compression may have summarized away.
// What the work returned must not close the tag it is shown in.
func renderDone(call ToolCall, done *ToolDone) string {
	status, text := "done", done.Value
	if done.Error != "" {
		status, text = "error", done.Error
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "call=%s tool=%s status=%s", call.ID, call.Name, status)
	if call.Arguments != "" {
		sb.WriteString("\narguments: " + call.Arguments)
	}
	if text != "" {
		sb.WriteString("\n" + text)
	}
	return strings.ReplaceAll(sb.String(), "</"+BackgroundTag, `<\/`+BackgroundTag)
}

// EffectAwait follows an open background call. It never holds up the
// conversation (see Running): whoever performs the work, or can tell that it
// is over or overdue, answers it with a ToolDone.
type EffectAwait struct {
	BackgroundCall
	// State is the key-value state at planning time.
	State map[string]string
}

func (s *State) awaits() []Effect {
	var effects []Effect
	for _, call := range s.Background {
		effects = append(effects, Effect{
			ID:    ToolDoneID(call.Call.ID),
			Await: &EffectAwait{BackgroundCall: call, State: maps.Clone(s.KV)},
		})
	}
	return effects
}

// Running reports whether something other than background work must happen
// now. It is what "busy" means to a user or to a caller waiting for the
// conversation to settle; Plan alone also lists what is merely awaited.
func Running(s *State, a *Agent) bool {
	return len(plan(s, a)) > 0
}

// TimerExecutor completes the background calls of the named tools once their
// TTL elapsed, of every tool without names. It suits tools for which the time
// passing is the outcome; work that has one of its own needs an executor that
// says what became of it.
func TimerExecutor(tools ...string) Executor {
	return ExecutorFunc{
		CanFunc: func(e *Effect) bool {
			return e != nil && e.Await != nil && e.Await.Due(time.Now()) &&
				(len(tools) == 0 || slices.Contains(tools, e.Await.Call.Name))
		},
		ExecFunc: func(_ context.Context, _ *State, e *Effect) ([]*Event, error) {
			return []*Event{NewToolDoneEvent(&ToolDone{CallID: e.Await.Call.ID, Name: e.Await.Call.Name})}, nil
		},
	}
}

// Due reports whether the TTL of the call elapsed.
func (c *BackgroundCall) Due(now time.Time) bool { return now.UnixMilli() >= c.Until }

// nextDue returns a channel that fires when the next of the awaited calls is
// due, or nil. Calls already due are left out: no executor here took them, so
// waking up again would not help.
func nextDue(effects []Effect) (<-chan time.Time, func()) {
	now := time.Now()
	var next *EffectAwait
	for _, effect := range effects {
		if a := effect.Await; a != nil && !a.Due(now) && (next == nil || a.Until < next.Until) {
			next = a
		}
	}
	if next == nil {
		return nil, func() {}
	}
	timer := time.NewTimer(time.UnixMilli(next.Until).Sub(now))
	return timer.C, func() { timer.Stop() }
}

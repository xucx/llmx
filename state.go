package llmx

import (
	"maps"
	"slices"

	"github.com/xucx/llmx/types"
)

// PendingCall is a tool call of the newest reply that has no result yet.
type PendingCall struct {
	Call ToolCall
	// Since is the append time of the reply that made the call. Once the
	// call is answered it moves to the append time of the answer, so a
	// deadline on Since measures the executor, not the person who answered.
	Since int64
	// Ask is set while the tool waits for an answer; Answer once it arrived
	// and the tool has not run again yet.
	Ask    *ToolAsk
	Answer *ToolAnswer
	// ClaimedAt is the append time of the ToolRunOnce that claimed the call,
	// zero while nobody has. A claimed call may have taken effect even when
	// no result ever arrives, so "not executed" would be wrong for it.
	ClaimedAt int64
}

// State is the view Fold derives from the events of a Session. It is never
// stored: every driver folds it again from the events it loads.
type State struct {
	// Seq is the highest seq of the folded events.
	Seq int64
	// Events are all the folded events, in order. When Fold started from a
	// Compact, the events it holds (the carried step, the waiting inputs)
	// come first, so every event of Admitted and Inputs is still found here.
	Events []*Event
	// Admitted holds, in order, the Input, Reply and ToolResult events that
	// make up the conversation, as far back as the folded events reach.
	Admitted []*Event
	// Summary and Context tell what part of the conversation the model
	// sees: Summary, set by the newest Compact, followed by the admitted
	// events from index Context on. BuildMessages renders exactly that.
	Summary *types.Message
	Context int
	// Round is the ID of the newest admitted input with content: the request
	// the conversation is working on, or worked on last.
	Round string
	// Tools are the tools declared by the newest admitted input that
	// declared any.
	Tools []ToolSpec
	// Model and ReasonLevel are the overrides set by admitted inputs; empty
	// / nil means the agent definition applies.
	Model       string
	ReasonLevel *int
	// Pending are the tool calls of the newest reply without a result.
	Pending []PendingCall
	// Background are the answered calls whose work goes on, in order. They
	// hold nothing up; an admitted interrupt drops them.
	Background []BackgroundCall
	// Inputs are the input events not admitted yet, in order. The outcome of
	// a background call waits among them, and is admitted, as an event that
	// holds both the ToolDone and the Input rendering it.
	Inputs []*Event
	// Turns counts the model calls since the newest admitted input. The
	// outcome of a background call does not start the count over.
	Turns int
	// Stopped is set while a Stop closes the round: the model is not called
	// again until a new input is admitted.
	Stopped *Stop
	// KV is the key-value state patched by inputs and Patch events.
	KV map[string]string

	calls    map[string]ToolCall
	resolved map[string]struct{}
	// held marks the inputs that arrived while the model was being asked:
	// they wait for the reply (or stop) that was in flight, so the reply is
	// never shown as an answer to them.
	held map[string]struct{}
}

// Fold derives the State from events: either all the events of a Session in
// seq order, or a Compact event followed, in seq order, by the other events
// after its BaseSeq. Both give the same State, except that Admitted and
// Events reach no further back than what the Compact carries.
func Fold(events []*Event) *State {
	s := &State{
		KV:       map[string]string{},
		calls:    map[string]ToolCall{},
		resolved: map[string]struct{}{},
		held:     map[string]struct{}{},
	}
	for index, event := range events {
		if index == 0 && event != nil && event.Compact != nil {
			s.restore(event)
			continue
		}
		s.apply(event)
	}
	return s
}

// restore starts the state from a Compact: the conversation is what it
// carries, the rest is its snapshot.
func (s *State) restore(event *Event) {
	compact := event.Compact
	snapshot := compact.State
	if snapshot == nil {
		snapshot = &Snapshot{}
	}
	s.Seq = event.Seq
	s.Events = append(append(append(s.Events, compact.Carry...), snapshot.Inputs...), event)
	s.Summary = compact.Summary
	s.Admitted = append(s.Admitted, compact.Carry...)
	// The calls made before the carried step are forgotten: none was
	// pending, so a result still to come can only repeat one, and is
	// dropped either way.
	for _, carried := range compact.Carry {
		switch {
		case carried.Reply != nil:
			for _, call := range carried.Reply.ToolCalls {
				s.calls[call.ID] = call
			}
		case carried.ToolResult != nil:
			s.resolved[carried.ToolResult.CallID] = struct{}{}
		}
	}
	s.Turns = snapshot.Turns
	s.Inputs = append(s.Inputs, snapshot.Inputs...)
	for _, id := range snapshot.Held {
		s.held[id] = struct{}{}
	}
	s.Tools = snapshot.Tools
	s.Model = snapshot.Model
	s.ReasonLevel = snapshot.ReasonLevel
	maps.Copy(s.KV, snapshot.KV)
	s.Background = slices.Clone(snapshot.Background)
	s.Round = snapshot.Round
}

// snapshot saves what restore needs besides the conversation.
func (s *State) snapshot() *Snapshot {
	snapshot := &Snapshot{
		Turns:       s.Turns,
		Inputs:      slices.Clone(s.Inputs),
		Tools:       s.Tools,
		Model:       s.Model,
		ReasonLevel: s.ReasonLevel,
		KV:          maps.Clone(s.KV),
		Background:  slices.Clone(s.Background),
		Round:       s.Round,
	}
	for _, input := range s.Inputs {
		if _, held := s.held[input.ID]; held {
			snapshot.Held = append(snapshot.Held, input.ID)
		}
	}
	return snapshot
}

func (s *State) apply(event *Event) {
	if event == nil {
		return
	}
	s.Seq = max(s.Seq, event.Seq)
	s.Events = append(s.Events, event)
	switch {
	case event.Input != nil:
		s.receive(event)
	case event.ToolDone != nil:
		s.endBackground(event)
	case event.Reply != nil:
		clear(s.held)
		s.Admitted = append(s.Admitted, event)
		s.Turns++
		s.Pending = s.Pending[:0]
		for _, call := range event.Reply.ToolCalls {
			s.calls[call.ID] = call
			s.Pending = append(s.Pending, PendingCall{Call: call, Since: event.At})
		}
	case event.ToolResult != nil:
		id := event.ToolResult.CallID
		if _, known := s.calls[id]; !known {
			return
		}
		if _, done := s.resolved[id]; done {
			return
		}
		s.resolved[id] = struct{}{}
		s.Admitted = append(s.Admitted, event)
		s.startBackground(event)
		for index, pending := range s.Pending {
			if pending.Call.ID == id {
				s.Pending = append(s.Pending[:index:index], s.Pending[index+1:]...)
				break
			}
		}
	case event.ToolRunOnce != nil:
		if pending := s.pending(event.ToolRunOnce.CallID); pending != nil && pending.ClaimedAt == 0 {
			pending.ClaimedAt = max(event.At, 1) // claimed, even in a log without times
		}
	case event.ToolAsk != nil:
		if pending := s.pending(event.ToolAsk.CallID); pending != nil && pending.Answer == nil {
			pending.Ask = event.ToolAsk
		}
	case event.ToolAnswer != nil:
		if pending := s.pending(event.ToolAnswer.CallID); pending != nil && pending.Ask != nil {
			pending.Answer = event.ToolAnswer
			if event.At > 0 {
				pending.Since = event.At
			}
		}
	case event.Patch != nil:
		s.patch(event.Patch.KV, event.Patch.Reset)
	case event.Stop != nil:
		clear(s.held)
		s.Stopped = event.Stop
	case event.Compact != nil:
		s.compact(event.Compact)
	}
	s.admit()
}

// receive queues an input until admit lets it join.
func (s *State) receive(event *Event) {
	s.Inputs = append(s.Inputs, event)
	// The model is being asked (or about to be): an interjection or a
	// queued input must not slip in before its reply lands, or the
	// reply would read as an answer to the newcomer.
	if event.Input.Mode != InputInterrupt && len(s.Pending) == 0 && s.NeedsAnswer() {
		s.held[event.ID] = struct{}{}
	}
}

// compact applies a Compact met after the events it stands for: the model
// context now starts at the first event it carries, behind its summary.
// Nothing else changes, the events before it were folded already. A Compact
// carrying an event older than the current context lost a race against a
// newer one and is ignored.
func (s *State) compact(compact *Compact) {
	if len(compact.Carry) == 0 {
		return
	}
	first := compact.Carry[0].ID
	for index := len(s.Admitted) - 1; index >= s.Context; index-- {
		if s.Admitted[index].ID == first {
			s.Summary, s.Context = compact.Summary, index
			return
		}
	}
}

func (s *State) pending(callID string) *PendingCall {
	for index := range s.Pending {
		if s.Pending[index].Call.ID == callID {
			return &s.Pending[index]
		}
	}
	return nil
}

func (s *State) patch(kv map[string]string, reset bool) {
	if reset {
		s.KV = map[string]string{}
	}
	maps.Copy(s.KV, kv)
}

// admit moves the inputs that may join the conversation now from Inputs to
// Admitted. The rules only depend on the events folded so far, so every
// driver agrees:
//
//   - an input appended while the model was being asked waits for the reply;
//   - an interrupt joins once nothing is active (Plan cancels what is first)
//     and discards the inputs waiting before it and all background work;
//   - an interjection joins once no tool call is pending, ahead of queued
//     inputs;
//   - a queued input joins once the conversation is idle.
func (s *State) admit() {
	for {
		if len(s.Inputs) == 0 {
			return
		}
		held := func(event *Event) bool { _, ok := s.held[event.ID]; return ok }

		if index := s.firstInput(InputInterrupt); index >= 0 && !held(s.Inputs[index]) {
			if s.Active() {
				return
			}
			event := s.Inputs[index]
			s.Inputs = s.Inputs[index+1:]
			s.dropBackground()
			s.admitEvent(event)
			continue
		}
		if index := s.firstInput(InputInterject); index >= 0 && !held(s.Inputs[index]) {
			if len(s.Pending) > 0 {
				return
			}
			event := s.Inputs[index]
			s.Inputs = append(s.Inputs[:index:index], s.Inputs[index+1:]...)
			s.admitEvent(event)
			continue
		}
		if index := s.firstInput(InputQueue); index >= 0 && !held(s.Inputs[index]) {
			if s.Active() {
				return
			}
			event := s.Inputs[index]
			s.Inputs = append(s.Inputs[:index:index], s.Inputs[index+1:]...)
			s.admitEvent(event)
			continue
		}
		return
	}
}

func (s *State) firstInput(mode InputMode) int {
	for index, event := range s.Inputs {
		if event.Input.Mode == mode {
			return index
		}
	}
	return -1
}

func (s *State) admitEvent(event *Event) {
	input := event.Input
	s.Admitted = append(s.Admitted, event)
	// The outcome of a background call is not a new request: it goes on with
	// the one at hand, within its bound, and does not reopen a stopped round.
	if event.ToolDone != nil {
		return
	}
	s.Turns = 0
	s.Stopped = nil
	if input.HasContent() {
		s.Round = event.ID
	}
	if input.Tools != nil {
		s.Tools = input.Tools
	}
	if input.Model != "" {
		s.Model = input.Model
	}
	if input.ReasonLevel != nil {
		s.ReasonLevel = input.ReasonLevel
	}
	if input.State != nil || input.Reset {
		s.patch(input.State, input.Reset)
	}
}

// FirstInput returns the oldest input event waiting in the given mode, or
// nil.
func (s *State) FirstInput(mode InputMode) *Event {
	if index := s.firstInput(mode); index >= 0 {
		return s.Inputs[index]
	}
	return nil
}

// NeedsAnswer reports whether the newest admitted event gives the model
// something to answer: an input with content, or a tool result not marked
// final (with Agent.AnyResult, one among the results of the reply). A Stop closes the round until the next input.
func (s *State) NeedsAnswer() bool {
	if s.Stopped != nil || len(s.Admitted) == 0 {
		return false
	}
	last := s.Admitted[len(s.Admitted)-1]
	switch {
	case last.Input != nil:
		return last.Input.HasContent()
	case last.ToolResult != nil:
		return !last.ToolResult.Final || s.anyResultOpen()
	}
	return false
}

// anyResultOpen reports whether the newest reply was made under
// Agent.AnyResult and one of its results is not final.
func (s *State) anyResultOpen() bool {
	open := false
	for _, event := range slices.Backward(s.Admitted) {
		switch {
		case event.ToolResult != nil:
			open = open || !event.ToolResult.Final
		case event.Reply != nil:
			return open && event.Reply.AnyResult
		default:
			return false
		}
	}
	return false
}

// Active reports whether a round is in progress: a tool call is pending or
// the model has something to answer.
func (s *State) Active() bool {
	return len(s.Pending) > 0 || s.NeedsAnswer()
}

// Unanswered returns the last step of the conversation the model sees, the
// one it has not answered yet: the admitted events after the newest reply,
// led by that reply when they hold results of the tool calls it made, so a
// call is never parted from its results. A compression keeps this step as it
// is and summarizes what precedes it.
func (s *State) Unanswered() []*Event {
	start := len(s.Admitted)
	for start > s.Context && s.Admitted[start-1].Reply == nil {
		start--
	}
	answersCalls := slices.ContainsFunc(s.Admitted[start:], func(event *Event) bool {
		return event.ToolResult != nil
	})
	if answersCalls && start > s.Context {
		start--
	}
	return s.Admitted[start:]
}

// LastReply returns the newest reply event, or nil.
func (s *State) LastReply() *Event {
	for index := len(s.Admitted) - 1; index >= 0; index-- {
		if s.Admitted[index].Reply != nil {
			return s.Admitted[index]
		}
	}
	return nil
}

// Call returns a tool call the conversation made, by ID.
func (s *State) Call(id string) (ToolCall, bool) {
	call, ok := s.calls[id]
	return call, ok
}

// Resolved reports whether the tool call has a result.
func (s *State) Resolved(callID string) bool {
	_, ok := s.resolved[callID]
	return ok
}

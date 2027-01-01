package llmx

import (
	"fmt"
	"maps"
	"slices"
	"strconv"

	"github.com/google/uuid"
	"github.com/xucx/llmx/types"
)

// Event is one fact appended to a Session: what happened in a conversation,
// independent of any model provider. Exactly one payload field is set. Once
// appended an event is immutable; Clone before modifying.
//
// Events are the only state of an agent. Fold derives the State from them,
// Plan derives the Effects that must happen next, and executors append the
// outcome of those effects as new events.
type Event struct {
	// ID identifies the event. Outcome events use deterministic IDs (see
	// ReplyID, ToolResultID, ...) so two executors producing the same outcome
	// collide in the Session instead of duplicating it.
	ID string `json:"id"`
	// Seq is the position in the Session, assigned by Session.Append.
	Seq int64 `json:"seq,omitempty"`
	// At is the append time in unix milliseconds, assigned by Session.Append.
	At int64 `json:"at,omitempty"`

	Input       *Input       `json:"input,omitempty"`
	Reply       *Reply       `json:"reply,omitempty"`
	ToolResult  *ToolResult  `json:"toolResult,omitempty"`
	ToolAsk     *ToolAsk     `json:"toolAsk,omitempty"`
	ToolAnswer  *ToolAnswer  `json:"toolAnswer,omitempty"`
	ToolRunOnce *ToolRunOnce `json:"toolRunOnce,omitempty"`
	ToolDone    *ToolDone    `json:"toolDone,omitempty"`
	Patch       *Patch       `json:"patch,omitempty"`
	Usage       *Usage       `json:"usage,omitempty"`
	Stop        *Stop        `json:"stop,omitempty"`
	Compact     *Compact     `json:"compact,omitempty"`
}

// InputMode tells when an input joins the conversation.
type InputMode string

const (
	// InputQueue waits until the conversation is idle: no tool call pending
	// and nothing left for the model to answer.
	InputQueue InputMode = "queue"
	// InputInterject joins at the next turn boundary: once every tool call of
	// the current turn has its result, before the next model call.
	InputInterject InputMode = "interject"
	// InputInterrupt cancels what is running: pending tool calls get an error
	// result, an in-flight model call is canceled and keeps its partial text,
	// inputs still waiting are discarded. The input then joins at once.
	InputInterrupt InputMode = "interrupt"
)

// Content is one piece of user input, independent of any provider.
// At most one of Text, ImageURL or File is set; Instruction may accompany Text
// or File, or stand on its own as model-only context.
type Content struct {
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"imageUrl,omitempty"`
	File     *File  `json:"file,omitempty"`
	// Instruction adds tagged instructions to the text the model sees, kept
	// apart from what the user wrote (a reminder of the current time, say).
	Instruction map[string]string `json:"instruction,omitempty"`
}

// File is a file attached to a user input.
//
// A File either carries inline base64 Data (sent to the model as a multimodal
// file part) or references an external resource by URI without storing its
// bytes in the Session (shown to UIs as a file attachment, and described to
// the model as an <attached-file> tag so tools can read it on demand).
type File struct {
	Name     string            `json:"name,omitempty"`
	URI      string            `json:"uri,omitempty"`
	MIMEType string            `json:"mimeType,omitempty"`
	Size     int64             `json:"size,omitempty"`
	Data     string            `json:"data,omitempty"`
	Meta     map[string]string `json:"meta,omitempty"`
}

// ToolSpec declares a tool to the model: its name, what it does and the JSON
// schema of its arguments. It says nothing about where the tool runs.
type ToolSpec struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

// Input is what a caller feeds the conversation.
type Input struct {
	Mode    InputMode `json:"mode,omitempty"`
	Content []Content `json:"content,omitempty"`
	// State patches the key-value state before the content is seen; Reset
	// replaces the state instead of merging.
	State map[string]string `json:"state,omitempty"`
	Reset bool              `json:"reset,omitempty"`
	// Tools declares the tools the sender can run, visible to the model from
	// this input on until another input declares tools. Nil keeps the
	// current declaration; an empty list clears it. The two must survive
	// JSON (null vs []), so the field is never omitted.
	Tools []ToolSpec `json:"tools"`
	// Model and ReasonLevel override the agent definition for the model calls
	// from this input on, until another input sets them. Empty / nil keep the
	// current values. They are the library's own settings, kept apart from
	// the caller-defined State.
	Model       string `json:"model,omitempty"`
	ReasonLevel *int   `json:"reasonLevel,omitempty"`
}

// ToolCall is one call the model made.
type ToolCall struct {
	ID               string `json:"id"`
	Name             string `json:"name"`
	Arguments        string `json:"arguments,omitempty"`
	ThoughtSignature string `json:"thoughtSignature,omitempty"`
}

// Reply is everything one model call produced.
type Reply struct {
	// BaseSeq is the Session seq the call was made from: the messages sent
	// to the model were built from the events up to it. It also makes the
	// reply ID deterministic (see ReplyID).
	BaseSeq   int64      `json:"baseSeq"`
	Model     string     `json:"model,omitempty"`
	Text      string     `json:"text,omitempty"`
	Reasoning string     `json:"reasoning,omitempty"`
	ToolCalls []ToolCall `json:"toolCalls,omitempty"`
	// Partial marks a reply cut short by an interruption: its text is what
	// arrived, and it never carries tool calls.
	Partial bool `json:"partial,omitempty"`
	// AnyResult folds the results of this reply by the rule of
	// Agent.AnyResult. It is recorded here so a reply keeps the rule it was
	// made under.
	AnyResult bool `json:"anyResult,omitempty"`
	// Tags say what the host did to bring this reply about, such as the name
	// of the policy that answered instead of the model. They are kept for
	// whoever reads the log; nothing here reads them.
	Tags []string `json:"tags,omitempty"`
}

// ToolResult answers one tool call.
type ToolResult struct {
	// ExtraFields is opaque to the runtime. Use JSON objects and arrays
	// (map[string]any and []any) for nested values.
	ExtraFields map[string]any `json:"extraFields,omitempty"`
	CallID      string         `json:"callId"`
	Name        string         `json:"name,omitempty"`
	// Value is shown to the model: a string as is, anything else as JSON.
	Value string `json:"value,omitempty"`
	Error string `json:"error,omitempty"`
	// Instruction adds tagged instructions to the result the model sees.
	Instruction map[string]string `json:"instruction,omitempty"`
	// Final marks a result the model need not answer.
	Final bool `json:"final,omitempty"`
	// Background is set when the work goes on after this answer.
	Background *Background `json:"background,omitempty"`
	// Images are pictures the tool returned alongside Value (data URLs or
	// https URLs). BuildMessages shows them to the model in a user message
	// after the results of the same turn, since tool messages carry only text.
	Images []string `json:"images,omitempty"`
}

// ToolAsk is a question a tool raises before answering its call, typically
// a confirmation. The call stays pending until a ToolAnswer arrives, then the
// tool runs again with the answer.
type ToolAsk struct {
	CallID string         `json:"callId"`
	Args   map[string]any `json:"args,omitempty"`
}

// ToolAnswer answers a ToolAsk.
type ToolAnswer struct {
	CallID string         `json:"callId"`
	Result map[string]any `json:"result,omitempty"`
}

// ToolRunOnce records that a tool claimed the right to start a side effect.
// The call stays pending until a ToolResult arrives.
type ToolRunOnce struct {
	CallID string `json:"callId"`
}

// Patch changes the key-value state; Reset replaces it instead of merging.
type Patch struct {
	KV    map[string]string `json:"kv,omitempty"`
	Reset bool              `json:"reset,omitempty"`
}

// Usage records the tokens one model call consumed.
type Usage struct {
	BaseSeq int64                 `json:"baseSeq,omitempty"`
	Model   string                `json:"model,omitempty"`
	Usage   types.CompletionUsage `json:"usage"`
}

// StopReason tells why a round stopped before answering.
type StopReason string

const (
	StopInterrupted StopReason = "interrupted"
	StopMaxTurn     StopReason = "maxTurn"
	StopError       StopReason = "error"
)

// Stop closes the current round: the model is not asked again until a new
// input is admitted.
type Stop struct {
	Reason StopReason      `json:"reason"`
	Code   types.ErrorCode `json:"code,omitempty"`
	Error  string          `json:"error,omitempty"`
}

// Compact records that the conversation was compressed before a model call,
// and splits the Session there: the model no longer sees what came before
// Carry, only Summary. The event holds everything needed to go on from the
// split, so a Session may load it in place of the events up to BaseSeq (see
// Session.Load).
type Compact struct {
	// BaseSeq is the Session seq the compressing model call was made from:
	// the events up to it are what the Compact stands for. It is not the seq
	// of the event itself, which is appended with the reply of that call
	// and may follow inputs that arrived meanwhile.
	BaseSeq int64 `json:"baseSeq"`
	// Summary is the message the model sees in place of the conversation
	// before Carry. Its ID is the ID of the event.
	Summary *types.Message `json:"summary"`
	// Carry is the step the model had not answered yet (see
	// State.Unanswered), copied as is and in conversation order.
	Carry []*Event `json:"carry"`
	// State is what Fold had derived at BaseSeq, apart from the conversation.
	State *Snapshot `json:"state"`
}

// Snapshot is the part of a State that events older than a Compact can still
// change, saved so Fold can start from the Compact. A compression happens
// right before a model call: no tool call is pending and no Stop closes the
// round, so neither is saved.
type Snapshot struct {
	Turns int `json:"turns,omitempty"`
	// Inputs are the events of State.Inputs; Held names those waiting for
	// the reply that was in flight.
	Inputs []*Event `json:"inputs,omitempty"`
	Held   []string `json:"held,omitempty"`
	// Tools is never omitted, for the reason given on Input.Tools.
	Tools       []ToolSpec        `json:"tools"`
	Model       string            `json:"model,omitempty"`
	ReasonLevel *int              `json:"reasonLevel,omitempty"`
	KV          map[string]string `json:"kv,omitempty"`
	Background  []BackgroundCall  `json:"background,omitempty"`
	Round       string            `json:"round,omitempty"`
}

// ---- deterministic IDs ----

func ReplyID(baseSeq int64) string       { return "reply:" + strconv.FormatInt(baseSeq, 10) }
func UsageID(baseSeq int64) string       { return "usage:" + strconv.FormatInt(baseSeq, 10) }
func CompactID(baseSeq int64) string     { return "compact:" + strconv.FormatInt(baseSeq, 10) }
func ToolResultID(callID string) string  { return "tool:" + callID }
func ToolAskID(callID string) string     { return "ask:" + callID }
func ToolAnswerID(callID string) string  { return "answer:" + callID }
func ToolRunOnceID(callID string) string { return "toolrunonce:" + callID }

// ---- constructors ----

// NewInputEvent wraps an input into an event with a fresh ID.
func NewInputEvent(input *Input) *Event {
	return &Event{ID: uuid.NewString(), Input: input.Clone()}
}

// NewUserInput creates a text input in the given mode.
func NewUserInput(mode InputMode, text string) *Input {
	return &Input{Mode: mode, Content: []Content{{Text: text}}}
}

func NewReplyEvent(reply *Reply) *Event {
	return &Event{ID: ReplyID(reply.BaseSeq), Reply: reply.Clone()}
}

func NewToolResultEvent(result *ToolResult) *Event {
	return &Event{ID: ToolResultID(result.CallID), ToolResult: result.Clone()}
}

func NewToolAskEvent(ask *ToolAsk) *Event {
	return &Event{ID: ToolAskID(ask.CallID), ToolAsk: ask.Clone()}
}

func NewToolAnswerEvent(answer *ToolAnswer) *Event {
	return &Event{ID: ToolAnswerID(answer.CallID), ToolAnswer: answer.Clone()}
}

func NewToolRunOnceEvent(run *ToolRunOnce) *Event {
	return &Event{ID: ToolRunOnceID(run.CallID), ToolRunOnce: run.Clone()}
}

func NewPatchEvent(kv map[string]string, reset bool) *Event {
	return &Event{ID: uuid.NewString(), Patch: &Patch{KV: maps.Clone(kv), Reset: reset}}
}

func NewUsageEvent(baseSeq int64, model string, usage types.CompletionUsage) *Event {
	return &Event{ID: UsageID(baseSeq), Usage: &Usage{BaseSeq: baseSeq, Model: model, Usage: usage}}
}

func NewStopEvent(id string, reason StopReason, err string) *Event {
	return &Event{ID: id, Stop: &Stop{Reason: reason, Error: err}}
}

// NewStopErrorEvent creates a StopError event with both a classified ErrorCode
// and the raw error text.
func NewStopErrorEvent(id string, err error) *Event {
	if err == nil {
		return &Event{ID: id, Stop: &Stop{Reason: StopError}}
	}
	return &Event{
		ID: id,
		Stop: &Stop{
			Reason: StopError,
			Code:   types.ClassifyError(err),
			Error:  err.Error(),
		},
	}
}

// NewCompactEvent compresses the conversation of s: summary stands for
// everything before the step the model has not answered yet. s must be the
// state a model call is made from.
func NewCompactEvent(s *State, summary *types.Message) *Event {
	id := CompactID(s.Seq)
	summary = summary.Clone()
	if summary != nil {
		summary.ID = id
	}
	return &Event{ID: id, Compact: &Compact{
		BaseSeq: s.Seq,
		Summary: summary,
		Carry:   slices.Clone(s.Unanswered()),
		State:   s.snapshot(),
	}}
}

// ---- validation ----

func (e *Event) Validate() error {
	if e == nil {
		return fmt.Errorf("event is nil")
	}
	if e.ID == "" {
		return fmt.Errorf("event id is empty")
	}
	fields := 0
	for _, present := range []bool{
		e.Input != nil, e.Reply != nil, e.ToolResult != nil, e.ToolAsk != nil,
		e.ToolAnswer != nil, e.ToolRunOnce != nil, e.ToolDone != nil, e.Patch != nil,
		e.Usage != nil, e.Stop != nil, e.Compact != nil,
	} {
		if present {
			fields++
		}
	}
	if fields != 1 {
		return fmt.Errorf("event %q has %d payloads, want 1", e.ID, fields)
	}
	switch {
	case e.Input != nil:
		return e.Input.Validate()
	case e.Reply != nil:
		for index, call := range e.Reply.ToolCalls {
			if call.ID == "" || call.Name == "" {
				return fmt.Errorf("event %q tool call %d has empty id or name", e.ID, index)
			}
		}
		if e.Reply.Partial && len(e.Reply.ToolCalls) > 0 {
			return fmt.Errorf("event %q partial reply carries tool calls", e.ID)
		}
	case e.ToolResult != nil:
		if e.ToolResult.CallID == "" {
			return fmt.Errorf("event %q tool result call id is empty", e.ID)
		}
		if e.ToolResult.Background != nil {
			if e.ToolResult.Error != "" {
				return fmt.Errorf("event %q failed tool result goes on in the background", e.ID)
			}
			if err := e.ToolResult.Background.validate(); err != nil {
				return fmt.Errorf("event %q: %w", e.ID, err)
			}
		}
	case e.ToolAsk != nil:
		if e.ToolAsk.CallID == "" {
			return fmt.Errorf("event %q tool ask call id is empty", e.ID)
		}
	case e.ToolAnswer != nil:
		if e.ToolAnswer.CallID == "" {
			return fmt.Errorf("event %q tool answer call id is empty", e.ID)
		}
	case e.ToolRunOnce != nil:
		if e.ToolRunOnce.CallID == "" {
			return fmt.Errorf("event %q tool run once call id is empty", e.ID)
		}
		if e.ID != ToolRunOnceID(e.ToolRunOnce.CallID) {
			return fmt.Errorf("event %q does not match tool run once call id %q", e.ID, e.ToolRunOnce.CallID)
		}
	case e.ToolDone != nil:
		if e.ToolDone.CallID == "" {
			return fmt.Errorf("event %q tool done call id is empty", e.ID)
		}
		if e.ID != ToolDoneID(e.ToolDone.CallID) {
			return fmt.Errorf("event %q does not match tool done call id %q", e.ID, e.ToolDone.CallID)
		}
	case e.Patch != nil:
		for key := range e.Patch.KV {
			if key == "" {
				return fmt.Errorf("event %q patch key is empty", e.ID)
			}
		}
	case e.Stop != nil:
		if e.Stop.Reason == "" {
			return fmt.Errorf("event %q stop reason is empty", e.ID)
		}
	case e.Compact != nil:
		return e.Compact.validate(e.ID)
	}
	return nil
}

func (c *Compact) validate(id string) error {
	if err := c.Summary.Validate(); err != nil {
		return fmt.Errorf("event %q compact summary: %w", id, err)
	}
	if c.State == nil {
		return fmt.Errorf("event %q compact state is nil", id)
	}
	// Fold finds where the model context starts by the first carried event.
	if len(c.Carry) == 0 {
		return fmt.Errorf("event %q compact carries nothing", id)
	}
	for index, event := range c.Carry {
		if event == nil || event.ID == "" || event.Input == nil && event.Reply == nil && event.ToolResult == nil {
			return fmt.Errorf("event %q compact carry %d is not a conversation event", id, index)
		}
	}
	for index, event := range c.State.Inputs {
		if event == nil || event.ID == "" || event.Input == nil {
			return fmt.Errorf("event %q compact waiting input %d is not an input event", id, index)
		}
	}
	return nil
}

func (i *Input) Validate() error {
	if i == nil {
		return fmt.Errorf("input is nil")
	}
	switch i.Mode {
	case InputQueue, InputInterject, InputInterrupt:
	case "":
		return fmt.Errorf("input mode is empty")
	default:
		return fmt.Errorf("invalid input mode %q", i.Mode)
	}
	for key := range i.State {
		if key == "" {
			return fmt.Errorf("input state key is empty")
		}
	}
	if i.ReasonLevel != nil && (*i.ReasonLevel < 0 || *i.ReasonLevel > 10) {
		return fmt.Errorf("input reason level %d out of range 0-10", *i.ReasonLevel)
	}
	names := map[string]struct{}{}
	for index, tool := range i.Tools {
		if tool.Name == "" {
			return fmt.Errorf("input tool %d name is empty", index)
		}
		if _, dup := names[tool.Name]; dup {
			return fmt.Errorf("input declares tool %q twice", tool.Name)
		}
		names[tool.Name] = struct{}{}
	}
	for index, content := range i.Content {
		if err := content.validate(index); err != nil {
			return err
		}
	}
	return nil
}

func (c *Content) validate(index int) error {
	payloads := 0
	for _, present := range []bool{c.Text != "", c.ImageURL != "", c.File != nil} {
		if present {
			payloads++
		}
	}
	if payloads > 1 {
		return fmt.Errorf("input content %d sets %d payloads, want at most 1", index, payloads)
	}
	for key := range c.Instruction {
		if key == "" {
			return fmt.Errorf("input content %d instruction key is empty", index)
		}
	}
	if c.File != nil {
		if c.File.Name == "" && c.File.URI == "" && c.File.Data == "" {
			return fmt.Errorf("input content %d file is empty", index)
		}
		if c.File.Size < 0 {
			return fmt.Errorf("input content %d file size %d is negative", index, c.File.Size)
		}
		if c.File.Data != "" && c.File.MIMEType == "" {
			return fmt.Errorf("input content %d inline file mimeType is empty", index)
		}
		for key := range c.File.Meta {
			if key == "" {
				return fmt.Errorf("input content %d file meta key is empty", index)
			}
		}
	}
	return nil
}

// HasContent reports whether the input gives the model something to answer.
func (i *Input) HasContent() bool {
	if i == nil {
		return false
	}
	for _, content := range i.Content {
		if content.Text != "" || content.ImageURL != "" || content.File != nil || len(content.Instruction) > 0 {
			return true
		}
	}
	return false
}

// Text joins the text contents of the input.
func (i *Input) Text() string {
	text := ""
	for _, content := range i.Content {
		text += content.Text
	}
	return text
}

// ---- clones ----

func (e *Event) Clone() *Event {
	if e == nil {
		return nil
	}
	clone := &Event{ID: e.ID, Seq: e.Seq, At: e.At}
	clone.Input = e.Input.Clone()
	clone.Reply = e.Reply.Clone()
	clone.ToolResult = e.ToolResult.Clone()
	clone.ToolAsk = e.ToolAsk.Clone()
	clone.ToolAnswer = e.ToolAnswer.Clone()
	clone.ToolRunOnce = e.ToolRunOnce.Clone()
	clone.ToolDone = e.ToolDone.Clone()
	if e.Patch != nil {
		clone.Patch = &Patch{KV: maps.Clone(e.Patch.KV), Reset: e.Patch.Reset}
	}
	if e.Usage != nil {
		value := *e.Usage
		clone.Usage = &value
	}
	if e.Stop != nil {
		value := *e.Stop
		clone.Stop = &value
	}
	clone.Compact = e.Compact.Clone()
	return clone
}

func (c *Compact) Clone() *Compact {
	if c == nil {
		return nil
	}
	clone := &Compact{BaseSeq: c.BaseSeq, Summary: c.Summary.Clone(), Carry: cloneEvents(c.Carry)}
	if c.State != nil {
		state := *c.State
		state.Inputs = cloneEvents(c.State.Inputs)
		state.Held = slices.Clone(c.State.Held)
		state.Tools = cloneToolSpecs(c.State.Tools)
		if c.State.ReasonLevel != nil {
			level := *c.State.ReasonLevel
			state.ReasonLevel = &level
		}
		state.KV = maps.Clone(c.State.KV)
		state.Background = slices.Clone(c.State.Background)
		clone.State = &state
	}
	return clone
}

func cloneEvents(events []*Event) []*Event {
	if events == nil {
		return nil
	}
	clones := make([]*Event, len(events))
	for index, event := range events {
		clones[index] = event.Clone()
	}
	return clones
}

func (i *Input) Clone() *Input {
	if i == nil {
		return nil
	}
	clone := *i
	if i.Content != nil {
		clone.Content = make([]Content, len(i.Content))
		for index, content := range i.Content {
			content.File = content.File.Clone()
			content.Instruction = maps.Clone(content.Instruction)
			clone.Content[index] = content
		}
	}
	clone.State = maps.Clone(i.State)
	clone.Tools = cloneToolSpecs(i.Tools)
	if i.ReasonLevel != nil {
		level := *i.ReasonLevel
		clone.ReasonLevel = &level
	}
	return &clone
}

func (f *File) Clone() *File {
	if f == nil {
		return nil
	}
	clone := *f
	clone.Meta = maps.Clone(f.Meta)
	return &clone
}

func cloneToolSpecs(specs []ToolSpec) []ToolSpec {
	if specs == nil {
		return nil
	}
	clones := make([]ToolSpec, len(specs))
	for index, spec := range specs {
		clones[index] = ToolSpec{
			Name:        spec.Name,
			Description: spec.Description,
			Parameters:  cloneAnyMap(spec.Parameters),
		}
	}
	return clones
}

func (r *Reply) Clone() *Reply {
	if r == nil {
		return nil
	}
	clone := *r
	clone.ToolCalls = append([]ToolCall(nil), r.ToolCalls...)
	clone.Tags = slices.Clone(r.Tags)
	return &clone
}

func (r *ToolResult) Clone() *ToolResult {
	if r == nil {
		return nil
	}
	clone := *r
	clone.Instruction = maps.Clone(r.Instruction)
	clone.ExtraFields = cloneAnyMap(r.ExtraFields)
	clone.Background = r.Background.clone()
	if r.Images != nil {
		clone.Images = append([]string(nil), r.Images...)
	}
	return &clone
}

func (a *ToolAsk) Clone() *ToolAsk {
	if a == nil {
		return nil
	}
	return &ToolAsk{CallID: a.CallID, Args: cloneAnyMap(a.Args)}
}

func (a *ToolAnswer) Clone() *ToolAnswer {
	if a == nil {
		return nil
	}
	return &ToolAnswer{CallID: a.CallID, Result: cloneAnyMap(a.Result)}
}

func (r *ToolRunOnce) Clone() *ToolRunOnce {
	if r == nil {
		return nil
	}
	return &ToolRunOnce{CallID: r.CallID}
}

func cloneAnyMap(source map[string]any) map[string]any {
	if source == nil {
		return nil
	}
	clone := make(map[string]any, len(source))
	for key, value := range source {
		clone[key] = cloneAny(value)
	}
	return clone
}

func cloneAny(value any) any {
	switch value := value.(type) {
	case map[string]any:
		return cloneAnyMap(value)
	case []any:
		clone := make([]any, len(value))
		for index, item := range value {
			clone[index] = cloneAny(item)
		}
		return clone
	default:
		return value
	}
}

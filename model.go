package llmx

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/google/uuid"
	"github.com/xucx/llmx/types"
)

// Delta is a snapshot of a reply being generated: Text and Reasoning are the
// whole text received so far. Deltas are not events: they are shown as they
// arrive, and the Reply event replaces them.
type Delta struct {
	// ReplyID is the ID the Reply event will have.
	ReplyID string `json:"replyId"`
	// Attempt identifies one execution of the model call: a reply redone
	// after a failure streams again under another attempt.
	Attempt   string `json:"attempt"`
	Text      string `json:"text,omitempty"`
	Reasoning string `json:"reasoning,omitempty"`
}

// LiveFrame carries one transient update outside the session event log.
type LiveFrame struct {
	Delta    *Delta    `json:"delta,omitempty"`
	Activity *Activity `json:"activity,omitempty"`
}

// Activity pairs the start and end of work by ID.
type Activity struct {
	ID     string `json:"id"`
	Type   string `json:"type"`
	Status string `json:"status"` // "started" or "ended"
}

type LiveSink func(context.Context, *LiveFrame)

// DeltaSink receives streaming fragments.
type DeltaSink func(context.Context, *Delta)

// ModelRequest is the model call a ModelExecutor makes.
type ModelRequest struct {
	Model    string
	Messages []*types.Message
	Options  *types.CompletionOptions
}

func (r ModelRequest) clone() ModelRequest {
	r.Messages = append([]*types.Message(nil), r.Messages...)
	r.Options = r.Options.Clone()
	return r
}

// ModelContext is the context of one model call, seen by interceptors.
type ModelContext interface {
	context.Context
	// Events is the conversation so far.
	Events() []*Event
	// State is the key-value state of the conversation.
	State() map[string]string
	// Request returns a copy of the request; set it back to change it.
	Request() ModelRequest
	SetRequest(ModelRequest)
	// StartActivity reports live work and returns an idempotent function to end it.
	StartActivity(kind string) func()
	// Append records events alongside the reply, ahead of it: a state patch
	// an interceptor wants replayed next time, for instance.
	Append(events ...*Event) error
	// Unanswered is the last step of the conversation, the one this call
	// answers (see State.Unanswered). Compact keeps it and replaces what
	// precedes it.
	Unanswered() []*Event
	// Compact records, alongside the reply and ahead of it, that summary now
	// stands for the conversation before Unanswered: later calls see it
	// instead (see Compact). The request of this call is not touched; the
	// caller sets the messages the summary leaves. A call compacts at most
	// once.
	Compact(summary *types.Message) error
}

// ModelHandler performs the model call of its context. When interrupted, it
// may return the completion received so far along with the error.
type ModelHandler func(ModelContext) (*types.Completion, error)

// Interceptor wraps model calls; the first registered is the outermost.
type Interceptor interface {
	InterceptModel(ModelHandler) ModelHandler
}

// InterceptorFunc adapts a function to an Interceptor.
type InterceptorFunc func(ModelHandler) ModelHandler

func (f InterceptorFunc) InterceptModel(next ModelHandler) ModelHandler { return f(next) }

type modelOptions struct {
	sink         LiveSink
	interceptors []Interceptor
}

type ModelOption func(*modelOptions)

// WithLiveSink streams reply snapshots and activity updates to sink.
func WithLiveSink(sink LiveSink) ModelOption {
	return func(o *modelOptions) { o.sink = sink }
}

// WithDeltaSink streams only reply snapshots to sink.
func WithDeltaSink(sink DeltaSink) ModelOption {
	if sink == nil {
		return WithLiveSink(nil)
	}
	return WithLiveSink(func(ctx context.Context, frame *LiveFrame) {
		if frame.Delta != nil {
			sink(ctx, frame.Delta)
		}
	})
}

// WithInterceptors wraps the model call.
func WithInterceptors(interceptors ...Interceptor) ModelOption {
	return func(o *modelOptions) { o.interceptors = append(o.interceptors, interceptors...) }
}

// ModelExecutor performs CallModel effects with models.
func ModelExecutor(models *Models, opts ...ModelOption) Executor {
	options := &modelOptions{}
	for _, opt := range opts {
		opt(options)
	}
	x := &modelExecutor{models: models, options: options}
	x.handler = x.call
	for index := len(options.interceptors) - 1; index >= 0; index-- {
		x.handler = options.interceptors[index].InterceptModel(x.handler)
	}
	return x
}

type modelExecutor struct {
	models  *Models
	options *modelOptions
	handler ModelHandler
}

func (x *modelExecutor) Can(e *Effect) bool { return e != nil && e.CallModel != nil }

func (x *modelExecutor) Exec(ctx context.Context, s *State, e *Effect) ([]*Event, error) {
	call := e.CallModel
	level := call.ReasonLevel
	options := &types.CompletionOptions{
		Instructions:   call.Instruction,
		ReasoningLevel: &level,
		Tools:          ToolSpecsToTypes(call.Tools),
	}
	attempt := uuid.NewString()
	if x.options.sink != nil {
		// 累积回调：Delta 携带至今全文，接收方按自己已展示的长度取增量。
		options.StreamingAccFunc = func(ctx context.Context, completion *types.Completion) error {
			if completion == nil || completion.Message == nil {
				return nil
			}
			x.options.sink(ctx, &LiveFrame{Delta: &Delta{
				ReplyID:   e.ID,
				Attempt:   attempt,
				Text:      completion.Message.Text(),
				Reasoning: completion.Message.Reasoning(),
			}})
			return nil
		}
	}
	messages := call.Messages
	if !x.acceptsImages(call.Model) {
		messages = withoutImages(messages)
	}
	mctx := &modelContext{
		Context: ctx,
		sink:    x.options.sink,
		state:   s,
		request: ModelRequest{Model: call.Model, Messages: messages, Options: options},
	}
	completion, err := x.handler(mctx)
	// Whatever happens, what interceptors appended (a compression, say) is
	// kept: it was decided on this conversation and replays next time.
	if err != nil {
		// An interrupted streaming call returns what it received so far:
		// keep it, so the conversation shows what the model already said.
		if ctx.Err() != nil || errors.Is(err, context.Canceled) {
			if reply := partialReply(call, completion); reply != nil {
				return append(mctx.appended, NewReplyEvent(reply)), nil
			}
		}
		return mctx.appended, err
	}
	if completion == nil || completion.Message == nil {
		return mctx.appended, fmt.Errorf("model returned no message")
	}
	reply := &Reply{
		BaseSeq:   call.BaseSeq,
		Model:     call.Model,
		Text:      completion.Message.Text(),
		Reasoning: completion.Message.Reasoning(),
		AnyResult: call.AnyResult,
	}
	for _, part := range completion.Message.ToolCalls() {
		if part == nil {
			continue
		}
		reply.ToolCalls = append(reply.ToolCalls, ToolCall{
			ID:               part.ID,
			Name:             part.Name,
			Arguments:        part.Arguments,
			ThoughtSignature: part.ThoughtSignature,
		})
	}
	events := append(mctx.appended, NewReplyEvent(reply), NewUsageEvent(call.BaseSeq, call.Model, completion.Usage))
	return events, nil
}

// partialReply keeps the text and reasoning of a completion cut short. Its
// tool calls are dropped, since their arguments may be truncated.
func partialReply(call *EffectCallModel, completion *types.Completion) *Reply {
	if completion == nil || completion.Message == nil {
		return nil
	}
	reply := &Reply{
		BaseSeq:   call.BaseSeq,
		Model:     call.Model,
		Text:      completion.Message.Text(),
		Reasoning: completion.Message.Reasoning(),
		Partial:   true,
	}
	if reply.Text == "" && reply.Reasoning == "" {
		return nil
	}
	return reply
}

func (x *modelExecutor) call(ctx ModelContext) (*types.Completion, error) {
	request := ctx.Request()
	return x.models.Completion(ctx, request.Model, request.Messages, types.CompletionWithOptions(request.Options))
}

type modelContext struct {
	context.Context
	state *State
	sink  LiveSink

	mu       sync.Mutex
	request  ModelRequest
	appended []*Event
}

func (c *modelContext) Events() []*Event         { return c.state.Events }
func (c *modelContext) State() map[string]string { return c.state.KV }

func (c *modelContext) StartActivity(kind string) func() {
	if c.sink == nil {
		return func() {}
	}
	id := uuid.NewString()
	send := func(status string) {
		c.sink(c, &LiveFrame{Activity: &Activity{ID: id, Type: kind, Status: status}})
	}
	send("started")
	return sync.OnceFunc(func() { send("ended") })
}

func (c *modelContext) Request() ModelRequest {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.request.clone()
}

func (c *modelContext) SetRequest(request ModelRequest) {
	request = request.clone()
	c.mu.Lock()
	c.request = request
	c.mu.Unlock()
}

func (c *modelContext) Append(events ...*Event) error {
	for _, event := range events {
		if err := event.Validate(); err != nil {
			return err
		}
	}
	c.mu.Lock()
	c.appended = append(c.appended, events...)
	c.mu.Unlock()
	return nil
}

func (c *modelContext) Unanswered() []*Event { return c.state.Unanswered() }

func (c *modelContext) Compact(summary *types.Message) error {
	event := NewCompactEvent(c.state, summary)
	if err := event.Validate(); err != nil {
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	// A second Compact would take the same ID and reject the whole outcome
	// of the call.
	if slices.ContainsFunc(c.appended, func(appended *Event) bool { return appended.Compact != nil }) {
		return fmt.Errorf("model call compacted already")
	}
	c.appended = append(c.appended, event)
	return nil
}

// acceptsImages reports whether the model takes image input; unknown models
// are assumed not to, so images never break a text-only model.
func (x *modelExecutor) acceptsImages(name string) bool {
	if x.models == nil {
		return true
	}
	model, err := x.models.GetModel(name)
	return err == nil && model.Vision
}

// ImageOmittedNote replaces each image part for a model that cannot see images.
const ImageOmittedNote = "[image omitted: this model cannot view images]"

// withoutImages returns the messages with image parts replaced by a note.
// Messages without images are shared, not copied.
func withoutImages(messages []*types.Message) []*types.Message {
	out := make([]*types.Message, 0, len(messages))
	for _, message := range messages {
		if message == nil || !hasImage(message) {
			out = append(out, message)
			continue
		}
		clone := *message
		clone.Parts = make([]*types.MessagePart, 0, len(message.Parts))
		for _, part := range message.Parts {
			if isImagePart(part) {
				clone.Parts = append(clone.Parts, &types.MessagePart{Text: &types.MessageText{Text: ImageOmittedNote}})
				continue
			}
			clone.Parts = append(clone.Parts, part)
		}
		out = append(out, &clone)
	}
	return out
}

func hasImage(message *types.Message) bool {
	for _, part := range message.Parts {
		if isImagePart(part) {
			return true
		}
	}
	return false
}

func isImagePart(part *types.MessagePart) bool {
	if part == nil {
		return false
	}
	if part.ImageURL != nil {
		return true
	}
	return part.File != nil && strings.HasPrefix(part.File.MIMEType, "image/")
}
